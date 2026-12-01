"""
streaming.py
============
Tick-by-tick (causal) version of the batch pipeline, for the live demo.

Every quantity is computed from data available *at that tick only*:

    features   -> rolling buffers (same formulas as FeatureAgent)
    liquidity  -> spread / Amihud / depth, min-max'd with the saved percentiles,
                  exponentially smoothed (same as LiquidityAgent)
    anomaly    -> trained LSTM auto-encoder on the last 30 feature vectors
    event      -> calendar risk for (symbol, day), or a live headline
    composite  -> weighted fusion, alert if > threshold

The engine reuses the batch run's saved constants (outputs/models/scalers.json)
so the live numbers are comparable to the numbers on the other tabs.

Shocks can be injected into the *future* ticks of the session being replayed;
detection delay is then measured against the injection point.
"""

from __future__ import annotations
import os
import json
import time
from collections import deque

import numpy as np
import pandas as pd

from agents.base import MessageBus
from config import OUTPUT_DIR, DATA_DIR, EVENT_RISK

MODEL_DIR = os.path.join(OUTPUT_DIR, "models")
Z_COLS = ["log_ret", "rvol", "vol_z", "spread_bps"]
STRESS_LEVEL = 0.75        # same constant LiquidityAgent logs against
ANOM_LEVEL = 0.90          # anomaly_score above this is reported as a SIGNAL
DETECT_WINDOW = 30         # ticks after a shock in which an alert counts as detecting it

SHOCKS = {
    "flash_crash":    "Flash crash (-4% over ~20 ticks, volume x6, wide spreads)",
    "spread_blowout": "Spread blow-out (250 bps for 12 ticks)",
    "volume_burst":   "Volume burst (x10 for 6 ticks)",
}


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def _minmax(x, lo, hi):
    return float(np.clip((x - lo) / (hi - lo + 1e-9), 0, 1))


def available() -> tuple[bool, str]:
    """Can the live engine run here?  (used by the dashboard for fallback)"""
    need = ["lstm_ae.keras", "scalers.json"]
    miss = [f for f in need if not os.path.exists(os.path.join(MODEL_DIR, f))]
    if miss:
        return False, f"missing {', '.join(miss)} in outputs/models (run export_artifacts.py)"
    try:
        import tensorflow  # noqa: F401
    except Exception as e:                      # pragma: no cover
        return False, f"TensorFlow not importable ({e.__class__.__name__})"
    return True, "ok"


class StreamEngine:
    """Replays one (symbol, day) session tick by tick."""

    def __init__(self, ticks: pd.DataFrame, event_calendar: pd.DataFrame | None = None,
                 ae=None, event_lm=None, scalers: dict | None = None):
        import tensorflow as tf
        self.ticks = ticks
        self.sc = scalers or json.load(open(os.path.join(MODEL_DIR, "scalers.json")))
        self.ae = ae or tf.keras.models.load_model(os.path.join(MODEL_DIR, "lstm_ae.keras"))
        self.event_lm = event_lm
        self.cal = {}
        if event_calendar is not None and len(event_calendar):
            self.cal = {(r.symbol, int(r.day)): float(r.event_risk)
                        for r in event_calendar.itertuples()}
        self.bus = MessageBus()
        self.session = None
        self.weights = dict(self.sc["weights"])         # UI may change these live
        self.threshold = float(self.sc["alert_threshold"])

    # ------------------------------------------------------------------ #
    def start(self, symbol: str, day: int):
        g = self.ticks[self.ticks.symbol == symbol].sort_values("timestamp")
        sess = g[g.day == day].reset_index(drop=True).copy()
        prev = g[g.day < day].tail(100)                      # warm-up context
        self.symbol, self.day = symbol, int(day)
        self.sess = sess
        self.sess["injected"] = 0
        self.n = len(sess)
        self.i = 0                                           # next tick to process
        self.base_event = self.cal.get((symbol, self.day), 0.05)
        self.event_now = self.base_event
        self.event_note = "calendar"
        self.rows: list[dict] = []
        self.injections: list[dict] = []
        self._pending_detect: list[dict] = []
        self.bus = MessageBus()
        # rolling state ------------------------------------------------------
        self._feat = deque(maxlen=self.sc["seq_len"])        # z-scored feature vectors
        self._ret = deque(maxlen=20)                         # for rvol
        self._vol = deque(maxlen=50)                         # for vol_z
        self._prev_px = None
        self._ewm = None
        self._last = dict(stress=False, anom=False, alert=False)
        for r in prev.itertuples():                          # prime, no scoring
            self._ingest(r)
        warm = "cold start (no prior session)" if len(prev) == 0 else f"primed with {len(prev)} prior ticks"
        self.bus.post("DataIngestionAgent", "INFO",
                      f"stream open: {symbol} session {day}, {self.n} ticks, {warm}")
        if self.base_event >= 0.5:
            self.bus.post("EventAgent", "SIGNAL",
                          f"calendar: elevated event risk {self.base_event:.2f} on this session")
        return self

    # ------------------------------------------------------------------ #
    def _ingest(self, r):
        """Update rolling state with one tick and return z-scored feature vec."""
        sc = self.sc
        px = float(r.price)
        lr = 0.0 if self._prev_px is None else float(np.log(px / self._prev_px))
        self._prev_px = px
        self._ret.append(lr)
        rvol = float(np.std(self._ret, ddof=1)) if len(self._ret) > 1 else 0.0
        v = float(r.volume)
        self._vol.append(v)
        if len(self._vol) > 1:
            m, s = float(np.mean(self._vol)), float(np.std(self._vol, ddof=1))
            vol_z = (v - m) / (s + 1e-9)
        else:
            vol_z = 0.0
        spread = (float(r.ask) - float(r.bid)) / px * 1e4
        raw = {"log_ret": lr, "rvol": rvol, "vol_z": vol_z, "spread_bps": spread}
        z = [(raw[c] - sc["feature_z"][c][0]) / sc["feature_z"][c][1] for c in Z_COLS]
        vec = np.array(z + [float(r.ofi)], dtype=np.float32)
        self._feat.append(vec)

        # liquidity stress (same recipe as LiquidityAgent) --------------------
        lp = sc["liq_pct"]
        amihud = abs(lr) / (px * v if v > 0 else np.nan) * 1e9
        amihud = 0.0 if np.isnan(amihud) else amihud
        depth = 1.0 / (spread * (abs(float(r.ofi)) + 0.1) + 1e-6)
        stress = (0.45 * _minmax(spread, *lp["spread_bps"]) +
                  0.40 * _minmax(amihud, *lp["amihud"]) +
                  0.15 * (1 - _minmax(depth, *lp["depth_proxy"])))
        a = 2.0 / (10 + 1)
        self._ewm = stress if self._ewm is None else a * stress + (1 - a) * self._ewm
        liq = float(np.clip(self._ewm, 0, 1))
        vol_score = float(_sig((((rvol - sc["feature_z"]["rvol"][0]) / sc["feature_z"]["rvol"][1])
                                - sc["rvol_z_mean"]) / (sc["rvol_z_std"] + 1e-9)))
        return vec, liq, vol_score

    # ------------------------------------------------------------------ #
    def inject(self, kind: str, headline: str | None = None):
        """Modify the NEXT ticks of the session; return what was done."""
        j = self.i
        if j >= self.n - 2:
            return None
        s = self.sess
        if kind == "flash_crash":
            w = min(20, self.n - j)
            shape = -0.04 * np.exp(-((np.arange(w) - w * 0.4) ** 2) / (2 * (w / 4) ** 2))
            for k in range(w):
                px = s.at[j + k, "price"] * (1 + shape[k])
                sp = px * (2.5 * (s.at[j + k, "ask"] - s.at[j + k, "bid"]) / s.at[j + k, "price"] + 1e-4)
                s.at[j + k, "price"] = round(px, 2)
                s.at[j + k, "bid"] = round(px - sp / 2, 2)
                s.at[j + k, "ask"] = round(px + sp / 2, 2)
                s.at[j + k, "volume"] = int(s.at[j + k, "volume"] * 6)
                s.at[j + k, "ofi"] = -abs(float(s.at[j + k, "ofi"]))
                s.at[j + k, "injected"] = 1
            span = w
        elif kind == "spread_blowout":
            w = min(12, self.n - j)
            for k in range(w):
                px = float(s.at[j + k, "price"])
                sp = px * 250 / 1e4
                s.at[j + k, "bid"] = round(px - sp / 2, 2)
                s.at[j + k, "ask"] = round(px + sp / 2, 2)
                s.at[j + k, "injected"] = 1
            span = w
        elif kind == "volume_burst":
            w = min(6, self.n - j)
            for k in range(w):
                s.at[j + k, "volume"] = int(s.at[j + k, "volume"] * 10)
                s.at[j + k, "injected"] = 1
            span = w
        elif kind == "headline":
            return self._inject_headline(headline or "")
        else:
            raise ValueError(kind)
        rec = {"kind": kind, "at_tick": j, "span": span, "t_wall": time.time()}
        self.injections.append(rec)
        self._pending_detect.append(rec)
        self.bus.post("DataIngestionAgent", "INFO",
                      f"SHOCK INJECTED @tick {j}: {SHOCKS[kind]}")
        return rec

    def _inject_headline(self, text: str):
        if not text.strip() or self.event_lm is None:
            return None
        a = self.event_lm.analyse(text)
        self.event_now = float(a["risk"])
        self.event_note = f"headline: {a['label']}"
        rec = {"kind": "headline", "at_tick": self.i, "span": 0, "t_wall": time.time(),
               "headline": text, "label": a["label"], "risk": a["risk"]}
        self.injections.append(rec)
        self._pending_detect.append(rec)
        rel = "" if a["reliable"] else "  (low reliability)"
        self.bus.post("EventAgent", "SIGNAL",
                      f"headline classified {a['label']} conf={a['confidence']:.0%} "
                      f"-> event_risk={a['risk']:.2f}{rel}")
        return rec

    # ------------------------------------------------------------------ #
    def step(self, k: int = 1) -> int:
        """Advance k ticks causally.  Returns number of ticks actually processed."""
        k = int(min(k, self.n - self.i))
        if k <= 0:
            return 0
        sc, new = self.sc, []
        windows, idx = [], []
        for _ in range(k):
            r = next(self.sess.iloc[self.i:self.i + 1].itertuples())
            vec, liq, vs = self._ingest(r)
            new.append(dict(tick=self.i, timestamp=r.timestamp, price=float(r.price),
                            volume=float(r.volume), spread_bps=float(vec[3]),
                            liq_stress=liq, vol_score=vs, event_risk=self.event_now,
                            is_anomaly=int(r.is_anomaly), injected=int(r.injected)))
            if len(self._feat) == sc["seq_len"]:
                windows.append(np.stack(self._feat)); idx.append(len(new) - 1)
            self.i += 1
        # one batched forward pass for the k new windows
        anom = np.zeros(k)
        if windows:
            X = np.asarray(windows, dtype=np.float32)
            rec = self.ae.predict(X, verbose=0)
            err = np.mean(np.square(X - rec)[:, -sc["tail_k"]:, :], axis=(1, 2))
            z = (err - sc["err_mean"]) / (sc["err_std"] + 1e-9)
            anom[idx] = _sig(z)
        for row, a in zip(new, anom):
            row["anomaly_score"] = float(a)
            row["warmup"] = int(a == 0.0)
            self.rows.append(row)
        self._events_to_bus(new)
        return k

    # ------------------------------------------------------------------ #
    def composite(self, df: pd.DataFrame, weights: dict) -> pd.Series:
        w = weights
        tot = sum(w.values()) or 1.0
        return ((w["anomaly"] * df["anomaly_score"] + w["liquidity"] * df["liq_stress"] +
                 w["event"] * df["event_risk"] + w["volatility"] * df["vol_score"]) / tot).clip(0, 1)

    def frame(self, weights: dict | None = None, threshold: float | None = None) -> pd.DataFrame:
        df = pd.DataFrame(self.rows)
        if df.empty:
            return df
        w = weights or self.weights
        thr = self.threshold if threshold is None else threshold
        df["composite_risk"] = self.composite(df, w)
        df["alert"] = (df["composite_risk"] > thr).astype(int)
        return df

    # edge-triggered bus messages (so the log stays readable) ---------------
    def _events_to_bus(self, new):
        w, thr = self.weights, self.threshold
        tot = sum(w.values()) or 1.0
        for r in new:
            comp = float(np.clip(
                (w["anomaly"] * r["anomaly_score"] + w["liquidity"] * r["liq_stress"] +
                 w["event"] * r["event_risk"] + w["volatility"] * r["vol_score"]) / tot, 0, 1))
            stress, anom, alert = r["liq_stress"] > STRESS_LEVEL, r["anomaly_score"] > ANOM_LEVEL, comp > thr
            t = r["tick"]
            if stress and not self._last["stress"]:
                self.bus.post("LiquidityAgent", "SIGNAL",
                              f"tick {t}: liquidity stress {r['liq_stress']:.2f} > {STRESS_LEVEL}")
            if anom and not self._last["anom"]:
                self.bus.post("AnomalyAgent", "SIGNAL",
                              f"tick {t}: reconstruction anomaly score {r['anomaly_score']:.3f}")
            if alert and not self._last["alert"]:
                self.bus.post("RiskOrchestrator", "ALERT",
                              f"tick {t}: composite {comp:.3f} > {thr} "
                              f"[anom {r['anomaly_score']:.2f} | liq {r['liq_stress']:.2f} | "
                              f"evt {r['event_risk']:.2f} | vol {r['vol_score']:.2f}]")
            # attribute detection only to injections whose window is still open
            for p in list(self._pending_detect):
                if t < p["at_tick"]:
                    continue
                p["peak"] = max(p.get("peak", 0.0), comp)
                if alert:
                    p["detected_tick"] = t
                    delay = t - p["at_tick"]
                    self.bus.post("RiskOrchestrator", "ALERT",
                                  f"DETECTED '{p['kind']}' {delay} ticks "
                                  f"({delay * 15}s market time) after injection")
                    self._pending_detect.remove(p)
                elif t > p["at_tick"] + p["span"] + DETECT_WINDOW:
                    p["missed"] = True
                    self.bus.post("RiskOrchestrator", "INFO",
                                  f"no alert within {DETECT_WINDOW + p['span']} ticks of "
                                  f"'{p['kind']}' (composite peaked {p['peak']:.3f} "
                                  f"< threshold {thr}); lower the threshold to see it fire")
                    self._pending_detect.remove(p)
            self._last = dict(stress=stress, anom=anom, alert=alert)
