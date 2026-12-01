"""
whatif.py
=========
Re-score the saved risk timeline under different alert thresholds / fusion
weights, so a panel can drag a slider and see alert count and precision move.

Two precision definitions are reported, because the difference matters:

  strict      an alert counts only if the SAME tick is a ground-truth anomaly.
  tolerant    an alert counts if a ground-truth anomaly occurred in the previous
              `tol` ticks (default 10 = 2.5 min).  The detector's rolling
              features (20/50-tick windows) keep reacting after a spike, so a
              strict tick-match under-counts real detections.

Recall is tolerant in the matching way: a ground-truth anomaly is "caught" if an
alert fires within `tol` ticks after it.
"""

from __future__ import annotations
import numpy as np
import pandas as pd

COMPONENTS = {"anomaly": "anomaly_score", "liquidity": "liq_stress",
              "event": "event_risk", "volatility": "vol_score"}

PRESETS = {
    "As trained":              {"anomaly": 0.35, "liquidity": 0.25, "event": 0.30, "volatility": 0.10},
    "No event channel":        {"anomaly": 0.35, "liquidity": 0.25, "event": 0.00, "volatility": 0.10},
    "Price signals only":      {"anomaly": 0.60, "liquidity": 0.20, "event": 0.00, "volatility": 0.20},
    "Anomaly-heavy":           {"anomaly": 0.60, "liquidity": 0.15, "event": 0.15, "volatility": 0.10},
}


def _sessions(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["symbol", "day", "timestamp"]).reset_index(drop=True)


def prepare(tl: pd.DataFrame) -> dict:
    """Pre-compute everything that does not depend on weights/threshold."""
    d = _sessions(tl)
    sizes = d.groupby(["symbol", "day"]).size()
    if sizes.nunique() != 1:                      # equal-length sessions assumed
        raise ValueError("sessions have unequal length")
    n_s, L = len(sizes), int(sizes.iloc[0])
    arr = {k: d[c].to_numpy(float).reshape(n_s, L) for k, c in COMPONENTS.items()}
    y = d["is_anomaly"].to_numpy(int).reshape(n_s, L)
    return {"comp": arr, "y": y, "n_sessions": n_s, "L": L,
            "symbol": d["symbol"].to_numpy().reshape(n_s, L)[:, 0]}


def _window_any(a: np.ndarray, tol: int, forward: bool) -> np.ndarray:
    """a: (n_sessions, L) 0/1.  Is there a 1 within the previous (or next) tol ticks,
    inclusive of the current tick?"""
    if forward:
        a = a[:, ::-1]
    c = np.cumsum(a, axis=1)
    shifted = np.zeros_like(c)
    shifted[:, tol + 1:] = c[:, :-(tol + 1)] if tol + 1 < a.shape[1] else 0
    out = (c - shifted) > 0
    return out[:, ::-1] if forward else out


def evaluate(P: dict, weights: dict, threshold: float, tol: int = 10,
             symbols: list[str] | None = None) -> dict:
    w = {k: float(weights.get(k, 0)) for k in COMPONENTS}
    tot = sum(w.values()) or 1.0
    comp = sum(w[k] * P["comp"][k] for k in COMPONENTS) / tot
    comp = np.clip(comp, 0, 1)
    alert = (comp > threshold).astype(int)
    y = P["y"]
    if symbols:
        m = np.isin(P["symbol"], symbols)
        alert, y = alert[m], y[m]
    n_alert, n_y = int(alert.sum()), int(y.sum())
    strict_tp = int((alert & y).sum())
    near_prev = _window_any(y, tol, forward=False)
    tol_tp = int((alert.astype(bool) & near_prev).sum())
    caught = _window_any(alert, tol, forward=True)
    rec = float((caught & y.astype(bool)).sum() / max(n_y, 1))
    p_strict = strict_tp / n_alert if n_alert else float("nan")
    p_tol = tol_tp / n_alert if n_alert else float("nan")
    f1 = (2 * p_tol * rec / (p_tol + rec)) if n_alert and (p_tol + rec) > 0 else float("nan")
    return {"n_alerts": n_alert, "alert_rate": n_alert / alert.size,
            "precision_strict": p_strict, "precision_tol": p_tol,
            "recall_tol": rec, "f1_tol": f1, "n_gt": n_y}


def sweep(P, weights, thresholds, tol=10, symbols=None) -> pd.DataFrame:
    rows = []
    for t in thresholds:
        r = evaluate(P, weights, float(t), tol, symbols)
        r["threshold"] = float(t)
        rows.append(r)
    return pd.DataFrame(rows)
