"""
export_artifacts.py
===================
Persist everything the *streaming* engine needs from a finished batch run, so a
live demo never retrains the 6-minute LSTM auto-encoder.

    python src/export_artifacts.py          # reads outputs/_blackboard.pkl

Writes
------
outputs/models/lstm_ae.keras      the trained LSTM auto-encoder
outputs/models/scalers.json       every constant the batch pipeline computed
                                  from the *whole* dataset (z-score means/stds,
                                  liquidity percentiles, error normalisation,
                                  alert threshold, fusion weights)

The batch agents compute these constants globally; a tick-by-tick engine has to
reuse the same numbers, otherwise its scores would not be comparable to the
numbers shown on the other tabs.
"""

from __future__ import annotations
import os
import sys
import json
import pickle

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd

from config import CONFIG, OUTPUT_DIR

MODEL_DIR = os.path.join(OUTPUT_DIR, "models")
FEATURE_COLS = ["log_ret", "rvol", "vol_z", "spread_bps", "ofi"]
Z_COLS = ["log_ret", "rvol", "vol_z", "spread_bps"]


def _raw_features(ticks: pd.DataFrame) -> pd.DataFrame:
    """Same arithmetic as FeatureAgent, before the global z-scoring."""
    out = []
    for _, g in ticks.groupby("symbol", sort=False):
        g = g.sort_values("timestamp").copy()
        g["log_ret"] = np.log(g["price"]).diff().fillna(0.0)
        g["rvol"] = g["log_ret"].rolling(20, min_periods=1).std().fillna(0.0)
        v = g["volume"].astype(float)
        g["vol_z"] = ((v - v.rolling(50, min_periods=1).mean()) /
                      (v.rolling(50, min_periods=1).std() + 1e-9)).fillna(0.0)
        g["spread_bps"] = (g["ask"] - g["bid"]) / g["price"] * 1e4
        out.append(g)
    return pd.concat(out).sort_index()


def export(bb) -> dict:
    os.makedirs(MODEL_DIR, exist_ok=True)

    # 1) the auto-encoder ---------------------------------------------------- #
    ae = bb["anomaly"]["model"]
    ae._model.save(os.path.join(MODEL_DIR, "lstm_ae.keras"))

    # 2) feature z-score constants (and a self-check against the batch run) -- #
    raw = _raw_features(bb["ticks"])
    stats = {c: [float(raw[c].mean()), float(raw[c].std() + 1e-9)] for c in Z_COLS}
    check = raw.copy()
    for c in Z_COLS:
        check[c] = (check[c] - stats[c][0]) / stats[c][1]
    feat = bb["features"]
    ok = all(np.allclose(check[c].to_numpy(), feat[c].to_numpy(), atol=1e-5)
             for c in Z_COLS)
    if not ok:
        raise RuntimeError("recomputed features differ from the batch run; "
                           "FeatureAgent logic has changed - update _raw_features()")

    # 3) liquidity min-max percentiles ------------------------------------- #
    liq = bb["liquidity"]
    pct = {c: [float(np.nanpercentile(liq[c], 1)), float(np.nanpercentile(liq[c], 99))]
           for c in ["spread_bps", "amihud", "depth_proxy"]}

    # 4) anomaly-score normalisation ------------------------------------- #
    err = np.asarray(bb["anomaly"]["errors"], dtype=float)
    rv = feat["rvol"].to_numpy(dtype=float)

    scalers = {
        "feature_cols": FEATURE_COLS,
        "feature_z": stats,
        "liq_pct": pct,
        "err_mean": float(err.mean()), "err_std": float(err.std()),
        "ae_threshold": float(bb["anomaly"]["threshold"]),
        "tail_k": 6, "seq_len": int(ae.seq_len),
        "rvol_z_mean": float(rv.mean()), "rvol_z_std": float(rv.std()),
        "weights": {"anomaly": CONFIG.w_price_anomaly, "liquidity": CONFIG.w_liquidity,
                    "event": CONFIG.w_event, "volatility": CONFIG.w_volatility},
        "alert_threshold": CONFIG.risk_alert_threshold,
    }
    with open(os.path.join(MODEL_DIR, "scalers.json"), "w") as f:
        json.dump(scalers, f, indent=2)
    print(f"[export] saved lstm_ae.keras + scalers.json -> {MODEL_DIR}")
    return scalers


if __name__ == "__main__":
    pkl = os.path.join(OUTPUT_DIR, "_blackboard.pkl")
    if not os.path.exists(pkl):
        sys.exit("outputs/_blackboard.pkl not found - run  python src/main.py  first")
    with open(pkl, "rb") as f:
        export(pickle.load(f))
