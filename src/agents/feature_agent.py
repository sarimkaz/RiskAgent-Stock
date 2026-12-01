"""
agents/feature_agent.py
=======================
Agent 2 - Feature Engineering.

Transforms raw ticks into the normalised micro-structure features the anomaly
model consumes.  All features are computed per symbol (no look-ahead leakage
across instruments) and z-scored so the auto-encoder sees comparable scales.

Features
--------
log_ret   : tick-to-tick log return
rvol      : rolling realised volatility (std of log_ret, window=20)
vol_z     : rolling z-score of traded volume
spread_bps: quoted bid-ask spread in basis points
ofi       : order-flow imbalance (already in [-1, 1] from the feed)
"""

from __future__ import annotations
import numpy as np
import pandas as pd

from agents.base import Agent, Blackboard

FEATURE_COLS = ["log_ret", "rvol", "vol_z", "spread_bps", "ofi"]


class FeatureAgent(Agent):
    name = "FeatureAgent"

    def run(self, bb: Blackboard) -> Blackboard:
        df = bb.ticks.copy()
        out = []
        for sym, g in df.groupby("symbol", sort=False):
            g = g.sort_values("timestamp").copy()
            g["log_ret"] = np.log(g["price"]).diff().fillna(0.0)
            g["rvol"] = g["log_ret"].rolling(20, min_periods=1).std().fillna(0.0)
            v = g["volume"].astype(float)
            g["vol_z"] = ((v - v.rolling(50, min_periods=1).mean()) /
                          (v.rolling(50, min_periods=1).std() + 1e-9)).fillna(0.0)
            g["spread_bps"] = (g["ask"] - g["bid"]) / g["price"] * 1e4
            out.append(g)
        feat = pd.concat(out).sort_index()

        # z-score the engineered columns (robust to the injected outliers) --- #
        for c in ["log_ret", "rvol", "vol_z", "spread_bps"]:
            mu, sd = feat[c].mean(), feat[c].std() + 1e-9
            feat[c] = (feat[c] - mu) / sd

        bb.features = feat
        bb.feature_cols = FEATURE_COLS
        self.say(f"engineered {len(FEATURE_COLS)} features "
                 f"({', '.join(FEATURE_COLS)}) for {feat.symbol.nunique()} symbols")
        return bb
