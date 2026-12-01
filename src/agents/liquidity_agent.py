"""
agents/liquidity_agent.py
========================
Agent 3 - Liquidity Logistics.

Monitors the "plumbing" of the market and produces a per-tick liquidity-stress
score in [0, 1].  This is the "high-frequency liquidity logistics" component:
it watches how cheaply and deeply the book can absorb flow and flags regimes
where executing size becomes expensive.

Metrics
-------
spread_bps : quoted half-spread cost (round-trip, bps)
amihud     : Amihud illiquidity = |return| / traded-value  (price impact per Rs)
depth_proxy: inverse of (spread x |OFI|) - thin, one-sided books score low
stress     : min-max blend of the above, exponentially smoothed
"""

from __future__ import annotations
import numpy as np
import pandas as pd

from agents.base import Agent, Blackboard


def _minmax(s):
    lo, hi = np.nanpercentile(s, 1), np.nanpercentile(s, 99)
    return np.clip((s - lo) / (hi - lo + 1e-9), 0, 1)


class LiquidityAgent(Agent):
    name = "LiquidityAgent"

    def run(self, bb: Blackboard) -> Blackboard:
        df = bb.ticks.copy()
        out = []
        for sym, g in df.groupby("symbol", sort=False):
            g = g.sort_values("timestamp").copy()
            ret = np.log(g["price"]).diff().abs().fillna(0.0)
            traded_value = (g["price"] * g["volume"]).replace(0, np.nan)
            g["amihud"] = (ret / traded_value * 1e9).fillna(0.0)     # scaled
            g["spread_bps"] = (g["ask"] - g["bid"]) / g["price"] * 1e4
            g["depth_proxy"] = 1.0 / (g["spread_bps"] * (g["ofi"].abs() + 0.1) + 1e-6)
            out.append(g)
        liq = pd.concat(out).sort_index()

        stress = (0.45 * _minmax(liq["spread_bps"]) +
                  0.40 * _minmax(liq["amihud"]) +
                  0.15 * (1 - _minmax(liq["depth_proxy"])))
        # exponential smoothing so isolated ticks don't over-trigger
        liq["liq_stress"] = pd.Series(stress, index=liq.index)\
            .ewm(span=10, adjust=False).mean().clip(0, 1)

        bb.liquidity = liq
        n_stress = int((liq["liq_stress"] > 0.75).sum())
        self.say(f"computed spread/Amihud/depth; "
                 f"{n_stress:,} ticks in high-liquidity-stress regime "
                 f"(>0.75)", kind="SIGNAL")
        return bb
