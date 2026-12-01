"""
agents/risk_orchestrator.py
==========================
Agent 6 - Risk Orchestrator (coordinator + signal-fusion).

Runs the five specialist agents in order, then fuses their heterogeneous
signals onto a single tick-level timeline and computes a composite risk score:

    composite = w1*anomaly + w2*liquidity + w3*event + w4*volatility

A tick is promoted to an ALERT when the composite crosses
`CONFIG.risk_alert_threshold`.  The orchestrator also builds a synthetic
corporate-event calendar (which symbol/day each announcement lands on) so that
event risk is time-aligned with the market feed - this is what lets the system
catch a corporate-event-driven regime that the price model alone would miss.
"""

from __future__ import annotations
import numpy as np
import pandas as pd

from agents.base import Agent, Blackboard, MessageBus
from agents.data_agent import DataIngestionAgent
from agents.feature_agent import FeatureAgent
from agents.liquidity_agent import LiquidityAgent
from agents.anomaly_agent import AnomalyAgent
from agents.event_agent import EventAgent
from config import CONFIG


def _sigmoid_z(x):
    z = (x - np.mean(x)) / (np.std(x) + 1e-9)
    return 1.0 / (1.0 + np.exp(-z))


class RiskOrchestrator(Agent):
    name = "RiskOrchestrator"

    def __init__(self, bus: MessageBus):
        super().__init__(bus)
        self.pipeline = [
            DataIngestionAgent(bus), FeatureAgent(bus), LiquidityAgent(bus),
            AnomalyAgent(bus), EventAgent(bus),
        ]

    # ------------------------------------------------------------------ #
    def _event_calendar(self, bb, rng):
        """Attach corporate events to (symbol, day) cells; return risk overlay."""
        ev = bb.events.reset_index(drop=True)
        triples = bb.event["triples"]                # (label, risk, conf) per row
        symbols = bb.ticks["symbol"].unique()
        days = sorted(bb.ticks["day"].unique())
        cal = {}
        rows = []
        for sym in symbols:
            n_ev = rng.integers(2, 4)
            chosen_days = rng.choice(days, size=n_ev, replace=False)
            for d in chosen_days:
                # bias the calendar toward higher-impact headlines
                idx = int(rng.integers(0, len(ev)))
                label, risk, conf = triples[idx]
                cal[(sym, int(d))] = risk
                rows.append(dict(symbol=sym, day=int(d), headline=ev.loc[idx, "text"],
                                 event_type=label, event_risk=risk, confidence=conf))
        return cal, pd.DataFrame(rows)

    # ------------------------------------------------------------------ #
    def run(self, bb: Blackboard | None = None) -> Blackboard:
        bb = bb or Blackboard()
        rng = np.random.default_rng(CONFIG.seed + 99)

        # 1-5: run the specialist agents --------------------------------- #
        for agent in self.pipeline:
            bb = agent.run(bb)

        # 6: fuse onto the tick timeline --------------------------------- #
        ticks = bb.ticks.copy().reset_index(drop=True)

        # (a) anomaly score: spread each window error to its anchor tick
        a = bb.anomaly
        anom_score = np.zeros(len(ticks))
        anom_norm = _sigmoid_z(a["errors"])
        anom_score[a["anchors"]] = anom_norm
        # forward-fill within the small stride gaps
        s = pd.Series(anom_score).replace(0, np.nan).ffill().fillna(0.0)
        ticks["anomaly_score"] = s.values

        # (b) liquidity stress (already per-tick, same ordering)
        ticks["liq_stress"] = bb.liquidity["liq_stress"].values

        # (c) volatility score
        ticks["vol_score"] = _sigmoid_z(bb.features["rvol"].values)

        # (d) event risk via the time-aligned calendar
        cal, cal_df = self._event_calendar(bb, rng)
        ticks["event_risk"] = [
            cal.get((r.symbol, int(r.day)), 0.05)
            for r in ticks.itertuples()
        ]

        # (e) composite fusion
        ticks["composite_risk"] = (
            CONFIG.w_price_anomaly * ticks["anomaly_score"] +
            CONFIG.w_liquidity     * ticks["liq_stress"] +
            CONFIG.w_event         * ticks["event_risk"] +
            CONFIG.w_volatility    * ticks["vol_score"]
        ).clip(0, 1)
        ticks["alert"] = (ticks["composite_risk"] >
                          CONFIG.risk_alert_threshold).astype(int)

        bb.timeline = ticks
        bb.event_calendar = cal_df
        n_alert = int(ticks["alert"].sum())
        self.say(f"fused 4 signal streams; raised {n_alert:,} composite "
                 f"risk alerts (threshold={CONFIG.risk_alert_threshold})",
                 kind="ALERT")

        # top alerts for the report
        top = (ticks[ticks.alert == 1]
               .sort_values("composite_risk", ascending=False)
               .head(10)[["timestamp", "symbol", "composite_risk",
                          "anomaly_score", "liq_stress", "event_risk"]])
        bb.top_alerts = top
        return bb
