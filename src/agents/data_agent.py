"""
agents/data_agent.py
====================
Agent 1 - Data Ingestion.

Responsible for sourcing the raw market feed (tick panel) and the corporate
announcement stream, validating them and placing them on the blackboard.  In a
production deployment this is where an exchange multicast / websocket adapter
would live; here it reads the reproducible synthetic feed (or regenerates it).
"""

from __future__ import annotations
import os
import pandas as pd

from agents.base import Agent, Blackboard
from config import DATA_DIR
import data_generation as dg


class DataIngestionAgent(Agent):
    name = "DataIngestionAgent"

    def run(self, bb: Blackboard) -> Blackboard:
        tick_path = os.path.join(DATA_DIR, "hf_ticks.csv")
        evt_path = os.path.join(DATA_DIR, "corporate_events.csv")

        if not os.path.exists(tick_path):
            dg.generate_tick_data()
        if not os.path.exists(evt_path):
            dg.generate_event_corpus()

        ticks = pd.read_csv(tick_path, parse_dates=["timestamp"])
        events = pd.read_csv(evt_path)

        # --- lightweight data-quality gate --------------------------------- #
        assert {"price", "volume", "bid", "ask", "ofi"}.issubset(ticks.columns)
        bad = int((ticks["ask"] < ticks["bid"]).sum())

        bb.ticks = ticks
        bb.events = events
        self.say(f"ingested {len(ticks):,} ticks / {ticks.symbol.nunique()} "
                 f"symbols and {len(events):,} headlines "
                 f"(crossed-quote errors: {bad})")
        return bb
