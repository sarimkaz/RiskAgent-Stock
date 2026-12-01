"""
main.py
=======
End-to-end driver for RiskAgent-Stock.

    python src/main.py

Steps:
  1. (re)generate the synthetic datasets if absent
  2. run the six-agent pipeline via the RiskOrchestrator (timing each agent)
  3. persist artefacts (timeline, alerts, event calendar, metrics, messages)
  4. render all report figures

Runs on TensorFlow when available, otherwise on the scikit-learn fallback
(the active backend is printed and recorded in outputs/run_summary.json).
"""

from __future__ import annotations
import os
import sys
import json
import time

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd

from config import CONFIG, OUTPUT_DIR
from agents.base import Blackboard, MessageBus
from agents.data_agent import DataIngestionAgent
from agents.feature_agent import FeatureAgent
from agents.liquidity_agent import LiquidityAgent
from agents.anomaly_agent import AnomalyAgent
from agents.event_agent import EventAgent
from agents.risk_orchestrator import RiskOrchestrator
import visualize


def _seed_everything():
    np.random.seed(CONFIG.seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(CONFIG.seed)
    except Exception:
        pass


def main():
    t0 = time.time()
    _seed_everything()
    print("=" * 70)
    print("  RiskAgent-Stock : Multi-Agent Market-Risk & Anomaly System")
    print("=" * 70)

    bus = MessageBus()
    bb = Blackboard()

    # --- run agents individually so we can time each one ----------------- #
    orchestrator = RiskOrchestrator(bus)
    latency = {}
    for agent in orchestrator.pipeline:
        t = time.time()
        bb = agent.run(bb)
        latency[agent.name] = time.time() - t

    # fusion stage (orchestrator's own logic, minus re-running the pipeline)
    t = time.time()
    # reuse already-populated bb: call the fusion portion by re-invoking run
    # with a fresh orchestrator that skips sub-agents would duplicate work, so
    # we inline the fusion here via a dedicated method.
    bb = _fuse_only(orchestrator, bb)
    latency[orchestrator.name] = time.time() - t
    bb.latency = latency

    # --- persist artefacts ---------------------------------------------- #
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    bb.timeline.to_csv(os.path.join(OUTPUT_DIR, "risk_timeline.csv"), index=False)
    bb.event_calendar.to_csv(os.path.join(OUTPUT_DIR, "event_calendar.csv"),
                             index=False)
    bb.top_alerts.to_csv(os.path.join(OUTPUT_DIR, "top_alerts.csv"), index=False)
    bus.dump(os.path.join(OUTPUT_DIR, "agent_messages.log"))
    with open(os.path.join(OUTPUT_DIR, "event_report.txt"), "w") as f:
        f.write(bb.event["report"])

    summary = {
        "backend_anomaly": bb.anomaly["metrics"]["backend"],
        "backend_event": bb.event["backend"],
        "anomaly_metrics": {k: float(v) for k, v in bb.anomaly["metrics"].items()
                            if k != "backend"},
        "event_accuracy": float(bb.event["acc"]),
        "event_macro_f1": float(bb.event["macro_f1"]),
        "n_alerts": int(bb.timeline["alert"].sum()),
        "n_ticks": int(len(bb.timeline)),
        "latency_sec": {k: round(v, 3) for k, v in latency.items()},
        "wall_clock_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(OUTPUT_DIR, "run_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # --- cache blackboard for fast figure regeneration ------------------- #
    try:
        import pickle
        with open(os.path.join(OUTPUT_DIR, "_blackboard.pkl"), "wb") as f:
            pickle.dump(dict(bb), f)
    except Exception as e:
        print(f"[cache] blackboard not pickled: {e}")

    # --- export the AE + scalers so the live demo never retrains --------- #
    try:
        import export_artifacts
        export_artifacts.export(dict(bb))
    except Exception as e:
        print(f"[export] skipped: {e}")

    # --- figures --------------------------------------------------------- #
    print("-" * 70)
    visualize.generate_all(bb)

    print("-" * 70)
    print(json.dumps(summary, indent=2))
    print(f"\nDone in {summary['wall_clock_sec']}s. "
          f"Artefacts in {OUTPUT_DIR}/")
    return bb


def _fuse_only(orchestrator, bb):
    """Run just the orchestrator's fusion stage on an already-populated bb."""
    import numpy as np
    import pandas as pd
    from config import CONFIG
    from agents.risk_orchestrator import _sigmoid_z

    rng = np.random.default_rng(CONFIG.seed + 99)
    ticks = bb.ticks.copy().reset_index(drop=True)

    a = bb.anomaly
    anom_score = np.zeros(len(ticks))
    anom_score[a["anchors"]] = _sigmoid_z(a["errors"])
    s = pd.Series(anom_score).replace(0, np.nan).ffill().fillna(0.0)
    ticks["anomaly_score"] = s.values
    ticks["liq_stress"] = bb.liquidity["liq_stress"].values
    ticks["vol_score"] = _sigmoid_z(bb.features["rvol"].values)

    cal, cal_df = orchestrator._event_calendar(bb, rng)
    ticks["event_risk"] = [cal.get((r.symbol, int(r.day)), 0.05)
                           for r in ticks.itertuples()]
    ticks["composite_risk"] = (
        CONFIG.w_price_anomaly * ticks["anomaly_score"] +
        CONFIG.w_liquidity * ticks["liq_stress"] +
        CONFIG.w_event * ticks["event_risk"] +
        CONFIG.w_volatility * ticks["vol_score"]).clip(0, 1)
    ticks["alert"] = (ticks["composite_risk"] >
                      CONFIG.risk_alert_threshold).astype(int)
    bb.timeline = ticks
    bb.event_calendar = cal_df
    bb.top_alerts = (ticks[ticks.alert == 1]
                     .sort_values("composite_risk", ascending=False)
                     .head(10)[["timestamp", "symbol", "composite_risk",
                                "anomaly_score", "liq_stress", "event_risk"]])
    orchestrator.say(
        f"fused 4 signal streams; raised {int(ticks['alert'].sum()):,} "
        f"composite risk alerts", kind="ALERT")
    return bb


if __name__ == "__main__":
    main()
