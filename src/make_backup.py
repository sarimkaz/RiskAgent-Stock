"""
make_backup.py
==============
Run this ONCE while everything works.  It writes the files the dashboard falls
back to when the live engine cannot run (dead TensorFlow, missing model, etc.):

    outputs/demo_cache/replay_recorded.csv   one full scripted session
    outputs/demo_cache/replay_bus.json       the agent messages, tagged by tick
    outputs/demo_cache/stream_benchmark.json measured per-tick latency
    (headline_samples.json / event_eval.json come from train_event_model.py)

    python src/make_backup.py [SYMBOL] [DAY]       default: HDFCBANK 3
"""

from __future__ import annotations
import os
import sys
import json
import time

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd

from config import DATA_DIR, OUTPUT_DIR
import streaming
from models.event_model import EventLanguageModel

CACHE = os.path.join(OUTPUT_DIR, "demo_cache")
FIG = os.path.join(OUTPUT_DIR, "figures")

# (tick, shock) - what the recorded demo does while it plays
SCRIPT = [(500, "spread_blowout"), (800, "flash_crash"),
          (1100, ("headline", "SEBI imposes penalty on HDFC Bank"))]


def main():
    symbol = sys.argv[1] if len(sys.argv) > 1 else "HDFCBANK"
    day = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    ok, why = streaming.available()
    if not ok:
        sys.exit(f"live engine not available: {why}")
    os.makedirs(CACHE, exist_ok=True)

    ticks = pd.read_csv(os.path.join(DATA_DIR, "hf_ticks.csv"), parse_dates=["timestamp"])
    cal = pd.read_csv(os.path.join(OUTPUT_DIR, "event_calendar.csv"))
    lm = EventLanguageModel.load(os.path.join(OUTPUT_DIR, "models"))

    # ---- 1) scripted recording, strictly one tick at a time ---------------- #
    eng = streaming.StreamEngine(ticks, cal, event_lm=lm).start(symbol, day)
    bus_out, seen = [], 0
    script = dict((t, s) for t, s in SCRIPT)
    lat = []
    while eng.i < eng.n:
        if eng.i in script:
            s = script[eng.i]
            if isinstance(s, tuple):
                eng.inject("headline", headline=s[1])
            else:
                eng.inject(s)
        t0 = time.perf_counter()
        eng.step(1)
        lat.append((time.perf_counter() - t0) * 1000)
        hist = eng.bus.history()
        for m in hist[seen:]:
            bus_out.append(dict(tick=eng.i - 1, sender=m.sender, kind=m.kind, text=m.payload))
        seen = len(hist)
    df = eng.frame()
    df.to_csv(os.path.join(CACHE, "replay_recorded.csv"), index=False)
    with open(os.path.join(CACHE, "replay_bus.json"), "w") as f:
        json.dump(bus_out, f, indent=1)

    # ---- 2) benchmark (honest numbers for the KPI card) ------------------- #
    lat = np.array(lat[40:])                      # drop warm-up / first-call overhead
    eng2 = streaming.StreamEngine(ticks, cal, event_lm=lm).start(symbol, day)
    t0 = time.perf_counter()
    n = 0
    while eng2.i < eng2.n:
        n += eng2.step(100)
    bulk = n / (time.perf_counter() - t0)
    bench = {"per_tick_ms_p50": float(np.percentile(lat, 50)),
             "per_tick_ms_p95": float(np.percentile(lat, 95)),
             "bulk_ticks_per_sec": float(bulk),
             "note": "causal engine incl. LSTM auto-encoder inference; "
                     "excludes training. Market tick interval is 15 s per symbol."}
    with open(os.path.join(CACHE, "stream_benchmark.json"), "w") as f:
        json.dump(bench, f, indent=2)

    # ---- 3) check what the offline tab will need ---------------------------- #
    figs = [f for f in os.listdir(FIG) if f.endswith(".png")] if os.path.isdir(FIG) else []
    need = ["headline_samples.json", "event_eval.json"]
    miss = [n_ for n_ in need if not os.path.exists(os.path.join(CACHE, n_))]
    print(f"recorded {len(df)} ticks, {len(bus_out)} bus messages, "
          f"{int(df.alert.sum())} alerts  ({symbol} session {day})")
    print(f"latency p50={bench['per_tick_ms_p50']:.1f} ms  p95={bench['per_tick_ms_p95']:.1f} ms  "
          f"bulk={bench['bulk_ticks_per_sec']:.0f} ticks/s")
    print(f"figures available offline: {len(figs)}/10")
    if miss:
        print("MISSING (run train_event_model.py):", ", ".join(miss))
    for m in bus_out:
        if m["kind"] == "ALERT" and "detected" in m["text"]:
            print("  ", m["tick"], m["text"])


if __name__ == "__main__":
    main()
