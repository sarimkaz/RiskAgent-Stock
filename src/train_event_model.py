"""
train_event_model.py
====================
Train the micro language model ONCE, save it, and record honest evaluation
numbers, so the live demo loads it in a second instead of retraining.

    python src/train_event_model.py

Produces
--------
outputs/models/event_lm.keras  (+ tokenizer / meta)     the saved model
outputs/demo_cache/event_eval.json                       3 accuracy numbers
outputs/demo_cache/headline_samples.json                 pre-computed answers
                                                         (used by offline mode)

Training data = original corpus train split  +  broader v2 corpus.
Evaluation    = (a) original test split   (comparable to the 93.4% KPI)
                (b) fresh v2 draw         (same phrasing family)
                (c) HELD-OUT paraphrases  (different wording; the honest one)
"""

from __future__ import annotations
import os
import sys
import json
import time

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

from config import CONFIG, DATA_DIR, OUTPUT_DIR, EVENT_LABELS
from models.event_model import EventLanguageModel
import event_corpus_v2 as v2

MODEL_DIR = os.path.join(OUTPUT_DIR, "models")
CACHE_DIR = os.path.join(OUTPUT_DIR, "demo_cache")

SAMPLE_HEADLINES = [
    "SEBI imposes penalty on HDFC Bank",
    "Infosys CEO resigns",
    "TCS Q2 profit rises 12% beating estimates",
    "HDFC Bank shares tumble after weak quarterly results",
    "RBI fines ICICI Bank for KYC violations",
    "Reliance to buy stake in retail startup",
    "Forensic audit uncovers suspicious transactions at the lender",
    "Wipro announces date of annual general meeting",
]


def main():
    t0 = time.time()
    np.random.seed(CONFIG.seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(CONFIG.seed)
    except Exception:
        pass

    orig = pd.read_csv(os.path.join(DATA_DIR, "corporate_events.csv"))
    # SAME split as EventAgent, so the original test set stays untouched.
    o_tr, o_te, y_tr, y_te = train_test_split(
        orig["text"].tolist(), orig["label_id"].to_numpy(), test_size=0.2,
        stratify=orig["label_id"], random_state=CONFIG.seed)

    aug = v2.generate_v2(n_per_class=420)
    X_train = o_tr + aug["text"].tolist()
    y_train = np.concatenate([y_tr, aug["label_id"].to_numpy()])

    lm = EventLanguageModel().build()
    print(f"[train] backend={lm.backend}  train={len(X_train):,} headlines")
    lm.fit(X_train, y_train)
    print(f"[train] fitted in {time.time() - t0:.1f}s")

    def score(texts, ids):
        _, proba = lm.predict(texts)
        pred = proba.argmax(axis=1)
        return {"n": len(texts),
                "accuracy": float(accuracy_score(ids, pred)),
                "macro_f1": float(f1_score(ids, pred, average="macro"))}

    fresh = v2.generate_v2(n_per_class=60, seed=CONFIG.seed + 1000)
    held = v2.held_out_df()
    ev = {
        "original_test_split": score(o_te, y_te),
        "v2_fresh_draw": score(fresh["text"].tolist(), fresh["label_id"].to_numpy()),
        "held_out_paraphrases": score(held["text"].tolist(), held["label_id"].to_numpy()),
        "backend": lm.backend,
        "n_train": len(X_train),
    }
    # which held-out headlines does it still get wrong? (for the demo Q&A)
    _, proba = lm.predict(held["text"].tolist())
    held = held.assign(pred=[EVENT_LABELS[i] for i in proba.argmax(1)],
                       conf=proba.max(1))
    ev["held_out_errors"] = held[held.pred != held.label][
        ["text", "label", "pred", "conf"]].round(3).to_dict("records")

    lm.save(MODEL_DIR)
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(os.path.join(CACHE_DIR, "event_eval.json"), "w") as f:
        json.dump(ev, f, indent=2)
    samples = {h: lm.analyse(h) for h in SAMPLE_HEADLINES}
    with open(os.path.join(CACHE_DIR, "headline_samples.json"), "w") as f:
        json.dump(samples, f, indent=2)

    print("-" * 64)
    for k in ("original_test_split", "v2_fresh_draw", "held_out_paraphrases"):
        r = ev[k]
        print(f"{k:24s} n={r['n']:4d}  acc={r['accuracy']:.3f}  macroF1={r['macro_f1']:.3f}")
    print(f"held-out misses: {len(ev['held_out_errors'])}")
    for e in ev["held_out_errors"]:
        print(f"   {e['label']:13s} -> {e['pred']:13s} ({e['conf']:.0%})  {e['text']}")
    print("-" * 64)
    for h, a in samples.items():
        flag = "" if a["reliable"] else "  [LOW-RELIABILITY]"
        print(f"{a['confidence']:5.0%} {a['label']:13s} risk={a['risk']:.2f}{flag}  | {h}")
    print(f"\nSaved model -> {MODEL_DIR}   (total {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
