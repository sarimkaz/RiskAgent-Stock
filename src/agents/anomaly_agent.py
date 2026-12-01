"""
agents/anomaly_agent.py
======================
Agent 4 - Price/Volume Anomaly Detection.

Owns the LSTM auto-encoder.  It builds look-back windows from the engineered
features, trains the auto-encoder on the full stream (unsupervised - it never
sees the ground-truth labels), calibrates a reconstruction-error threshold, and
writes a per-window anomaly score + flag back to the blackboard.  Ground-truth
labels are used only afterwards, for scoring (precision/recall/ROC).
"""

from __future__ import annotations
import numpy as np
from sklearn.metrics import (roc_auc_score, precision_score, recall_score,
                             f1_score)

from agents.base import Agent, Blackboard
from models.anomaly_model import LSTMAutoEncoder, build_sequences


class AnomalyAgent(Agent):
    name = "AnomalyAgent"

    def run(self, bb: Blackboard) -> Blackboard:
        feats, cols = bb.features, bb.feature_cols
        X, y, anchors = build_sequences(feats, cols, stride=3)
        self.say(f"built {len(X):,} look-back windows "
                 f"(seq_len={X.shape[1]}, feat={X.shape[2]})")

        model = LSTMAutoEncoder(n_features=X.shape[2]).build(X.shape[2])
        self.say(f"training LSTM auto-encoder on backend='{model.backend}'")
        history = model.fit(X)

        errors, flags = model.predict(X)
        model.calibrate(errors)                       # mean + k*sigma
        flags = (errors > model.threshold_).astype(int)

        # --- scoring against injected ground truth ------------------------- #
        auc = roc_auc_score(y, errors) if y.sum() else float("nan")
        prec = precision_score(y, flags, zero_division=0)
        rec = recall_score(y, flags, zero_division=0)
        f1 = f1_score(y, flags, zero_division=0)

        bb.anomaly = dict(
            model=model, X=X, y=y, anchors=anchors, errors=errors,
            flags=flags, threshold=model.threshold_, history=history,
            metrics=dict(auc=auc, precision=prec, recall=rec, f1=f1,
                         backend=model.backend),
        )
        self.say(f"AUC={auc:.3f}  P={prec:.3f}  R={rec:.3f}  F1={f1:.3f}  "
                 f"flagged={int(flags.sum()):,}", kind="SIGNAL")
        return bb
