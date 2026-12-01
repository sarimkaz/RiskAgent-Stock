"""
agents/event_agent.py
=====================
Agent 5 - Corporate-Event Intelligence (the Micro Language Model host).

Trains the compact headline classifier on a held-out split, reports NLP metrics
(accuracy, macro-F1, per-class confusion), and turns every announcement into an
(event_type, event_risk, confidence) triple that the orchestrator fuses into the
overall risk score.
"""

from __future__ import annotations
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             classification_report)

from agents.base import Agent, Blackboard
from models.event_model import EventLanguageModel
from config import CONFIG, EVENT_LABELS


class EventAgent(Agent):
    name = "EventAgent"

    def run(self, bb: Blackboard) -> Blackboard:
        ev = bb.events
        Xtr, Xte, ytr, yte = train_test_split(
            ev["text"].tolist(), ev["label_id"].to_numpy(),
            test_size=0.2, stratify=ev["label_id"], random_state=CONFIG.seed)

        lm = EventLanguageModel().build()
        self.say(f"training micro language model on backend='{lm.backend}' "
                 f"({len(Xtr):,} train / {len(Xte):,} test headlines)")
        history = lm.fit(Xtr, ytr)

        pred_labels, proba = lm.predict(Xte)
        pred_ids = proba.argmax(axis=1)
        acc = accuracy_score(yte, pred_ids)
        macro_f1 = f1_score(yte, pred_ids, average="macro")
        cm = confusion_matrix(yte, pred_ids, labels=range(len(EVENT_LABELS)))
        report = classification_report(
            yte, pred_ids, target_names=EVENT_LABELS, zero_division=0)

        # risk triple for every headline in the corpus
        triples = lm.event_risk(ev["text"].tolist())

        bb.event = dict(
            model=lm, history=history, acc=acc, macro_f1=macro_f1,
            confusion=cm, report=report, y_true=yte, y_pred=pred_ids,
            triples=triples, backend=lm.backend)
        self.say(f"accuracy={acc:.3f}  macro-F1={macro_f1:.3f}", kind="SIGNAL")
        return bb
