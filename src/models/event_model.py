"""
models/event_model.py
=====================
The **Micro Language Model** that powers the Corporate-Event Agent.

It reads a short announcement-style headline and classifies it into one of
seven corporate-event types (ROUTINE, EARNINGS_BEAT, EARNINGS_MISS, MNA,
MGMT_EXIT, REGULATORY, FRAUD_PROBE), then converts the predicted class into an
intrinsic event-risk score via the `EVENT_RISK` table.

"Micro" is deliberate: the network is a compact word-embedding + recurrent
encoder (~0.2M parameters) that trains from scratch in seconds on CPU -- a
right-sized language model for a narrow financial-NLP task, in the spirit of
small/efficient domain LMs rather than billion-parameter generalists.

PRIMARY backend  : TensorFlow/Keras  Embedding -> Bi-GRU -> Dense(softmax).
FALLBACK backend : scikit-learn  TF-IDF -> MLPClassifier  (exposes loss_curve_
                   and the same predict/predict_proba interface) so the corpus
                   trains and every NLP figure renders without TensorFlow.
"""

from __future__ import annotations
import os
import re
import json
import numpy as np

try:
    import tensorflow as tf
    from tensorflow.keras import layers, Model
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    HAS_TF = True
except Exception:                      # pragma: no cover
    HAS_TF = False

from config import CONFIG, EVENT_LABELS, EVENT_RISK


_TOKEN_RE = re.compile(r"[a-z]+")


def _clean(text):
    return " ".join(_TOKEN_RE.findall(str(text).lower()))


class EventLanguageModel:
    """Compact headline classifier; backend chosen automatically."""

    def __init__(self):
        self.backend = "tensorflow" if HAS_TF else "sklearn-mlp"
        self.labels = EVENT_LABELS
        self._model = None
        self._tok = None          # TF tokenizer
        self._vec = None          # sklearn vectorizer

    # ------------------------------------------------------------------ #
    def _encode_tf(self, texts, fit=False):
        if fit:
            self._tok = Tokenizer(num_words=CONFIG.vocab_size, oov_token="<oov>")
            self._tok.fit_on_texts(texts)
        seq = self._tok.texts_to_sequences(texts)
        return pad_sequences(seq, maxlen=CONFIG.max_len, padding="post")

    def build(self):
        if HAS_TF:
            inp = layers.Input(shape=(CONFIG.max_len,))
            x = layers.Embedding(CONFIG.vocab_size, CONFIG.embed_dim,
                                 mask_zero=True)(inp)
            x = layers.Bidirectional(layers.GRU(CONFIG.lm_units))(x)
            x = layers.Dropout(0.3)(x)
            x = layers.Dense(32, activation="relu")(x)
            out = layers.Dense(len(self.labels), activation="softmax")(x)
            self._model = Model(inp, out, name="micro_event_lm")
            self._model.compile(
                optimizer=tf.keras.optimizers.Adam(2e-3),
                loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.neural_network import MLPClassifier
            self._vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                        max_features=CONFIG.vocab_size)
            self._model = MLPClassifier(
                hidden_layer_sizes=(64,), activation="relu", solver="adam",
                learning_rate_init=2e-3, max_iter=CONFIG.lm_epochs * 12,
                random_state=CONFIG.seed)
        return self

    # ------------------------------------------------------------------ #
    def fit(self, texts, labels):
        texts = [_clean(t) for t in texts]
        labels = np.asarray(labels)
        if HAS_TF:
            X = self._encode_tf(texts, fit=True)
            hist = self._model.fit(
                X, labels, epochs=CONFIG.lm_epochs, batch_size=CONFIG.lm_batch,
                validation_split=0.15, verbose=0)
            return {"loss": hist.history["loss"],
                    "val_loss": hist.history.get("val_loss", []),
                    "accuracy": hist.history.get("accuracy", []),
                    "val_accuracy": hist.history.get("val_accuracy", [])}
        else:
            X = self._vec.fit_transform(texts)
            self._model.fit(X, labels)
            return {"loss": list(self._model.loss_curve_), "val_loss": [],
                    "accuracy": [], "val_accuracy": []}

    # ------------------------------------------------------------------ #
    def predict_proba(self, texts):
        texts = [_clean(t) for t in texts]
        if HAS_TF:
            X = self._encode_tf(texts, fit=False)
            return self._model.predict(X, verbose=0)
        else:
            X = self._vec.transform(texts)
            return self._model.predict_proba(X)

    def predict(self, texts):
        proba = self.predict_proba(texts)
        ids = proba.argmax(axis=1)
        return [self.labels[i] for i in ids], proba

    def event_risk(self, texts):
        """Return (predicted_label, risk_score, confidence) per headline."""
        labels, proba = self.predict(texts)
        out = []
        for lab, p in zip(labels, proba):
            out.append((lab, EVENT_RISK[lab], float(p.max())))
        return out

    # ------------------------------------------------------------------ #
    #  Persistence  (so a live demo never has to retrain)
    # ------------------------------------------------------------------ #
    def save(self, directory):
        os.makedirs(directory, exist_ok=True)
        meta = {"backend": self.backend, "labels": self.labels}
        if HAS_TF:
            self._model.save(os.path.join(directory, "event_lm.keras"))
            with open(os.path.join(directory, "event_tokenizer.json"), "w") as f:
                f.write(self._tok.to_json())
        else:
            import joblib
            joblib.dump((self._vec, self._model),
                        os.path.join(directory, "event_lm_sklearn.joblib"))
        with open(os.path.join(directory, "event_meta.json"), "w") as f:
            json.dump(meta, f)

    @classmethod
    def load(cls, directory):
        with open(os.path.join(directory, "event_meta.json")) as f:
            meta = json.load(f)
        obj = cls()
        if meta["backend"] == "tensorflow":
            if not HAS_TF:
                raise RuntimeError("model was saved with TensorFlow, which is not installed")
            from tensorflow.keras.preprocessing.text import tokenizer_from_json
            obj._model = tf.keras.models.load_model(os.path.join(directory, "event_lm.keras"))
            with open(os.path.join(directory, "event_tokenizer.json")) as f:
                obj._tok = tokenizer_from_json(f.read())
        else:
            import joblib
            obj._vec, obj._model = joblib.load(os.path.join(directory, "event_lm_sklearn.joblib"))
        obj.backend = meta["backend"]
        return obj

    # ------------------------------------------------------------------ #
    #  Single-headline analysis for the live demo
    # ------------------------------------------------------------------ #
    def analyse(self, text, oov_warn=0.34, conf_warn=0.55):
        """Return a dict the UI can render directly (incl. reliability flags)."""
        cleaned = _clean(text)
        toks = cleaned.split()
        proba = self.predict_proba([text])[0]
        order = np.argsort(proba)[::-1]
        oov = 0
        if self.backend == "tensorflow" and toks:
            ids = self._tok.texts_to_sequences([cleaned])[0]
            oov = sum(1 for i in ids if i == 1)          # <oov> index
        elif toks:
            vocab = self._vec.vocabulary_
            oov = sum(1 for t in toks if t not in vocab)
        oov_frac = oov / max(len(toks), 1)
        top = self.labels[int(order[0])]
        conf = float(proba[order[0]])
        reliable = (conf >= conf_warn) and (oov_frac < oov_warn) and len(toks) >= 2
        return {
            "label": top, "risk": EVENT_RISK[top], "confidence": conf,
            "top3": [(self.labels[int(i)], float(proba[i])) for i in order[:3]],
            "oov_frac": oov_frac, "n_tokens": len(toks), "reliable": bool(reliable),
        }

    def summary(self):
        if HAS_TF:
            self._model.summary()
        else:
            print("[sklearn-mlp] TF-IDF(1,2) -> MLP(64) -> softmax(7)")
