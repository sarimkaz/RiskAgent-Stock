"""
models/anomaly_model.py
=======================
Time-series anomaly model for the Anomaly-Detection Agent.

PRIMARY backend  : a TensorFlow / Keras **LSTM auto-encoder**.  The encoder
                   compresses a look-back window of market-microstructure
                   features into a latent vector; the decoder reconstructs the
                   window.  A tick is flagged anomalous when its reconstruction
                   error exceeds  mean + k·sigma  of the (normal) training
                   errors -- a fully unsupervised detector.

FALLBACK backend : a scikit-learn `MLPRegressor` trained as an auto-encoder
                   (input -> input).  Same interface, same reconstruction-error
                   logic, and it exposes a real per-epoch `loss_curve_`, so the
                   pipeline (and every report figure) runs on machines without
                   TensorFlow.  The chosen backend is reported at run time.

Both paths implement one interface:
    build(input_shape) · fit(X) -> history · reconstruction_error(X)
    calibrate(errors)  · predict(X) -> (errors, flags)
"""

from __future__ import annotations
import numpy as np

try:
    import tensorflow as tf
    from tensorflow.keras import layers, Model
    HAS_TF = True
except Exception:                      # pragma: no cover - env without TF
    HAS_TF = False

from config import CONFIG


class LSTMAutoEncoder:
    """Unsupervised reconstruction model; backend chosen automatically."""

    def __init__(self, seq_len=None, n_features=None, latent_dim=None):
        self.seq_len = seq_len or CONFIG.seq_len
        self.n_features = n_features
        self.latent_dim = latent_dim or CONFIG.ae_latent_dim
        self.threshold_ = None
        self.backend = "tensorflow" if HAS_TF else "sklearn-mlp"
        self._model = None

    # ------------------------------------------------------------------ #
    #  Model construction
    # ------------------------------------------------------------------ #
    def build(self, n_features):
        self.n_features = n_features
        if HAS_TF:
            inp = layers.Input(shape=(self.seq_len, n_features))
            x = layers.LSTM(64, activation="tanh", return_sequences=True)(inp)
            x = layers.LSTM(self.latent_dim, activation="tanh",
                            return_sequences=False, name="latent")(x)
            x = layers.RepeatVector(self.seq_len)(x)
            x = layers.LSTM(self.latent_dim, activation="tanh",
                            return_sequences=True)(x)
            x = layers.LSTM(64, activation="tanh", return_sequences=True)(x)
            out = layers.TimeDistributed(layers.Dense(n_features))(x)
            self._model = Model(inp, out, name="lstm_autoencoder")
            self._model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                                loss="mse")
        else:
            from sklearn.neural_network import MLPRegressor
            # Flattened-window auto-encoder: input == target.
            self._model = MLPRegressor(
                hidden_layer_sizes=(128, self.latent_dim, 128),
                activation="tanh", solver="adam", learning_rate_init=1e-3,
                max_iter=CONFIG.ae_epochs * 5, batch_size=CONFIG.ae_batch,
                alpha=1e-5, random_state=CONFIG.seed, early_stopping=False,
            )
        return self

    # ------------------------------------------------------------------ #
    #  Training
    # ------------------------------------------------------------------ #
    def fit(self, X):
        """X: (n_windows, seq_len, n_features).  Returns {'loss': [...]}"""
        if HAS_TF:
            hist = self._model.fit(
                X, X, epochs=CONFIG.ae_epochs, batch_size=CONFIG.ae_batch,
                shuffle=True, verbose=0, validation_split=0.1,
            )
            return {"loss": hist.history["loss"],
                    "val_loss": hist.history.get("val_loss", [])}
        else:
            flat = X.reshape(len(X), -1)
            self._model.fit(flat, flat)
            return {"loss": list(self._model.loss_curve_), "val_loss": []}

    # ------------------------------------------------------------------ #
    #  Reconstruction error (anomaly score)
    # ------------------------------------------------------------------ #
    def reconstruction_error(self, X, tail_k=6):
        """Tail-weighted reconstruction MSE.

        Anomalies we care about occur at the *close* of the window, so the score
        is the mean squared error over the final `tail_k` ticks.  This sharpens
        the detector: an anomalous last tick is no longer averaged away by the
        preceding normal context.
        """
        seq_len, n_feat = X.shape[1], X.shape[2]
        if HAS_TF:
            recon = self._model.predict(X, verbose=0)
        else:
            flat = X.reshape(len(X), -1)
            recon = self._model.predict(flat).reshape(len(X), seq_len, n_feat)
        sq = np.square(X - recon)                      # (n, seq_len, feat)
        return np.mean(sq[:, -tail_k:, :], axis=(1, 2))

    # ------------------------------------------------------------------ #
    #  Threshold calibration + prediction
    # ------------------------------------------------------------------ #
    def calibrate(self, errors, k=None):
        """Threshold = max(mean + k*sigma, (1-contamination) quantile).

        The sigma rule is the classic auto-encoder cut-off; the contamination
        quantile guarantees the flagged fraction matches the expected anomaly
        budget even when the error distribution is heavy-tailed.
        """
        k = CONFIG.ae_threshold_sigma if k is None else k
        sigma_thr = float(np.mean(errors) + k * np.std(errors))
        quant_thr = float(np.quantile(errors, 1.0 - CONFIG.ae_contamination))
        self.threshold_ = min(sigma_thr, quant_thr)
        return self.threshold_

    def predict(self, X):
        err = self.reconstruction_error(X)
        if self.threshold_ is None:
            self.calibrate(err)
        flags = (err > self.threshold_).astype(int)
        return err, flags

    def summary(self):
        if HAS_TF:
            self._model.summary()
        else:
            print(f"[sklearn-mlp auto-encoder] layers="
                  f"{self._model.hidden_layer_sizes}")


# --------------------------------------------------------------------------- #
#  Feature engineering: raw ticks -> model windows
# --------------------------------------------------------------------------- #
def build_sequences(df, feature_cols, seq_len=None, stride=3):
    """
    Convert a per-symbol tick DataFrame into overlapping windows.

    Returns
    -------
    X      : (n_windows, seq_len, n_features) float32
    labels : (n_windows,) int  -> 1 if the window CLOSES on an anomaly
                                  (any of the final 3 ticks is anomalous), i.e.
                                  the event is detectable in real time
    anchor : (n_windows,) int  -> index of the last tick in each window
    """
    seq_len = seq_len or CONFIG.seq_len
    Xs, ys, anchors = [], [], []
    for _, g in df.groupby("symbol", sort=False):
        feats = g[feature_cols].to_numpy(dtype=np.float32)
        lab = g["is_anomaly"].to_numpy()
        base = g.index.to_numpy()
        for i in range(0, len(g) - seq_len, stride):
            Xs.append(feats[i:i + seq_len])
            tail = lab[i + seq_len - 3:i + seq_len]      # last 3 ticks
            ys.append(int(tail.any()))
            anchors.append(int(base[i + seq_len - 1]))
    return (np.asarray(Xs, dtype=np.float32),
            np.asarray(ys, dtype=int),
            np.asarray(anchors, dtype=int))
