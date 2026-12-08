"""Unit V - TensorFlow / Keras functional-API twin of the PyTorch ETA network."""
from __future__ import annotations

import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tensorflow as tf  # noqa: E402
from tensorflow import keras  # noqa: E402

from .dl_data import CAT_COLS, ETAPrep, ETATensors  # noqa: E402
from .eta_torch import EMB_DIMS  # noqa: E402


def build_keras(n_num: int, seq_shape: tuple[int, int], cardinalities: list[int], hidden: int = 32) -> keras.Model:
    seq_in = keras.Input(shape=seq_shape, name="seq")
    num_in = keras.Input(shape=(n_num,), name="num")
    cat_in = keras.Input(shape=(len(CAT_COLS),), dtype="int32", name="cat")
    h = keras.layers.GRU(hidden, name="gru")(seq_in)
    embs = [keras.layers.Flatten()(keras.layers.Embedding(card, EMB_DIMS[c], name=f"emb_{c}")(cat_in[:, i:i + 1]))
            for i, (c, card) in enumerate(zip(CAT_COLS, cardinalities))]
    x = keras.layers.Concatenate()([h, num_in, *embs])
    x = keras.layers.Dense(128, activation="relu")(x)
    x = keras.layers.Dropout(0.1)(x)
    x = keras.layers.Dense(64, activation="relu")(x)
    out = keras.layers.Dense(1, name="eta")(x)
    return keras.Model([seq_in, num_in, cat_in], out, name="SpatioTemporalETANet_TF")


class _MAEMinutes(keras.callbacks.Callback):
    def __init__(self, va: ETATensors, prep: ETAPrep):
        super().__init__()
        self.va, self.prep = va, prep
        self.maes: list[float] = []

    def on_epoch_end(self, epoch, logs=None):
        p = self.model.predict([self.va.seq, self.va.num, self.va.cat], batch_size=4096, verbose=0).ravel()
        mae = float(np.mean(np.abs((p - self.va.y) * self.prep.y_std)))
        self.maes.append(mae)
        logs["val_mae_min"] = mae


def train_tf(tr: ETATensors, va: ETATensors, prep: ETAPrep, epochs: int = 18, bs: int = 512,
             lr: float = 2e-3, seed: int = 18, patience: int = 5):
    keras.utils.set_random_seed(seed)
    model = build_keras(tr.num.shape[1], tr.seq.shape[1:], prep.cardinalities)
    model.compile(optimizer=keras.optimizers.Adam(lr), loss=keras.losses.Huber(delta=1.0))
    mae_cb = _MAEMinutes(va, prep)
    cbs = [mae_cb,
           keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=0),
           keras.callbacks.EarlyStopping(monitor="val_mae_min", mode="min", patience=patience,
                                         restore_best_weights=True)]
    t0 = time.perf_counter()
    h = model.fit([tr.seq, tr.num, tr.cat], tr.y, validation_data=([va.seq, va.num, va.cat], va.y),
                  epochs=epochs, batch_size=bs, shuffle=True, callbacks=cbs, verbose=0)
    hist = pd.DataFrame({"epoch": np.arange(1, len(h.history["loss"]) + 1), "train_loss": h.history["loss"],
                         "val_loss": h.history["val_loss"], "val_mae": mae_cb.maes})
    return model, hist, {"train_seconds": time.perf_counter() - t0, "params": int(model.count_params()),
                         "best_val_mae": float(min(mae_cb.maes)), "epochs_run": len(hist)}


def predict(model, t: ETATensors, prep: ETAPrep) -> np.ndarray:
    return model.predict([t.seq, t.num, t.cat], batch_size=4096, verbose=0).ravel() * prep.y_std + prep.y_mean
