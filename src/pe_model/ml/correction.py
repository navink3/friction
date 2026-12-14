"""Layer 1 correction network (decision of 28 Nov 2026; D-07).

A small network that outputs a *bounded* correction to the filter's log fair value:
correction = bound · tanh(f(x)), with an L2 penalty pulling it toward zero. Trained on the
filter's errors at truth moments (realised exits first, then the next unsmoothed NAV), never
on raw reported NAV. Trained as a deep ensemble; fitted only once truth events reach the
frozen cut-offs (config/cutoffs.yaml). It stays in the model only if it beats the filter
without it out of sample and the leakage test still passes.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from pe_model import config


class BoundedCorrection:
    def __init__(
        self,
        bound: float | None = None,
        hidden: int = 16,
        l2: float | None = None,
        epochs: int = 300,
        patience: int = 30,
        seeds: int | None = None,
    ) -> None:
        cfg = config.load("layer1")["correction"]
        self.bound = float(bound if bound is not None else cfg["bound"])
        self.l2 = float(l2 if l2 is not None else cfg["l2"])
        self.hidden, self.epochs, self.patience = hidden, epochs, patience
        self.seeds = seeds or int(config.load("cutoffs")["reporting"]["network_ensemble_seeds"])
        self.members: list[Any] = []

    @staticmethod
    def eligible(n_truth: int, n_exits: int) -> bool:
        cut = config.load("cutoffs")["model_selection"]
        return (
            n_truth >= cut["layer1_correction_min_truth_events"]
            and n_exits >= cut["layer1_correction_min_exits"]
        )

    def _build(self, n_in: int, seed: int) -> Any:
        os.environ.setdefault("KERAS_BACKEND", "tensorflow")
        import keras

        keras.utils.set_random_seed(seed)
        reg = keras.regularizers.L2(self.l2)
        inp = keras.Input((n_in,))
        h = keras.layers.Dense(self.hidden, activation="relu", kernel_regularizer=reg)(inp)
        h = keras.layers.Dropout(0.1, seed=seed)(h)
        raw = keras.layers.Dense(
            1, activation="tanh", kernel_regularizer=reg, bias_regularizer=reg
        )(h)
        out = keras.layers.Rescaling(self.bound)(raw)
        model = keras.Model(inp, out)
        model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mae")
        return model

    def fit(self, x: np.ndarray, log_error: np.ndarray) -> BoundedCorrection:
        """`log_error` = log(truth / filter estimate): what the correction should add."""
        import keras

        x = np.asarray(x, dtype=float)
        self.mu, self.sd = x.mean(axis=0), x.std(axis=0) + 1e-9
        xs = (x - self.mu) / self.sd
        y = np.clip(np.asarray(log_error, dtype=float), -self.bound, self.bound)
        stop = keras.callbacks.EarlyStopping(patience=self.patience, restore_best_weights=True)
        self.members = []
        for seed in range(self.seeds):
            m = self._build(x.shape[1], seed)
            m.fit(
                xs,
                y,
                epochs=self.epochs,
                batch_size=32,
                validation_split=0.2,
                callbacks=[stop],
                verbose=0,
            )
            self.members.append(m)
        return self

    def predict_members(self, x: np.ndarray) -> np.ndarray:
        xs = (np.asarray(x, dtype=float) - self.mu) / self.sd
        return np.array([np.asarray(m(xs, training=False)).ravel() for m in self.members])

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Log correction to add to the filter's estimate (within ±bound)."""
        return np.asarray(self.predict_members(x).mean(axis=0))
