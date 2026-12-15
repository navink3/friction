"""Feed-forward network challenger (rung 7 of the ladder), trained as a deep ensemble.

ReLU activations, dropout, an L1-L2 weight penalty, small batches and MAE loss;
inputs standardised. Each member uses its own seed and the predictions
are averaged (decision of 28 Nov 2026: deep ensembles). The spread across members is kept
as a diagnostic; bands still come from conformal calibration.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from friction import config


class FeedForwardEnsemble:
    def __init__(
        self,
        hidden: tuple[int, ...] = (64, 32),
        dropout: float = 0.1,
        l1: float = 1e-5,
        l2: float = 1e-4,
        epochs: int = 200,
        batch_size: int = 32,
        patience: int = 20,
        seeds: int | None = None,
    ) -> None:
        self.hidden = hidden
        self.dropout = dropout
        self.l1, self.l2 = l1, l2
        self.epochs, self.batch_size, self.patience = epochs, batch_size, patience
        self.seeds = seeds or int(config.load("cutoffs")["reporting"]["network_ensemble_seeds"])
        self.members: list[Any] = []

    def _build(self, n_in: int, seed: int) -> Any:
        os.environ.setdefault("KERAS_BACKEND", "tensorflow")
        import keras

        keras.utils.set_random_seed(seed)
        reg = keras.regularizers.L1L2(l1=self.l1, l2=self.l2)
        layers: list[Any] = [keras.Input((n_in,))]
        for width in self.hidden:
            layers += [
                keras.layers.Dense(width, activation="relu", kernel_regularizer=reg),
                keras.layers.Dropout(self.dropout, seed=seed),
            ]
        layers.append(keras.layers.Dense(1))
        model = keras.Sequential(layers)
        model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mae")
        return model

    def fit(self, x: np.ndarray, y: np.ndarray) -> FeedForwardEnsemble:
        import keras

        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        self.mu, self.sd = x.mean(axis=0), x.std(axis=0) + 1e-9
        self.y_mu, self.y_sd = float(y.mean()), float(y.std() + 1e-9)
        xs, ys = (x - self.mu) / self.sd, (y - self.y_mu) / self.y_sd
        stop = keras.callbacks.EarlyStopping(patience=self.patience, restore_best_weights=True)
        self.members = []
        for seed in range(self.seeds):
            m = self._build(x.shape[1], seed)
            m.fit(
                xs,
                ys,
                epochs=self.epochs,
                batch_size=self.batch_size,
                validation_split=0.2,
                callbacks=[stop],
                verbose=0,
            )
            self.members.append(m)
        return self

    def predict_members(self, x: np.ndarray) -> np.ndarray:
        xs = (np.asarray(x, dtype=float) - self.mu) / self.sd
        out = [m.predict(xs, verbose=0).ravel() * self.y_sd + self.y_mu for m in self.members]
        return np.array(out)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.predict_members(x).mean(axis=0))
