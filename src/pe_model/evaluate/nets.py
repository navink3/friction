"""The classifier network rung (rung 7 of the ladder, as a classifier): a feed-forward
network with ReLU activations, dropout and an L1-L2 weight penalty, trained on binary
cross-entropy with class weights and early stopping, as a deep ensemble of seeds whose
probabilities are averaged (as `ml.network.FeedForwardEnsemble` does for regression).

Also `HuberEnsemble` (D-40): the regression network with Huber loss in place of MAE, the
compromise when MAE trains unstably. It is offered to the hyperparameter search
as one more setting and is otherwise the frozen network, member for member."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin

from pe_model.ml.network import FeedForwardEnsemble


class ClassifierEnsemble(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        hidden: tuple[int, ...] = (64, 32),
        dropout: float = 0.1,
        l1: float = 1e-5,
        l2: float = 1e-4,
        epochs: int = 200,
        batch_size: int = 32,
        patience: int = 20,
        seeds: int = 5,
        balanced: bool = True,
    ) -> None:
        self.hidden = hidden
        self.dropout = dropout
        self.l1 = l1
        self.l2 = l2
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.seeds = seeds
        self.balanced = balanced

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
        layers.append(keras.layers.Dense(1, activation="sigmoid"))
        model = keras.Sequential(layers)
        model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
        return model

    def fit(self, X: ArrayLike, y: ArrayLike) -> ClassifierEnsemble:
        import keras

        x = np.asarray(X, dtype=float)
        yy = np.asarray(y, dtype=int)
        self.classes_ = np.array([0, 1])
        n, pos = len(yy), int(yy.sum())
        weights = None
        if self.balanced and 0 < pos < n:
            weights = {0: n / (2.0 * (n - pos)), 1: n / (2.0 * pos)}
        stop = keras.callbacks.EarlyStopping(patience=self.patience, restore_best_weights=True)
        self.members_ = []
        for seed in range(self.seeds):
            m = self._build(x.shape[1], seed)
            m.fit(
                x,
                yy,
                epochs=self.epochs,
                batch_size=self.batch_size,
                validation_split=0.2,
                callbacks=[stop],
                class_weight=weights,
                verbose=0,
            )
            self.members_.append(m)
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        x = np.asarray(X, dtype=float)
        p = np.mean([m.predict(x, verbose=0).ravel() for m in self.members_], axis=0)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: ArrayLike) -> NDArray[np.int64]:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int64)


class HuberEnsemble(FeedForwardEnsemble):
    """The frozen regression network trained on Huber loss. The target is standardised
    before training, so `delta` is in standard deviations of the target."""

    def __init__(self, delta: float = 1.0, **settings: Any) -> None:
        super().__init__(**settings)
        self.delta = delta

    def _build(self, n_in: int, seed: int) -> Any:
        import keras

        model = super()._build(n_in, seed)
        model.compile(
            optimizer=keras.optimizers.Adam(1e-3), loss=keras.losses.Huber(delta=self.delta)
        )
        return model
