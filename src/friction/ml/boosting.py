"""Gradient-boosted quantile regression that keeps monotonic constraints.

The design calls for a gradient-boosted quantile model with monotonic
constraints, fitted with MAE for the median. LightGBM 4.7 refuses monotonic constraints
with both its built-in ``quantile`` and ``l1`` objectives. scikit-learn's
HistGradientBoostingRegressor accepts them with ``loss="quantile"`` but its predictions
are not monotonic (checked on this environment, 28 Nov 2026), so it must not be used.

Both built-in objectives fail because they re-fit leaf values to residual quantiles after
each tree is grown. That step ignores the constraints. Supplying the pinball loss as a
custom objective (gradient of the pinball loss, unit Hessian) skips the re-fit, so the
tree builder's constraints hold. The median is the 0.5 quantile, which is the MAE fit.
Recorded as D-08 in logs/decisions.md.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import lightgbm
import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted

Objective = Callable[
    [NDArray[np.float64], NDArray[np.float64], NDArray[np.float64] | None],
    tuple[NDArray[np.float64], NDArray[np.float64]],
]


def pinball_objective(alpha: float) -> Objective:
    """Gradient and unit Hessian of the pinball loss at quantile ``alpha``.

    Three arguments, because LightGBM passes sample weights only to objectives that
    accept them; a two-argument objective would silently ignore the weights.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")

    def objective(
        y_true: NDArray[np.float64],
        y_pred: NDArray[np.float64],
        weight: NDArray[np.float64] | None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        grad = np.where(y_true < y_pred, 1.0 - alpha, -alpha)
        hess = np.ones_like(y_true, dtype=float)
        if weight is not None:
            grad = grad * weight
            hess = hess * weight
        return grad, hess

    return objective


def weighted_quantile(values: ArrayLike, alpha: float, weights: ArrayLike | None = None) -> float:
    """Quantile of ``values``; with weights, the lower weighted quantile."""
    v = np.asarray(values, dtype=float)
    if weights is None:
        return float(np.quantile(v, alpha))
    w = np.asarray(weights, dtype=float)
    order = np.argsort(v)
    cum = np.cumsum(w[order])
    idx = int(np.searchsorted(cum, alpha * cum[-1]))
    return float(v[order][min(idx, len(v) - 1)])


class MonotoneQuantileBoost(RegressorMixin, BaseEstimator):
    """LightGBM fitted to one quantile, with monotonic constraints that hold.

    ``monotone_constraints`` takes +1 (may only rise), -1 (may only fall) or 0 per feature.
    """

    def __init__(
        self,
        alpha: float = 0.5,
        monotone_constraints: Sequence[int] | None = None,
        n_estimators: int = 400,
        learning_rate: float = 0.05,
        num_leaves: int = 15,
        min_child_samples: int = 20,
        subsample: float = 1.0,
        colsample_bytree: float = 1.0,
        reg_lambda: float = 0.0,
        random_state: int = 0,
    ) -> None:
        self.alpha = alpha
        self.monotone_constraints = monotone_constraints
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.random_state = random_state

    def fit(
        self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> MonotoneQuantileBoost:
        x_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        self.init_ = weighted_quantile(y_arr, self.alpha, sample_weight)
        params: dict[str, Any] = {
            "objective": pinball_objective(self.alpha),
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "min_child_samples": self.min_child_samples,
            "subsample": self.subsample,
            "subsample_freq": 1 if self.subsample < 1.0 else 0,
            "colsample_bytree": self.colsample_bytree,
            "reg_lambda": self.reg_lambda,
            "random_state": self.random_state,
            "deterministic": True,
            "force_row_wise": True,
            "verbose": -1,
        }
        if self.monotone_constraints is not None:
            if len(self.monotone_constraints) != x_arr.shape[1]:
                raise ValueError("one monotone constraint is needed per feature")
            params["monotone_constraints"] = list(self.monotone_constraints)
            params["monotone_constraints_method"] = "advanced"
        self.booster_ = lightgbm.LGBMRegressor(**params)
        self.fallback_ = False
        if x_arr.shape[0] < 2 * self.min_child_samples or not np.any(np.ptp(x_arr, axis=0) > 0):
            self.fallback_ = True  # too little data to grow a tree: predict the quantile
            self.n_features_in_ = x_arr.shape[1]
            return self
        try:
            self._fit_booster(x_arr, y_arr, sample_weight)
        except lightgbm.basic.LightGBMError:
            self.fallback_ = True
        self.n_features_in_ = x_arr.shape[1]
        return self

    def _fit_booster(
        self,
        x_arr: NDArray[np.float64],
        y_arr: NDArray[np.float64],
        sample_weight: ArrayLike | None,
    ) -> None:
        self.booster_.fit(
            x_arr,
            y_arr,
            sample_weight=None if sample_weight is None else np.asarray(sample_weight, float),
            init_score=np.full(len(y_arr), self.init_),
        )

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        check_is_fitted(self, "booster_")
        if self.fallback_:
            return np.full(np.asarray(X).shape[0], self.init_, dtype=float)
        raw = np.asarray(self.booster_.predict(np.asarray(X, dtype=float)), dtype=float)
        return raw + self.init_
