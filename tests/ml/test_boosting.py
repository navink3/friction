"""MonotoneQuantileBoost keeps its constraints and fits the requested quantile."""

from __future__ import annotations

import lightgbm
import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor

from friction.ml.boosting import MonotoneQuantileBoost, pinball_objective, weighted_quantile


def _data(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    noise = (1 + 0.5 * np.abs(x[:, 1])) * rng.standard_t(3, size=n)
    return x, x @ np.array([1.0, 2.0, -3.0]) + noise


def _monotone_on_random_lines(model: MonotoneQuantileBoost, signs: list[int]) -> bool:
    rng = np.random.default_rng(99)
    for _ in range(200):
        j = int(rng.integers(3))
        z = np.tile(rng.normal(size=3), (40, 1))
        z[:, j] = np.linspace(-3, 3, 40)
        step = np.diff(model.predict(z)) * signs[j]
        if np.any(step < -1e-12):
            return False
    return True


@pytest.mark.parametrize("alpha", [0.25, 0.5, 0.75])
def test_constraints_hold_and_quantile_is_close(alpha: float) -> None:
    x, y = _data(3000, seed=0)
    xt, yt = _data(3000, seed=1)
    signs = [1, 1, -1]
    model = MonotoneQuantileBoost(alpha=alpha, monotone_constraints=signs, learning_rate=0.1)
    model.fit(x, y)
    assert _monotone_on_random_lines(model, signs)
    assert abs(np.mean(yt <= model.predict(xt)) - alpha) < 0.03


def test_same_seed_same_predictions() -> None:
    x, y = _data(500, seed=0)
    a = MonotoneQuantileBoost(alpha=0.5, monotone_constraints=[1, 1, -1]).fit(x, y)
    b = MonotoneQuantileBoost(alpha=0.5, monotone_constraints=[1, 1, -1]).fit(x, y)
    assert np.array_equal(a.predict(x), b.predict(x))


def test_sample_weights_are_used() -> None:
    """Rows with zero weight must not move the fit (LightGBM drops weights for 2-arg objectives)."""
    x, y = _data(1000, seed=0)
    w = np.ones(len(y))
    w[:500] = 0.0
    y_shifted = y.copy()
    y_shifted[:500] += 100.0
    weighted = MonotoneQuantileBoost(alpha=0.5).fit(x, y_shifted, sample_weight=w)
    clean = MonotoneQuantileBoost(alpha=0.5).fit(x[500:], y[500:])
    assert np.median(np.abs(weighted.predict(x) - clean.predict(x))) < 1.0


def test_pinball_gradient_signs() -> None:
    grad, hess = pinball_objective(0.25)(np.array([0.0, 2.0]), np.array([1.0, 1.0]), None)
    assert grad.tolist() == [0.75, -0.25]
    assert hess.tolist() == [1.0, 1.0]
    with pytest.raises(ValueError):
        pinball_objective(1.0)


def test_weighted_quantile() -> None:
    assert weighted_quantile([1, 2, 3, 4], 0.5) == pytest.approx(2.5)
    assert weighted_quantile([1, 2, 3, 4], 0.5, [0, 0, 1, 1]) == 3.0


def test_library_limits_that_this_module_exists_for() -> None:
    """If either check stops holding after an upgrade, revisit D-08 in logs/decisions.md."""
    x, y = _data(800, seed=0)
    with pytest.raises(lightgbm.basic.LightGBMError):
        lightgbm.LGBMRegressor(
            objective="quantile", alpha=0.5, monotone_constraints=[1, 1, -1], verbose=-1
        ).fit(x, y)
    grid = np.zeros((50, 3))
    grid[:, 0] = np.linspace(-3, 3, 50)
    broken = 0
    for q in (0.1, 0.25, 0.5, 0.9):
        hgb = HistGradientBoostingRegressor(
            loss="quantile", quantile=q, monotonic_cst=[1, 1, -1], random_state=0
        ).fit(x, y)
        broken += int(np.any(np.diff(hgb.predict(grid)) < 0))
    assert broken > 0
