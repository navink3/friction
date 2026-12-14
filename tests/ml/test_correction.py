"""The correction network's three safety tests."""

from __future__ import annotations

import numpy as np
import pytest
import statsmodels.api as sm

from pe_model.ml.correction import BoundedCorrection

pytestmark = pytest.mark.slow


def _x(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(n, 5))


def test_no_planted_signal_means_almost_no_correction() -> None:
    x = _x(1500, 0)
    noise = np.random.default_rng(1).normal(0, 0.05, len(x))
    net = BoundedCorrection(seeds=2).fit(x, noise)
    pred = net.predict(_x(500, 2))
    assert np.abs(pred).mean() < 0.02  # against an error spread of 0.05


def test_a_planted_non_linear_effect_is_recovered() -> None:
    x = _x(3000, 3)
    signal = 0.1 * np.tanh(2 * x[:, 0] * x[:, 1])
    y = signal + np.random.default_rng(4).normal(0, 0.02, len(x))
    net = BoundedCorrection(seeds=2).fit(x, y)
    xt = _x(1000, 5)
    truth = 0.1 * np.tanh(2 * xt[:, 0] * xt[:, 1])
    r2 = 1 - np.mean((net.predict(xt) - truth) ** 2) / np.var(truth)
    assert r2 > 0.5, r2
    assert np.abs(net.predict(xt * 100)).max() <= 0.2 + 1e-6  # bounded


def test_leakage_test_stays_quiet_with_the_correction_on() -> None:
    """Errors that load on a public market feature are removed by the correction, so the
    corrected errors no longer predict from it."""
    x = _x(3000, 6)
    market = x[:, 0]
    err = -0.08 * market + np.random.default_rng(7).normal(0, 0.03, len(x))
    net = BoundedCorrection(seeds=2).fit(x, err)
    xt = _x(1500, 8)
    err_t = -0.08 * xt[:, 0] + np.random.default_rng(9).normal(0, 0.03, len(xt))
    before = sm.OLS(err_t, sm.add_constant(xt[:, 0])).fit()
    after = sm.OLS(err_t - net.predict(xt), sm.add_constant(xt[:, 0])).fit()
    assert before.pvalues[1] < 1e-6
    assert after.pvalues[1] > 0.05 or abs(after.params[1]) < 0.01


def test_eligibility_follows_the_frozen_cutoffs() -> None:
    assert not BoundedCorrection.eligible(499, 200)
    assert not BoundedCorrection.eligible(800, 99)
    assert BoundedCorrection.eligible(500, 100)
