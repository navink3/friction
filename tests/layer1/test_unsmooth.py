"""Unsmoothing recovers true volatility."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from friction import config
from friction.layer1 import unsmooth as U
from friction.layer1.returns import reported_returns
from friction.store import PointInTimeStore
from friction.synth.generate import generate_profile


def _smoothed_panel(
    theta: tuple[float, float, float], n_funds: int = 400, n_q: int = 40, seed: int = 0
) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    true = rng.normal(0.02, 0.10, size=(n_funds, n_q + 2))
    obs = theta[0] * true[:, 2:] + theta[1] * true[:, 1:-1] + theta[2] * true[:, :-2]
    rows = [
        {
            "fund_id": f"F{i}",
            "as_of": pd.Timestamp("2000-03-31", tz="UTC") + pd.DateOffset(months=3 * t),
            "ret": obs[i, t],
        }
        for i in range(n_funds)
        for t in range(n_q)
    ]
    return pd.DataFrame(rows), true[:, 2:]


@pytest.mark.parametrize("theta", [(0.5, 0.3, 0.2), (0.7, 0.25, 0.05), (0.4, 0.4, 0.2)])
def test_glm_weights_are_recovered_from_autocorrelations(theta: tuple[float, float, float]) -> None:
    panel, _ = _smoothed_panel(theta)
    fitted = U.fit_glm(panel)
    np.testing.assert_allclose(fitted.theta, theta, atol=0.05)


def test_inversion_returns_the_true_series_given_the_weights() -> None:
    theta = (0.5, 0.3, 0.2)
    rng = np.random.default_rng(1)
    true = rng.normal(0.02, 0.1, 200)
    obs = np.convolve(true, theta)[: len(true)]
    model = U.Smoothing("glm", theta, len(true))
    rec = U.unsmooth_series(obs, model)
    # The start-up uses the series mean for unseen lags; after that the inversion is exact.
    np.testing.assert_allclose(rec[30:], true[30:], atol=1e-6)


def test_geltner_recovers_phi_and_volatility() -> None:
    rng = np.random.default_rng(2)
    rows = []
    phi = 0.4
    for i in range(300):
        true = rng.normal(0.02, 0.10, 60)
        obs = np.empty_like(true)
        obs[0] = true[0]
        for t in range(1, len(true)):
            obs[t] = (1 - phi) * true[t] + phi * obs[t - 1]
        rows += [
            {
                "fund_id": f"F{i}",
                "as_of": pd.Timestamp("2000-03-31", tz="UTC") + pd.DateOffset(months=3 * t),
                "ret": obs[t],
            }
            for t in range(len(true))
        ]
    panel = pd.DataFrame(rows)
    model = U.fit_geltner(panel)
    assert model.phi == pytest.approx(phi, abs=0.03)
    rec = U.unsmooth_panel(panel, {"x": model}, pd.Series("x", index=panel.fund_id.unique()))
    assert rec["ret_unsmoothed"].std() == pytest.approx(0.10, rel=0.05)


def test_non_invertible_glm_falls_back_to_geltner(monkeypatch: pytest.MonkeyPatch) -> None:
    panel, _ = _smoothed_panel((0.5, 0.3, 0.2), n_funds=50)
    monkeypatch.setattr(U, "fit_glm", lambda p: U.Smoothing("glm", (0.2, 0.3, 0.5), len(p)))
    assert U.fit(panel, "glm").kind == "geltner"


def test_unsmoothing_recovers_true_volatility_on_synthetic_funds() -> None:
    """Reported returns understate volatility; unsmoothed returns come within the frozen
    tolerance of the planted truth (config/thresholds.yaml, synthetic)."""
    tol = config.load("thresholds")["synthetic"]["unsmoothing_vol_recovery_rel"]
    d = generate_profile("small", 7)
    snap = PointInTimeStore(d.tables).as_known("2030-01-01 00:00+00:00")
    rr = reported_returns(snap)
    strategy = d.tables["funds"].set_index("fund_id")["strategy"]
    panel = U.unsmooth_panel(rr, U.fit_by_strategy(rr, strategy), strategy)

    q = d.truth["fund_quarterly"].sort_values(["fund_id", "day"]).copy()
    flow = q.groupby("fund_id").cum_calls.diff() - q.groupby("fund_id").cum_lp_dist.diff()
    q["true_ret"] = (q.true_lp_net - flow) / q.groupby("fund_id").true_lp_net.shift() - 1
    p = panel.merge(q[["fund_id", "as_of", "true_ret"]], on=["fund_id", "as_of"]).dropna()

    sd = p.groupby("fund_id")[["true_ret", "ret", "ret_unsmoothed"]].std().median()
    assert sd["ret"] < 0.8 * sd["true_ret"], "reported returns must look smoothed"
    assert abs(sd["ret_unsmoothed"] / sd["true_ret"] - 1) <= tol
