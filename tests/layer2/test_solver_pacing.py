"""The solver recovers the planted required return; pacing projects sensibly."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from friction import config
from friction.layer2.pacing import fit_pacing, scenarios
from friction.layer2.solver import implied_return, present_value, price
from friction.store import PointInTimeStore
from friction.synth.generate import SynthData, generate_profile
from friction.synth.valuation import project_flows


@pytest.fixture(scope="module")
def data() -> SynthData:
    return generate_profile("small", 7)


def test_price_and_implied_return_are_inverse() -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        dist = rng.uniform(0, 20, 30)
        calls = np.r_[rng.uniform(0, 10, 6), np.zeros(24)]
        r = rng.uniform(0.0, 0.4)
        assert implied_return(dist, calls, price(dist, calls, r)) == pytest.approx(r, abs=1e-9)
    assert np.isnan(implied_return(np.ones(4), np.zeros(4), 1e9))
    assert present_value(np.ones(4), np.zeros(4), [0.0, 0.1]).shape == (2,)


def test_worked_example_return_gap_of_three_points_over_three_years() -> None:
    """Assets grow 13%, buyer needs 16%, cash in three years -> about 92%."""
    dist = np.zeros(12)
    dist[-1] = 100 * 1.13**3
    assert price(dist, np.zeros(12), 0.16) / 100 == pytest.approx((1.13 / 1.16) ** 3)
    assert price(dist, np.zeros(12), 0.16) / 100 == pytest.approx(0.92, abs=0.005)


def test_solver_recovers_the_planted_required_return(data: SynthData) -> None:
    tol = config.load("thresholds")["synthetic"]["solver_required_return_abs"]
    t = data.truth["trades"]
    t = t[t.trade_id.notna()]
    errs = []
    for _, r in t.iterrows():
        dist, calls = project_flows(
            r.true_fv, r.unfunded, r.years_left, r.years_to_ip_end, r.growth
        )
        errs.append(implied_return(dist, calls, r.price) - r.r_star)
    assert len(errs) > 50
    assert np.max(np.abs(errs)) <= tol


def test_fitted_pacing_projects_full_distribution(data: SynthData) -> None:
    snap = PointInTimeStore(data.tables).as_known("2024-12-31 23:00+00:00")
    defaults = config.load("layer2")["pacing"]["defaults"]
    p = fit_pacing(snap, "buyout", defaults)
    assert 0.0 < p.rc <= 0.95 and 3.0 <= p.life <= 25.0 and -0.2 <= p.growth <= 0.4
    dist, calls = p.project(100.0, 20.0, age=4.0)
    assert dist.sum() > 100.0 and 0.0 < calls.sum() <= 20.0 + 1e-9  # not all unfunded gets called
    young = p.project(100.0, 0.0, age=1.0)[0]
    old = p.project(100.0, 0.0, age=10.0)[0]
    w = lambda d: float(np.sum(d * (np.arange(len(d)) + 1)) / d.sum())  # noqa: E731
    assert w(young) > w(old), "older stakes pay out sooner"
    s = scenarios(p)
    assert s["downside"]["growth"] < s["base"]["growth"] < s["upside"]["growth"]


def test_pacing_implied_returns_rank_like_the_planted_ones(data: SynthData) -> None:
    """Through the model's own pacing, implied returns order trades within a strategy as
    the planted ones do."""
    snap = PointInTimeStore(data.tables).as_known("2024-12-31 23:00+00:00")
    defaults = config.load("layer2")["pacing"]["defaults"]
    funds = data.truth["funds"].set_index("fund_id")
    fitted = {s: fit_pacing(snap, s, defaults) for s in funds.strategy.unique()}
    t = data.truth["trades"]
    t = t[t.trade_id.notna()]
    rows = []
    for _, r in t.iterrows():
        p = fitted[funds.at[r.fund_id, "strategy"]]
        age = (
            pd.Timestamp(r.as_of).tz_convert(None)
            - pd.Timestamp(funds.at[r.fund_id, "first_close"])
        ).days / 365.25
        dist, calls = p.project(r.true_fv, r.unfunded, age)
        rows.append(
            (implied_return(dist, calls, r.price), r.r_star, funds.at[r.fund_id, "strategy"])
        )
    a = pd.DataFrame(rows, columns=["implied", "planted", "strategy"]).dropna()
    # Levels differ by strategy (fitted growth is not the planted growth); the learned model
    # fits strategy intercepts. Within a strategy, ranks must agree.
    rho = a.groupby("strategy").apply(
        lambda g: stats.spearmanr(g.implied, g.planted).statistic if len(g) >= 5 else np.nan
    )
    assert rho.dropna().mean() > 0.6, rho
