"""The factor model recovers planted betas; the nowcast never looks ahead."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from pe_model.layer1.factor_model import fit_dimson, fit_hierarchical, fit_panel
from pe_model.layer1.nowcast import FactorNowcast
from pe_model.store import assert_no_lookahead
from pe_model.synth.generate import generate_profile

COLS = ["market_l0", "market_l1", "market_l2"]


def _planted(
    n_funds: int, n_q: int, seed: int = 0
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], np.ndarray]:
    """Unsmoothed log returns = alpha + b0 m_t + b1 m_{t-1} + b2 m_{t-2} + noise, per fund."""
    rng = np.random.default_rng(seed)
    q = pd.date_range("2005-03-31", periods=n_q + 2, freq="QE", tz="UTC")
    m = rng.normal(0.02, 0.08, n_q + 2)
    design = pd.DataFrame(
        {
            "market_l0": m,
            "market_l1": np.r_[np.nan, m[:-1]],
            "market_l2": np.r_[np.nan, np.nan, m[:-2]],
        },
        index=q,
    )
    true = rng.normal([1.0, 0.3, 0.1], [0.15, 0.05, 0.05], size=(n_funds, 3))
    rows = []
    for i in range(n_funds):
        for t in range(2, n_q + 2):
            y = 0.005 + design.iloc[t][COLS].to_numpy() @ true[i] + rng.normal(0, 0.03)
            rows.append({"fund_id": f"F{i:03d}", "as_of": q[t], "ret_unsmoothed": np.expm1(y)})
    return pd.DataFrame(rows), {"buyout": design}, true


def test_dimson_recovers_each_funds_full_sensitivity() -> None:
    panel, designs, true = _planted(20, 60)
    strategy = pd.Series("buyout", index=panel.fund_id.unique())
    b = fit_dimson(panel, designs, strategy)
    est = np.array([sum(b.total(f, "buyout")[1].values()) for f in sorted(strategy.index)])
    err = np.abs(est - true.sum(axis=1))
    # Standard error of each summed beta is about 0.05-0.08 here.
    assert err.mean() <= 0.06
    assert err.max() <= 0.25


def test_panel_recovers_the_strategy_average() -> None:
    panel, designs, true = _planted(30, 40)
    strategy = pd.Series("buyout", index=panel.fund_id.unique())
    b = fit_panel(panel, designs, strategy)
    assert sum(b.strategy_coef["buyout"]) == pytest.approx(true.sum(axis=1).mean(), abs=0.05)


@pytest.mark.slow
def test_hierarchical_pooling_beats_per_fund_estimates_on_short_histories() -> None:
    """With 8 quarters per fund, shrinkage toward the strategy mean wins."""
    panel, designs, true = _planted(40, 8, seed=3)
    strategy = pd.Series("buyout", index=panel.fund_id.unique())
    vintage = pd.Series(2005, index=strategy.index)
    h = fit_hierarchical(panel, designs, strategy, vintage)
    funds = sorted(strategy.index)
    est_h = np.array([sum(h.total(f, "buyout")[1].values()) for f in funds])
    ols = []
    for f in funds:
        g = panel[panel.fund_id == f].merge(designs["buyout"], left_on="as_of", right_index=True)
        x = np.c_[np.ones(len(g)), g[COLS].to_numpy()]
        coef = np.linalg.lstsq(x, np.log1p(g.ret_unsmoothed.to_numpy()), rcond=None)[0]
        ols.append(coef[1:].sum())
    err_h = np.abs(est_h - true.sum(axis=1)).mean()
    err_ols = np.abs(np.array(ols) - true.sum(axis=1)).mean()
    assert err_h < err_ols


def test_nowcast_passes_the_no_lookahead_test() -> None:
    tables = generate_profile("small", 7).tables
    funds = list(tables["funds"]["fund_id"])

    def run(snap):  # type: ignore[no-untyped-def]
        model = FactorNowcast("dimson")
        model.fit(snap, None)
        return model.value(snap, funds)

    assert_no_lookahead(run, tables, ["2012-07-01 12:00+00:00", "2020-04-15 21:00+00:00"])


def test_many_funds_over_few_quarters_do_not_identify_a_strategy() -> None:
    # 40 funds x 9 quarters is 360 rows, but factor columns vary only by date: 9 distinct
    # design rows cannot pin a constant and three betas with the MIN_DOF margin.
    panel, designs, _ = _planted(40, 9)
    strategy = pd.Series("buyout", index=panel.fund_id.unique())
    for fit in (fit_dimson, fit_panel):
        b = fit(panel, designs, strategy)
        assert "buyout" not in b.strategy_coef


def test_a_factor_flat_over_the_window_is_not_fitted() -> None:
    panel, designs, _ = _planted(20, 40)
    designs["buyout"]["flat_l0"] = 0.0
    strategy = pd.Series("buyout", index=panel.fund_id.unique())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        b = fit_dimson(panel, designs, strategy)
    assert "buyout" not in b.strategy_coef
    assert b.coef.empty
