"""Sensitivity surfaces. Each cell is the price equation's own answer,
the price moves the way economics requires, and the surface is drawn for every strategy
that has reported."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from pe_model.evaluate import sensitivity as S
from pe_model.layer2.pacing import Pacing
from pe_model.layer2.solver import price
from pe_model.store import PointInTimeStore
from pe_model.synth.generate import generate_profile

PACE = Pacing(rc=0.3, rc_post=0.1, growth=0.12, life=10.0, bow=2.0, market=0.0, ip_years=5.0)
RETURNS = [0.06, 0.12, 0.18, 0.24]
SHIFTS = [-2.0, 0.0, 2.0]


def test_each_cell_is_the_price_equation() -> None:
    g = S.surface(PACE, 4.0, 0.3, RETURNS, SHIFTS)
    assert g.shape == (4, 3) and list(g.columns) == SHIFTS and list(g.index) == RETURNS
    dist, calls = PACE.project(100.0, 30.0, 4.0, life_shift=2.0)
    assert g.loc[0.18, 2.0] == pytest.approx(price(dist, calls, 0.18))


def test_price_falls_as_the_required_return_rises() -> None:
    g = S.surface(PACE, 4.0, 0.3, RETURNS, SHIFTS)
    assert (np.diff(g.to_numpy(), axis=0) < 0).all()


def test_exit_timing_matters_only_through_the_return_gap() -> None:
    """With no unfunded commitment, a buyer who requires exactly what the assets earn pays
    fair value whenever the exits come; one who requires more pays less the longer the
    wait, and one who requires less pays more."""
    g = S.surface(PACE, 4.0, 0.0, [0.06, 0.12, 0.18], SHIFTS)
    assert g.loc[0.12].to_numpy() == pytest.approx([100.0] * 3, abs=1e-6)
    assert (np.diff(g.loc[0.18].to_numpy()) < 0).all()
    assert (np.diff(g.loc[0.06].to_numpy()) > 0).all()


def test_surfaces_for_every_strategy_that_has_reported() -> None:
    small: Any = generate_profile("small", 7)
    store = PointInTimeStore(small.tables)
    snap = store.as_known(pd.Timestamp("2021-01-15", tz="UTC"))
    out = S.surfaces(snap)
    reported = set(
        snap.latest("funds")
        .set_index("fund_id")
        .loc[snap.latest("fund_nav")["fund_id"].unique(), "strategy"]
    )
    assert set(out) == reported
    cfg = S._cfg()
    for s in out.values():
        grid = np.array(s["price_pct_fv"])
        assert grid.shape == (len(cfg["required_returns"]), len(cfg["life_shifts_years"]))
        assert np.isfinite(grid).all()
        assert s["per_point_of_return"] < 0  # a higher required return, a lower price
        assert s["age"] >= 0 and 0 <= s["unfunded_share"] <= 5
    early = store.as_known(pd.Timestamp("2001-01-01", tz="UTC"))
    assert S.surfaces(early) == {"not_testable": "no fund with a reported NAV"}
