"""The leakage test fires on a planted stale price and stays quiet on a true one."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from friction.backtest.interface import POINT
from friction.backtest.metrics import (
    leakage_by_horizon,
    leakage_features,
    leakage_test,
    with_errors,
)
from friction.store import PointInTimeStore
from friction.synth.generate import generate_profile


@pytest.fixture(scope="module")
def frames():  # type: ignore[no-untyped-def]
    d = generate_profile("small", 7)
    store = PointInTimeStore(d.tables)
    q = d.truth["fund_quarterly"].merge(d.truth["funds"][["fund_id", "commitments"]])
    q = q.sort_values(["fund_id", "as_of"])
    rng = np.random.default_rng(0)
    base = pd.DataFrame(
        {
            "fund_id": q.fund_id,
            "as_of": q.as_of,
            "truth": q.true_lp_net,
            "commitments": q.commitments,
        }
    )
    honest = base.assign(**{POINT: base.truth * np.exp(rng.normal(0, 0.03, len(base)))})
    # A stale price: last quarter's true value, adjusted for this quarter's flows.
    flow = q.groupby("fund_id").cum_calls.diff() - q.groupby("fund_id").cum_lp_dist.diff()
    stale = base.assign(**{POINT: (q.groupby("fund_id").true_lp_net.shift() + flow).to_numpy()})
    feats = lambda df: leakage_features(store, with_errors(df))  # noqa: E731
    return feats(honest), feats(stale)


def test_quiet_on_an_honest_price(frames) -> None:  # type: ignore[no-untyped-def]
    honest, _ = frames
    assert leakage_test(honest)["joint_p"] > 0.05
    for h, r in leakage_by_horizon(honest).items():
        assert r["joint_p"] > 0.01, h


def test_fires_on_a_stale_price(frames) -> None:  # type: ignore[no-untyped-def]
    _, stale = frames
    res = leakage_test(stale)
    assert res["joint_p"] < 1e-4
    assert res["coef"]["market_1q"] < 0
    assert leakage_by_horizon(stale)["quarterly"]["joint_p"] < 1e-4


def test_too_few_dates_is_not_informative(frames) -> None:  # type: ignore[no-untyped-def]
    """Public features vary by date only: seven quarters cannot identify seven parameters,
    so the test says nothing rather than a spurious rejection (found in the synthetic proof)."""
    honest, _ = frames
    dates = sorted(honest["as_of"].unique())[-7:]
    few = honest[honest["as_of"].isin(dates)]
    assert len(few) > 30, "many rows, few dates"
    assert np.isnan(leakage_test(few)["joint_p"])
