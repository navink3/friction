"""The filter tracks the true value, beats B2, and never looks ahead."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from friction.backtest import B2, evaluate
from friction.layer1 import filter as KF
from friction.layer1.model import IndexFilter
from friction.store import PointInTimeStore, assert_no_lookahead
from friction.synth.generate import generate_profile


def test_kalman_update_equals_the_exact_gaussian_posterior() -> None:
    """One update of a linear Gaussian model must match Bayes' rule computed directly."""
    rng = np.random.default_rng(0)
    a = rng.normal(size=(3, 3))
    prior = KF.Gaussian(rng.normal(size=3), a @ a.T + np.eye(3))
    h, r, y = np.array([0.5, 0.3, 0.2]), 0.04, 1.3
    post, _ = KF.update(prior, h, y, 0.1, r)
    info = np.linalg.inv(prior.cov) + np.outer(h, h) / r
    cov = np.linalg.inv(info)
    mean = cov @ (np.linalg.inv(prior.cov) @ prior.mean + h * (y - 0.1) / r)
    np.testing.assert_allclose(post.cov, cov, atol=1e-10)
    np.testing.assert_allclose(post.mean, mean, atol=1e-10)


def test_a_distribution_shrinks_the_variance_carried_forward() -> None:
    state = KF.initial(np.log(100.0), 0.01)
    after = KF.predict(state, 0.0, -50.0, 0.0)
    assert np.exp(after.mean[0]) == pytest.approx(50.0)
    assert after.cov[0, 0] == pytest.approx(0.01 * 4.0)  # value halves: log-variance x (100/50)^2


@pytest.fixture(scope="module")
def data():  # type: ignore[no-untyped-def]
    return generate_profile("small", 7)


def test_index_filter_never_looks_ahead(data) -> None:  # type: ignore[no-untyped-def]
    funds = list(data.tables["funds"]["fund_id"])

    def run(snap):  # type: ignore[no-untyped-def]
        m = IndexFilter()
        m.fit(snap, None)
        return m.value(snap, funds)

    assert_no_lookahead(run, data.tables, ["2016-06-30 21:00+00:00"])


@pytest.mark.slow
def test_index_filter_beats_b2_and_leaks_less(data) -> None:  # type: ignore[no-untyped-def]
    store = PointInTimeStore(data.tables)
    # Tiers 1-2 only: B2 cannot value a Tier 3 fund, so only these events compare like for like.
    q = data.truth["fund_quarterly"].merge(data.truth["funds"][["fund_id", "commitments", "tier"]])
    q = q[q.tier <= 2]
    ev = pd.DataFrame(
        {
            "fund_id": q.fund_id,
            "as_of": q.as_of,
            "truth": q.true_lp_net,
            "commitments": q.commitments,
        }
    )
    res = evaluate([B2(), IndexFilter()], store, ev)
    assert res["layer1"]["summary"]["mae"] < res["B2"]["summary"]["mae"]
    assert res["layer1"]["realised"]["L_bps"] < res["B2"]["realised"]["L_bps"]


def test_midas_benchmark_never_looks_ahead(data) -> None:  # type: ignore[no-untyped-def]
    from friction.layer1.midas import MidasNowcast, almon

    np.testing.assert_allclose(almon([0.0, 0.0]).sum(), 1.0)
    funds = list(data.tables["funds"]["fund_id"])

    def run(snap):  # type: ignore[no-untyped-def]
        m = MidasNowcast()
        m.fit(snap, None)
        return m.value(snap, funds)

    assert_no_lookahead(run, data.tables, ["2016-06-30 21:00+00:00"])
