"""The correction network's wiring into Layer 1 (D-07). Its own safety tests are in
tests/ml/test_correction.py; these check what it learns from and when."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from pe_model.backtest.baselines import rollforward
from pe_model.layer1.corrected import FEATURES, CorrectedLayer1, level_gaps
from pe_model.store import PointInTimeStore
from pe_model.synth.generate import generate_profile

pytestmark = pytest.mark.slow

FIT = pd.Timestamp("2019-12-31 21:00", tz="UTC")
AT = pd.Timestamp("2020-03-31 21:00", tz="UTC")


@pytest.fixture(scope="module")
def store() -> PointInTimeStore:
    return PointInTimeStore(generate_profile("small", 7).tables)


@pytest.fixture(scope="module")
def fitted(store: PointInTimeStore) -> tuple[CorrectedLayer1, pd.DataFrame, list[str]]:
    m = CorrectedLayer1(seeds=1)
    m.fit(store.as_known(FIT), None)
    navs = store.as_known(pd.Timestamp("2200-01-01", tz="UTC")).latest("fund_nav")
    funds = sorted(navs.loc[navs["as_of"] == AT, "fund_id"].unique())
    est = m.value(store.as_known(AT), funds)
    return m, est, funds


def test_untrained_network_changes_nothing(
    fitted: tuple[CorrectedLayer1, pd.DataFrame, list[str]],
) -> None:
    m, est, _ = fitted
    assert m.net is None, "no logged pairs yet, so below the cut-offs"
    assert m.history[-1]["trained"] is False
    live = est["point"].notna()
    assert live.any()
    np.testing.assert_array_equal(est.loc[live, "point"], est.loc[live, "point_base"])
    assert (est["correction"] == 0).all()


def test_a_pair_exists_only_once_its_nav_is_known(
    store: PointInTimeStore, fitted: tuple[CorrectedLayer1, pd.DataFrame, list[str]]
) -> None:
    m, _, funds = fitted
    nav = store.as_known(pd.Timestamp("2200-01-01", tz="UTC")).latest("fund_nav")
    known = nav[(nav["as_of"] == AT) & nav["fund_id"].isin(funds)]["known_at"]
    first, last = pd.Timestamp(known.min()), pd.Timestamp(known.max())
    _, y0 = m.training_pairs(store.as_known(first - pd.Timedelta(seconds=1)))
    assert len(y0) == 0, "no NAV for the quarter is known yet"
    x1, y1 = m.training_pairs(store.as_known(last + pd.Timedelta(days=1)))
    assert 0 < len(y1) <= len(funds)
    assert x1.shape == (len(y1), len(FEATURES))
    assert np.all(np.isfinite(y1))


def test_level_gaps_match_the_filters_catch_up(store: PointInTimeStore) -> None:
    m = CorrectedLayer1(seeds=1)
    snap = store.as_known(AT)
    m.base.fit(snap, None)
    funds = snap.latest("funds").set_index("fund_id")
    rf = rollforward(snap, list(funds.index))
    rf = rf[rf["nav"].notna()]
    catch = m.base.top.catch_up(snap, rf)
    gaps = level_gaps(snap, m.base.top.smoothing, funds["strategy"])
    checked = 0
    for fid, v in catch.items():
        key = (fid, pd.Timestamp(rf.at[fid, "nav_as_of"]))
        if v != 0.0 and key in gaps.index:
            assert gaps.loc[key] == pytest.approx(v, abs=1e-12)
            checked += 1
    assert checked > 5


class _Constant:
    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.full(len(x), 0.1)


def test_a_trained_correction_scales_point_and_band_and_is_attributed(
    store: PointInTimeStore, fitted: tuple[CorrectedLayer1, pd.DataFrame, list[str]]
) -> None:
    m, _, funds = fitted
    m.net = _Constant()  # type: ignore[assignment]
    try:
        est = m.value(store.as_known(AT), funds)
    finally:
        m.net = None
    live = est["point_base"].notna() & (est["tier"] <= 2)
    assert live.any()
    for c in ("point", "p10", "p90"):
        ratio: Any = est.loc[live, c] / est.loc[live, f"{c}_base"]
        np.testing.assert_allclose(ratio, np.exp(0.1), rtol=1e-12)
    fid = str(est.index[live][0])
    assert m.components[fid]["correction"] == pytest.approx(0.1)
