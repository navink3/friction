"""The harness walks forward honestly, and its leakage test fires on a stale price."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from pe_model.backtest import B0, B2, POINT, evaluate, nav_events, record_trial, walk_forward
from pe_model.backtest.splits import grouped_folds, segments
from pe_model.store import PointInTimeStore, Snapshot
from pe_model.synth.generate import SynthData, generate_profile


@pytest.fixture(scope="module")
def data() -> SynthData:
    return generate_profile("small", 7)


@pytest.fixture(scope="module")
def store(data: SynthData) -> PointInTimeStore:
    return PointInTimeStore(data.tables)


@pytest.fixture(scope="module")
def truth_events(data: SynthData) -> pd.DataFrame:
    q = data.truth["fund_quarterly"].merge(data.truth["funds"][["fund_id", "commitments"]])
    return pd.DataFrame(
        {
            "fund_id": q.fund_id,
            "as_of": q.as_of,
            "truth": q.true_lp_net,
            "commitments": q.commitments,
        }
    )


@pytest.fixture(scope="module")
def results(store: PointInTimeStore, truth_events: pd.DataFrame) -> dict[str, Any]:
    return evaluate([B0(), B2()], store, truth_events)


def test_leakage_test_fires_on_b0_in_the_planted_falls(results: dict[str, Any]) -> None:
    """B0 holds the last NAV while markets fall, so its error is predictable from public
    market returns: the test must reject, with a negative market coefficient."""
    b0 = results["B0"]
    assert b0["leakage"]["joint_p"] < 0.01
    assert b0["leakage"]["coef"]["market_1q"] < 0
    scored = b0["scored"]
    fall = scored[(scored.as_of >= "2008-09-01") & (scored.as_of <= "2009-03-31")]
    assert fall["rel_err"].mean() > 0.05, "B0 overvalues during the planted 2008-09 fall"


def test_stale_prices_cost_the_holders_who_stay(results: dict[str, Any]) -> None:
    """Same venue flows for both: the stale B0 leaks far more than B2."""
    assert results["B0"]["realised"]["L_bps"] > results["B2"]["realised"]["L_bps"] + 300


def test_b2_is_more_accurate_than_b0_against_the_truth(results: dict[str, Any]) -> None:
    assert results["B2"]["summary"]["mae"] < results["B0"]["summary"]["mae"]


def test_reported_nav_events_come_from_the_contract(
    store: PointInTimeStore, data: SynthData
) -> None:
    ev = nav_events(store)
    assert len(ev) == len(data.tables["fund_nav"])
    assert set(ev.columns) >= {"fund_id", "as_of", "truth"}


class Spy:
    """Records every snapshot time it is given."""

    name = "spy"

    def __init__(self) -> None:
        self.fits: list[pd.Timestamp] = []
        self.values: list[pd.Timestamp] = []

    def fit(self, snap: Snapshot, window_start: pd.Timestamp | None) -> None:
        self.fits.append(snap.at)

    def value(self, snap: Snapshot, fund_ids: Sequence[str]) -> pd.DataFrame:
        self.values.append(snap.at)
        return pd.DataFrame({POINT: 1.0}, index=pd.Index(list(fund_ids), name="fund_id"))


def test_walk_forward_fits_quarterly_on_earlier_data(
    store: PointInTimeStore, truth_events: pd.DataFrame
) -> None:
    spy = Spy()
    pred = walk_forward(spy, store, truth_events)
    assert len(spy.fits) == pred["fit_time"].nunique()
    assert sorted(set(spy.values)) == sorted(set(pd.DatetimeIndex(pred["as_of"])))
    assert (pred["fit_time"] < pred["as_of"]).all()
    assert len(set(spy.fits)) == len(spy.fits), "one fit per quarter"


def test_events_within_a_quarter_share_one_fit(store: PointInTimeStore) -> None:
    """Trades fall on many days; refitting on each date cost 1,072 fits on the large
    profile instead of about 100 (F-15). Events in one calendar quarter share a fit made
    a quarter before the first of them, and every event is valued at its own time."""
    days = pd.date_range("2015-01-05 21:00", "2015-12-28 21:00", freq="7D", tz="UTC")
    events = pd.DataFrame({"fund_id": "F0001", "as_of": days, "truth": np.nan})
    spy = Spy()
    pred = walk_forward(spy, store, events, allow_test=True)
    quarters = pd.PeriodIndex(days.tz_convert(None), freq="Q").nunique()
    assert len(spy.fits) == quarters
    assert sorted(spy.values) == list(days[pd.Index(days).isin(pred["as_of"])])
    assert (pred["fit_time"] < pred["as_of"]).all()
    first = pred.groupby(pd.PeriodIndex(pred["as_of"].dt.tz_convert(None), freq="Q"))
    for _, g in first:
        assert (g["fit_time"] == g["as_of"].min() - pd.DateOffset(months=3)).all()


def test_test_window_is_closed_unless_asked(
    store: PointInTimeStore, truth_events: pd.DataFrame
) -> None:
    closed = walk_forward(B0(), store, truth_events)
    opened = walk_forward(B0(), store, truth_events, allow_test=True)
    assert "test" not in set(closed["segment"])
    assert "test" in set(opened["segment"])


def test_segments_follow_the_split_spec() -> None:
    q = pd.Series(pd.date_range("2010-03-31", periods=40, freq="QE", tz="UTC"))
    seg = segments(q)
    assert list(seg.iloc[-8:]) == ["embargo"] + ["test"] * 7
    assert list(seg.iloc[-16:-8]) == ["embargo"] + ["validation"] * 7
    assert set(seg.iloc[:-16]) == {"train"}


def test_grouped_folds_keep_each_group_on_one_side() -> None:
    groups = pd.Series(np.repeat([f"M{i}" for i in range(20)], 5))
    for train, test in grouped_folds(groups, k=5):
        assert not set(groups.iloc[train]) & set(groups.iloc[test])


def test_specifications_tried_are_counted(tmp_path: Path) -> None:
    log = tmp_path / "trials.jsonl"
    record_trial("ridge", {"alpha": 1.0}, {"mae": 0.1}, path=log)
    record_trial("ridge", {"alpha": 10.0}, {"mae": 0.09}, path=log)
    lines = [json.loads(x) for x in log.read_text().splitlines()]
    assert [x["spec"]["alpha"] for x in lines] == [1.0, 10.0]
