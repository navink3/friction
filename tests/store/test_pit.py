"""The point-in-time store serves only what was known at the valuation moment."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from pe_model.contract import coerce
from pe_model.contract.tables import TABLES
from pe_model.store import (
    LookAheadError,
    PointInTimeStore,
    Snapshot,
    assert_no_lookahead,
    perturb_after,
)
from pe_model.synth.generate import generate_profile


@pytest.fixture(scope="module")
def tables() -> dict[str, pd.DataFrame]:
    return generate_profile("small", 7).tables


@pytest.fixture(scope="module")
def store(tables: dict[str, pd.DataFrame]) -> PointInTimeStore:
    return PointInTimeStore(tables)


TIMES = [
    "2008-10-15 13:00+00:00",
    "2012-05-20 09:30+00:00",
    "2020-03-16 21:00+00:00",
    "2022-06-30 12:00+00:00",
    "2024-12-31 23:00+00:00",
]


def test_every_table_returns_only_rows_known_by_then(
    store: PointInTimeStore, tables: dict[str, pd.DataFrame]
) -> None:
    for t in TIMES:
        snap = store.as_known(t)
        for name in TABLES:
            seen = snap.table(name)
            snap.check(seen)
            full = tables[name]
            assert len(seen) == int((full["known_at"] <= snap.at).sum()), (t, name)


def test_nav_received_20_may_is_invisible_before() -> None:
    """A 31 March NAV received on 20 May is invisible before 20 May."""
    nav = coerce(
        "fund_nav",
        pd.DataFrame(
            [
                {
                    "fund_id": "F1",
                    "nav": 100.0,
                    "currency": "USD",
                    "as_of": "2026-03-31T23:59:00+00:00",
                    "known_at": "2026-05-20T14:00:00+00:00",
                }
            ]
        ),
    )
    store = PointInTimeStore({"fund_nav": nav})
    assert store.as_known("2026-05-19 23:59+00:00").table("fund_nav").empty
    assert store.as_known("2026-05-20 13:59:59+00:00").table("fund_nav").empty
    assert len(store.as_known("2026-05-20 14:00+00:00").table("fund_nav")) == 1


def test_the_store_answers_for_a_moment_not_a_date(store: PointInTimeStore) -> None:
    before = store.as_known("2020-03-16 20:59:59+00:00").series("EQ-MKT", "total_return_index")
    after = store.as_known("2020-03-16 21:00:00+00:00").series("EQ-MKT", "total_return_index")
    assert len(after) == len(before) + 1
    assert after.index[-1] == pd.Timestamp("2020-03-16 21:00", tz="UTC")


def test_valuation_time_needs_a_time_zone(store: PointInTimeStore) -> None:
    with pytest.raises(ValueError, match="time zone"):
        store.as_known("2020-03-16")


def test_check_raises_on_a_later_record(
    store: PointInTimeStore, tables: dict[str, pd.DataFrame]
) -> None:
    snap = store.as_known("2015-01-01 00:00+00:00")
    with pytest.raises(LookAheadError):
        snap.check(tables["fund_nav"])


def test_restatement_is_used_only_once_known() -> None:
    rows = [
        {
            "fund_id": "F1",
            "nav": 100.0,
            "currency": "USD",
            "as_of": "2026-03-31T23:59:00+00:00",
            "known_at": "2026-05-20T14:00:00+00:00",
        },
        {
            "fund_id": "F1",
            "nav": 90.0,
            "currency": "USD",
            "as_of": "2026-03-31T23:59:00+00:00",
            "known_at": "2026-07-01T09:00:00+00:00",
        },
    ]
    store = PointInTimeStore({"fund_nav": coerce("fund_nav", pd.DataFrame(rows))})
    assert store.as_known("2026-06-01 00:00+00:00").latest("fund_nav")["nav"].tolist() == [100.0]
    assert store.as_known("2026-07-02 00:00+00:00").latest("fund_nav")["nav"].tolist() == [90.0]
    assert len(store.as_known("2026-07-02 00:00+00:00").table("fund_nav")) == 2


def test_capital_call_is_visible_from_its_notice(
    store: PointInTimeStore, tables: dict[str, pd.DataFrame]
) -> None:
    flows = tables["fund_cashflows"]
    call = flows[flows.flow_type == "capital_call"].iloc[0]
    assert call.known_at < call.as_of
    gap = store.as_known(call.known_at - pd.Timedelta(seconds=1)).table("fund_cashflows")
    seen = store.as_known(call.known_at).table("fund_cashflows")
    assert call.flow_id not in set(gap.flow_id)
    assert call.flow_id in set(seen.flow_id)


def test_returned_frames_cannot_change_the_store(store: PointInTimeStore) -> None:
    snap = store.as_known("2024-12-31 23:00+00:00")
    frame = snap.table("fund_nav")
    original = frame["nav"].sum()
    frame.loc[frame.index[0], "nav"] = -1e12
    assert snap.table("fund_nav")["nav"].sum() == original


# ------------------------------------------------------------- the no-look-ahead test


def _features(snap: Snapshot) -> dict[str, Any]:
    """A spread of typical features, written correctly against the snapshot."""
    nav = snap.latest("fund_nav").sort_values(["fund_id", "as_of"])
    last_nav = nav.groupby("fund_id")["nav"].last()
    flows = snap.table("fund_cashflows")
    mkt = snap.series("EQ-MKT", "total_return_index")
    hy = snap.series("SPRD-HY", "level")
    trades = snap.table("secondary_trades")
    marks = snap.latest("holdings")
    return {
        "last_nav": last_nav,
        "flows": flows.groupby("flow_type")["amount"].sum(),
        "mkt_63d": float(mkt.iloc[-1] / mkt.iloc[-64] - 1) if len(mkt) > 64 else np.nan,
        "hy": float(hy.iloc[-1]) if len(hy) else np.nan,
        "trade_px": trades["price_pct_nav"].reset_index(drop=True),
        "marks": float(marks["mark"].sum()),
        "fundamentals": snap.latest("company_financials")["revenue"].sum(),
    }


def test_correct_features_pass_the_no_lookahead_test(tables: dict[str, pd.DataFrame]) -> None:
    assert_no_lookahead(_features, tables, TIMES)


def test_the_no_lookahead_test_catches_leaks(tables: dict[str, pd.DataFrame]) -> None:
    """Two classic leaks: reading the raw table, and filtering on as_of instead of known_at."""

    def reads_everything(snap: Snapshot) -> float:
        return float(snap._store._tables["fund_nav"]["nav"].sum())

    def filters_on_as_of(snap: Snapshot) -> float:
        nav = snap._store._tables["fund_nav"]
        return float(nav.loc[nav.as_of <= snap.at, "nav"].sum())

    for leaky in (reads_everything, filters_on_as_of):
        with pytest.raises(LookAheadError):
            assert_no_lookahead(leaky, tables, TIMES[:3])


def test_perturbation_touches_only_later_rows(tables: dict[str, pd.DataFrame]) -> None:
    at = pd.Timestamp("2015-06-30 12:00", tz="UTC")
    changed = perturb_after(tables, at)
    for name, df in tables.items():
        early = df[df.known_at <= at].reset_index(drop=True)
        early2 = changed[name][changed[name].known_at <= at].reset_index(drop=True)
        pd.testing.assert_frame_equal(early, early2, obj=name)
    later = tables["fund_nav"][tables["fund_nav"].known_at > at]
    later2 = changed["fund_nav"][changed["fund_nav"].known_at > at]
    assert len(later2) == 2 * len(later)
    assert not np.allclose(later["nav"].to_numpy(), later2["nav"].to_numpy()[: len(later)])
