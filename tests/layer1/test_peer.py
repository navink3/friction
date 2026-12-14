"""Funds with no NAV: before its first report a fund with cash flows is valued from its own
flows and its cohort's multiple (D-22); a fund with no data at all from its cohort alone."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pe_model.backtest.interface import POINT
from pe_model.layer1.model import _compounded, flow_peer_value, peer_value
from pe_model.store import PointInTimeStore, Snapshot
from pe_model.synth.generate import generate_profile

SIGN = {"capital_call": 1.0, "distribution": -1.0}


def ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


def test_flows_grow_by_the_index_from_their_own_dates() -> None:
    index = pd.Series([1.0, 1.5, 2.0], index=[ts("2020-01-01"), ts("2020-07-01"), ts("2021-01-01")])
    flows = pd.DataFrame(
        {
            "flow_type": ["capital_call", "distribution", "distribution"],
            "amount": [100.0, 30.0, 999.0],
            "as_of": [ts("2020-01-01"), ts("2020-07-01"), ts("2022-01-01")],
        }
    )
    calls, dists = _compounded(flows, index, ts("2021-01-01"), SIGN)
    assert calls == pytest.approx(200.0)
    assert dists == pytest.approx(40.0), "the later distribution is not yet paid"


@pytest.fixture(scope="module")
def store() -> PointInTimeStore:
    return PointInTimeStore(generate_profile("small", 7).tables)


def _before_first_nav(store: PointInTimeStore) -> list[tuple[str, pd.Timestamp]]:
    """Funds and times after their first call but before their first NAV is known."""
    everything = store.as_known(ts("2200-01-01"))
    nav = everything.latest("fund_nav").groupby("fund_id")["known_at"].min()
    flows = everything.latest("fund_cashflows")
    calls = flows[flows["flow_type"] == "capital_call"].groupby("fund_id")["known_at"].min()
    out = []
    for fid in sorted(set(nav.index) & set(calls.index)):
        gap = nav[fid] - calls[fid]
        if gap > pd.Timedelta(days=30):
            out.append((str(fid), calls[fid] + gap / 2))
    return out


def test_a_fund_before_its_first_nav_is_valued_from_its_own_flows(
    store: PointInTimeStore,
) -> None:
    valued = 0
    for fid, at in _before_first_nav(store):
        snap = store.as_known(at)
        funds = snap.latest("funds").set_index("fund_id")
        assert snap.latest("fund_nav").query("fund_id == @fid").empty
        row = flow_peer_value(snap, fid, funds)
        if row is None:  # cohort too small on 30 funds; the caller uses `peer_value`
            continue
        valued += 1
        _check(snap, fid, funds, row)
    assert valued > 0


def _check(snap: Snapshot, fid: str, funds: pd.DataFrame, row: dict[str, float]) -> None:
    assert row["tier"] == 3.0
    assert 0.0 <= row["p10"] <= row[POINT] <= row["p90"]
    # Scaled to what the fund has called, not to its size: a fund a few months old has
    # called a small part of its commitments.
    flows = snap.latest("fund_cashflows").query("fund_id == @fid")
    called = flows.loc[flows["flow_type"] == "capital_call", "amount"].sum()
    assert row[POINT] < 3 * called
    assert np.isfinite(peer_value(snap, fid, funds)[POINT])


def test_a_fund_that_has_called_nothing_falls_back_to_its_cohort(
    store: PointInTimeStore,
) -> None:
    snap = store.as_known(ts("2015-06-30 21:00"))
    funds = snap.latest("funds").set_index("fund_id")
    flows = snap.latest("fund_cashflows")
    silent = sorted(set(funds.index) - set(flows["fund_id"]))
    assert silent, "Tier 3 funds report no flows"
    assert flow_peer_value(snap, silent[0], funds) is None


def test_a_cohort_value_does_not_jump_as_the_fund_ages(store: PointInTimeStore) -> None:
    """F-16: read on the clock, the nearest peer report switched as the
    fund's age passed a midpoint, so a Tier 3 value jumped 2.2% in a minute with nothing new
    known, at a time anyone could foresee. Across a fund's anniversary at its first-close
    time, with no new information in the minute, the value must not move."""
    everything = store.as_known(ts("2200-01-01"))
    funds = everything.latest("funds").set_index("fund_id")
    reporting = set(everything.latest("fund_nav")["fund_id"])
    silent = [f for f in funds.index if f not in reporting]
    assert silent, "the small profile has a Tier 3 fund"
    checked = 0
    for fid in silent:
        start = pd.Timestamp(funds.at[fid, "first_close"])
        for years in range(1, 12):
            t = start + pd.DateOffset(years=years)
            a, b = store.as_known(t), store.as_known(t + pd.Timedelta(minutes=1))
            if b.latest("fund_nav")["known_at"].max() > t:
                continue  # a NAV arrived in the minute: a move is allowed
            va = peer_value(a, fid, a.latest("funds").set_index("fund_id"))
            vb = peer_value(b, fid, b.latest("funds").set_index("fund_id"))
            if not np.isfinite(va[POINT]):
                continue
            checked += 1
            for k in ("p10", "p50", "p90"):
                assert vb[k] == pytest.approx(va[k], rel=1e-9), (fid, years, k)
    assert checked > 3
