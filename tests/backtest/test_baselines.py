"""Baselines reproduce hand-computed values and never look ahead."""

from __future__ import annotations

import pandas as pd
import pytest

from friction.backtest import B0, B1, B2, POINT
from friction.contract import coerce
from friction.store import PointInTimeStore, assert_no_lookahead
from friction.synth.generate import generate_profile

CLOSE = "T21:00:00+00:00"


def _fixture() -> PointInTimeStore:
    """F1: NAV 100 at 31 Mar 2026 (received 20 May); +10 call, -20 distribution since;
    a fee call (passed to the manager, not NAV) and a call noticed but not yet paid.
    F2: pays fees from fund assets (no fee flows), so B1 accrues them from its terms.
    The market index rises 10% from 31 Mar to 24 Jun."""
    funds = coerce(
        "funds",
        pd.DataFrame(
            [
                {
                    "fund_id": f,
                    "strategy": "buyout",
                    "vintage_year": 2024,
                    "currency": "USD",
                    "first_close": "2024-01-01T00:00:00+00:00",
                    "investment_period_years": 5.0,
                    "as_of": "2024-01-01T00:00:00+00:00",
                    "known_at": "2024-01-01T00:00:00+00:00",
                }
                for f in ("F1", "F2")
            ]
        ),
    )
    nav = coerce(
        "fund_nav",
        pd.DataFrame(
            [
                {
                    "fund_id": "F1",
                    "nav": 90.0,
                    "currency": "USD",
                    "as_of": "2025-12-31" + CLOSE,
                    "known_at": "2026-02-15T14:00:00+00:00",
                },
                {
                    "fund_id": "F1",
                    "nav": 100.0,
                    "currency": "USD",
                    "as_of": "2026-03-31" + CLOSE,
                    "known_at": "2026-05-20T14:00:00+00:00",
                },
                {
                    "fund_id": "F2",
                    "nav": 100.0,
                    "currency": "USD",
                    "total_commitments": 500.0,
                    "paid_in_total": 300.0,
                    "distributed_total": 50.0,
                    "as_of": "2026-03-31" + CLOSE,
                    "known_at": "2026-05-20T14:00:00+00:00",
                },
            ]
        ),
    )
    flows = coerce(
        "fund_cashflows",
        pd.DataFrame(
            [
                {
                    "flow_id": "a",
                    "fund_id": "F1",
                    "flow_type": "capital_call",
                    "amount": 10.0,
                    "currency": "USD",
                    "as_of": "2026-04-15" + CLOSE,
                    "known_at": "2026-04-05" + CLOSE,
                },
                {
                    "flow_id": "b",
                    "fund_id": "F1",
                    "flow_type": "distribution",
                    "amount": 20.0,
                    "currency": "USD",
                    "as_of": "2026-05-01" + CLOSE,
                    "known_at": "2026-04-29" + CLOSE,
                },
                {
                    "flow_id": "c",
                    "fund_id": "F1",
                    "flow_type": "management_fee",
                    "amount": 2.0,
                    "currency": "USD",
                    "as_of": "2026-04-01" + CLOSE,
                    "known_at": "2026-03-22" + CLOSE,
                },
                {
                    "flow_id": "d",
                    "fund_id": "F1",
                    "flow_type": "capital_call",
                    "amount": 5.0,
                    "currency": "USD",
                    "as_of": "2026-07-01" + CLOSE,
                    "known_at": "2026-06-21" + CLOSE,
                },
                {
                    "flow_id": "e",
                    "fund_id": "F1",
                    "flow_type": "distribution",
                    "amount": 7.0,
                    "currency": "USD",
                    "as_of": "2026-03-15" + CLOSE,
                    "known_at": "2026-03-13" + CLOSE,
                },
            ]
        ),
    )
    terms = coerce(
        "fund_terms",
        pd.DataFrame(
            [
                {
                    "fund_id": "F2",
                    "mgmt_fee_rate_ip": 0.02,
                    "mgmt_fee_rate_post": 0.015,
                    "as_of": "2024-01-01T00:00:00+00:00",
                    "known_at": "2024-01-01T00:00:00+00:00",
                },
            ]
        ),
    )
    series = coerce(
        "market_series",
        pd.DataFrame(
            [
                {
                    "instrument_id": "EQ-MKT",
                    "field": "total_return_index",
                    "value": v,
                    "as_of": d + CLOSE,
                    "known_at": d + CLOSE,
                }
                for d, v in (("2026-03-31", 100.0), ("2026-04-30", 95.0), ("2026-06-24", 110.0))
            ]
        ),
    )
    return PointInTimeStore(
        {
            "funds": funds,
            "fund_nav": nav,
            "fund_cashflows": flows,
            "fund_terms": terms,
            "market_series": series,
        }
    )


AT = "2026-06-25 12:00+00:00"


def test_hand_computed_values() -> None:
    snap = _fixture().as_known(AT)
    assert B0().value(snap, ["F1"]).at["F1", POINT] == pytest.approx(100.0)
    assert B1().value(snap, ["F1"]).at["F1", POINT] == pytest.approx(100.0 + 10 - 20)
    assert B2().value(snap, ["F1"]).at["F1", POINT] == pytest.approx(100.0 * 1.1 + 10 - 20)


def test_fees_are_accrued_only_for_funds_without_fee_flows() -> None:
    snap = _fixture().as_known("2026-06-30 21:00+00:00")
    years = (
        pd.Timestamp("2026-06-30 21:00", tz="UTC") - pd.Timestamp("2026-03-31 21:00", tz="UTC")
    ) / pd.Timedelta(days=365.25)
    expected = 100.0 - 0.02 * 500.0 * years
    assert B1().value(snap, ["F2"]).at["F2", POINT] == pytest.approx(expected)
    # F1 has a reported fee flow, so nothing is accrued for it.
    assert B1().value(snap, ["F1"]).at["F1", POINT] == pytest.approx(90.0)


def test_before_the_march_nav_arrives_the_december_nav_rolls_forward() -> None:
    """At 19 May the 31 Mar NAV is still unknown: 90 (Dec) - 7 + 10 - 20 = 73."""
    snap = _fixture().as_known("2026-05-19 12:00+00:00")
    assert B0().value(snap, ["F1"]).at["F1", POINT] == pytest.approx(90.0)
    assert B1().value(snap, ["F1"]).at["F1", POINT] == pytest.approx(90.0 - 7 + 10 - 20)


def test_a_fund_with_no_nav_known_gets_no_estimate() -> None:
    snap = _fixture().as_known("2026-01-01 00:00+00:00")
    assert pd.isna(B2().value(snap, ["F1"]).at["F1", POINT])


def test_baselines_pass_the_no_lookahead_test() -> None:
    tables = generate_profile("small", 7).tables
    funds = list(tables["funds"]["fund_id"])
    times = ["2009-01-15 12:00+00:00", "2016-08-01 09:00+00:00", "2022-07-15 21:00+00:00"]
    for model in (B0(), B1(), B2()):
        assert_no_lookahead(lambda s, m=model: m.value(s, funds), tables, times)


def test_dated_flows_add_up_to_the_rollforward() -> None:
    import numpy as np

    from friction.backtest.baselines import dated_flows, rollforward
    from friction.store import PointInTimeStore
    from friction.synth.generate import generate_profile

    store = PointInTimeStore(generate_profile("small", 7).tables)
    snap = store.as_known(pd.Timestamp("2021-08-15 12:00", tz="UTC"))
    rf = rollforward(snap, list(snap.latest("funds")["fund_id"]))
    total = dated_flows(snap, rf).groupby("fund_id")["signed"].sum()
    expected = rf["calls"] - rf["distributions"]
    np.testing.assert_allclose(total.reindex(rf.index, fill_value=0.0), expected)
