"""An output record without attribution, tier or status cannot be built."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from pe_model.contract import ValuationRecord
from pe_model.contract.enums import AttributionComponent as A

NAV_DATE = datetime(2026, 3, 31, tzinfo=UTC)
RECEIVED = datetime(2026, 5, 20, 9, 30, tzinfo=UTC)
NOW = datetime(2026, 6, 15, 14, 0, tzinfo=UTC)


def _record(**overrides: Any) -> dict[str, Any]:
    """A worked example: $80m NAV, 85%, +$6m calls, -$10m distributions.

    Closing payment = 0.85 x 80 + 6 - 10 = 64. Fair value is set at 74: the NAV of 80
    rolled forward for the flows (80 + 6 - 10 = 76), less 2 of market moves since.
    """
    fv = 74.0
    mid = 64.0
    rec: dict[str, Any] = {
        "stake_id": "S1",
        "fund_id": "F1",
        "valued_at": NOW,
        "currency": "USD",
        "model_version": "test",
        "spec_hash": "0" * 12,
        "nav_reported": {"amount": 80.0, "as_of": NAV_DATE, "known_at": RECEIVED},
        "nav_rollforward": 76.0,
        "fv_point": fv,
        "fv_p10": 68.0,
        "fv_p90": 80.0,
        "required_return": 0.16,
        "price_bid": 61.0,
        "price_mid": mid,
        "price_ask": 67.0,
        "price_bid_pct_fv": 100 * 61 / fv,
        "price_mid_pct_fv": 100 * mid / fv,
        "price_ask_pct_fv": 100 * 67 / fv,
        "discount_fv": 100 * (1 - mid / fv),
        "reference_nav_date": NAV_DATE,
        "calls_since_reference": 6.0,
        "distributions_since_reference": 10.0,
        "discount_reported": 15.0,
        "discount_split": {
            "asset_value_change": 15.0 - 100 * (fv - mid) / 80,
            "liquidity": 100 * (fv - mid) / 80,
        },
        "unfunded": 14.0,
        "attribution": {
            "since": NAV_DATE,
            "fv_previous": 80.0,
            "components": {
                A.CASH_FLOWS: -4.0,
                A.PUBLIC_MARKETS: -1.5,
                A.HOLDINGS_NEWS: 0.0,
                A.FX: -0.2,
                A.FEES_CARRY: -0.3,
                A.RESIDUAL: 0.0,
            },
        },
        "data_tier": 2,
        "staleness_days": 76.0,
        "status": "tradeable",
    }
    rec.update(overrides)
    return rec


def test_worked_example_builds() -> None:
    r = ValuationRecord(**_record())
    assert r.discount_reported == pytest.approx(15.0)
    assert r.discount_split is not None
    assert r.discount_split.liquidity == pytest.approx(12.5)


@pytest.mark.parametrize("field", ["attribution", "data_tier", "status"])
def test_attribution_tier_and_status_are_required(field: str) -> None:
    rec = _record()
    del rec[field]
    with pytest.raises(ValidationError):
        ValuationRecord(**rec)


def test_attribution_must_have_every_component_and_sum_to_the_change() -> None:
    rec = _record()
    del rec["attribution"]["components"][A.FX]
    with pytest.raises(ValidationError, match="lacks components"):
        ValuationRecord(**rec)
    rec = _record()
    rec["attribution"]["components"][A.RESIDUAL] = 1.0
    with pytest.raises(ValidationError, match="attribution sums to"):
        ValuationRecord(**rec)


def test_band_ordering() -> None:
    with pytest.raises(ValidationError, match="bid <= mid <= ask"):
        ValuationRecord(**_record(price_bid=65.0, price_bid_pct_fv=100 * 65 / 74))
    with pytest.raises(ValidationError, match="fv_p10"):
        ValuationRecord(**_record(fv_p10=75.0))


def test_reported_discount_follows_the_closing_adjustment() -> None:
    with pytest.raises(ValidationError, match="closing adjustment"):
        ValuationRecord(**_record(discount_reported=20.0))


def test_no_reported_discount_without_a_reported_nav() -> None:
    with pytest.raises(ValidationError, match="needs a reported NAV"):
        ValuationRecord(**_record(nav_reported=None))
    ValuationRecord(
        **_record(
            nav_reported=None,
            reference_nav_date=None,
            discount_reported=None,
            discount_split=None,
            data_tier=3,
            status="wide_band",
        )
    )


def test_unknown_fields_and_naive_times_rejected() -> None:
    with pytest.raises(ValidationError):
        ValuationRecord(**_record(extra_field=1))
    with pytest.raises(ValidationError):
        ValuationRecord(**_record(valued_at=datetime(2026, 6, 15)))
