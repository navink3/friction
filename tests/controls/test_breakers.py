"""Circuit breakers trip at their thresholds; the flow flag fires."""

from __future__ import annotations

from pe_model.contract.enums import Status
from pe_model.controls.breakers import one_way_flow, status

CALM = dict(
    staleness_days=100,
    proxy_move=0.01,
    proxy_quarterly_vol=0.08,
    band_width=0.2,
    median_band_width=0.2,
    tier=1,
    fallback_price=False,
)


def test_calm_record_is_tradeable() -> None:
    assert status(**CALM).status == Status.TRADEABLE


def test_each_trigger_at_its_threshold() -> None:
    assert status(**{**CALM, "staleness_days": 200}).status == Status.TRADEABLE
    assert status(**{**CALM, "staleness_days": 201}).status == Status.WIDE_BAND
    assert status(**{**CALM, "staleness_days": 366}).status == Status.HALT
    assert status(**{**CALM, "proxy_move": -0.21}).status == Status.WIDE_BAND  # 2.6 vols
    assert status(**{**CALM, "proxy_move": -0.33}).status == Status.HALT  # 4.1 vols
    assert status(**{**CALM, "band_width": 0.31}).status == Status.WIDE_BAND  # 1.55x
    assert status(**{**CALM, "band_width": 0.61}).status == Status.HALT  # 3.05x


def test_tier3_and_fallback_are_never_tradeable() -> None:
    assert status(**{**CALM, "tier": 3}).status == Status.WIDE_BAND
    assert status(**{**CALM, "fallback_price": True}).status == Status.WIDE_BAND
    c = status(**{**CALM, "tier": 3, "staleness_days": 400})
    assert c.status == Status.HALT and len(c.reasons) >= 2


def test_flow_flag() -> None:
    assert not one_way_flow(4.0, 100.0)
    assert one_way_flow(-6.0, 100.0)
    assert not one_way_flow(10.0, 0.0)
