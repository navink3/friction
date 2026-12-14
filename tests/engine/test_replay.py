"""The engine emits valid records, takes the slow path only on private news, and
does not jump when it recomputes with no new information."""

from __future__ import annotations

import pandas as pd
import pytest

from pe_model.backtest import B2
from pe_model.contract.enums import Status
from pe_model.engine.replay import Engine
from pe_model.layer2.labels import trade_labels
from pe_model.store import PointInTimeStore
from pe_model.synth.generate import generate_profile

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def engine() -> Engine:
    d = generate_profile("small", 7)
    store = PointInTimeStore(d.tables)
    return Engine(store, trade_labels(store, B2()))


def test_records_are_valid_and_attribution_adds_up(engine: Engine) -> None:
    recs = engine.revalue(pd.Timestamp("2023-06-30 21:00", tz="UTC"))
    assert len(recs) > 10
    for r in recs:  # ValuationRecord validates itself; check the sum once more
        total = sum(r.attribution.components.values())
        assert total == pytest.approx(r.fv_point - r.attribution.fv_previous, rel=1e-6, abs=1e-6)
        assert r.status in set(Status)
        assert r.price_bid <= r.price_mid <= r.price_ask


def test_no_new_information_means_no_jump(engine: Engine) -> None:
    t = pd.Timestamp("2023-07-03 21:00", tz="UTC")
    a = {r.stake_id: r for r in engine.revalue(t)}
    b = {r.stake_id: r for r in engine.revalue(t + pd.Timedelta(minutes=1))}
    assert engine.path[-1][1] == "fast", "nothing private arrived, so no refit"
    # Value depends continuously on elapsed time (expected drift, the option-value horizon
    # of levered holdings, variance since the last mark), so it may creep, but by far less
    # than anyone could trade on: under one basis point a minute.
    for sid, r in a.items():
        assert b[sid].fv_point == pytest.approx(r.fv_point, rel=1e-4)
        assert b[sid].price_mid == pytest.approx(r.price_mid, rel=1e-4)
    same = {r.stake_id: r for r in engine.revalue(t + pd.Timedelta(minutes=1))}
    for sid, r in b.items():
        assert same[sid].fv_point == r.fv_point, "same moment, same answer"


def test_tier3_stakes_are_never_tradeable(engine: Engine) -> None:
    recs = engine.revalue(pd.Timestamp("2023-09-29 21:00", tz="UTC"))
    for r in recs:
        if int(r.data_tier) == 3:
            assert r.status != Status.TRADEABLE
            assert r.nav_reported is None


def test_wound_up_funds_are_listed_not_quoted(engine: Engine) -> None:
    """A fund past its term and extensions with no NAV for over the staleness halt is not
    quoted (assumption A-13); on the small profile F0003 last reported in 2017."""
    recs = engine.revalue(pd.Timestamp("2025-01-03 21:00", tz="UTC"))
    assert "F0003" in engine.wound_up
    assert not any(r.fund_id in engine.wound_up for r in recs)
    assert len(recs) > 0
