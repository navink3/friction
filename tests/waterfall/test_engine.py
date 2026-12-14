"""The waterfall engine matches docs/worked-examples/waterfall.md."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pe_model.waterfall import (
    Deal,
    Ledger,
    State,
    Terms,
    deal_by_deal,
    deal_by_deal_net_value,
    gross_for_lp,
    split,
)

FULL = Terms(carry=0.2, hurdle=0.08)
APPROX = pytest.approx


def _one(amount: float, at: float, terms: Terms = FULL) -> tuple[float, float]:
    ledger = Ledger.empty(terms)
    ledger.contribute(0.0, 100.0)
    return ledger.distribute(at, amount)


# --------------------------------------------------------------------- whole fund


def test_w1_full_catch_up() -> None:
    assert _one(150.0, 2.0) == (APPROX(140.0), APPROX(10.0))


def test_w2_partial_catch_up_completes() -> None:
    assert _one(150.0, 2.0, Terms(0.2, 0.08, catch_up=0.8)) == (APPROX(140.0), APPROX(10.0))


def test_w3_partial_catch_up_incomplete() -> None:
    assert _one(120.0, 2.0, Terms(0.2, 0.08, catch_up=0.8)) == (APPROX(117.312), APPROX(2.688))


def test_w4_no_catch_up() -> None:
    assert _one(150.0, 2.0, Terms(0.2, 0.08, catch_up=0.0)) == (APPROX(143.328), APPROX(6.672))


def test_w5_simple_preferred_return() -> None:
    assert _one(150.0, 2.0, Terms(0.2, 0.08, compounding="simple")) == (APPROX(140.0), APPROX(10.0))


def test_w6_below_the_hurdle() -> None:
    assert _one(110.0, 2.0) == (APPROX(110.0), 0.0)


def test_w7_several_flows() -> None:
    ledger = Ledger.empty(FULL)
    ledger.contribute(0.0, 100.0)
    ledger.contribute(1.0, 50.0)
    assert ledger.distribute(2.0, 60.0) == (APPROX(60.0), 0.0)
    assert ledger.distribute(3.0, 200.0) == (APPROX(178.0), APPROX(22.0))
    assert ledger.gp_received == APPROX(0.2 * (260.0 - 150.0))


def test_w8_hypothetical_liquidation_and_vectorised_gross() -> None:
    ledger = Ledger.empty(FULL)
    ledger.contribute(0.0, 100.0)
    assert float(ledger.net_value(2.0, 150.0)) == APPROX(140.0)
    gross = np.array([100.0, 116.64, 120.0, 150.0, 300.0])
    net = ledger.net_value(2.0, gross)
    assert net.shape == gross.shape
    assert net[0] == APPROX(100.0) and net[1] == APPROX(116.64)
    assert net[-1] == APPROX(300.0 - 0.2 * 200.0)


def test_carry_is_not_a_flat_percentage_near_the_hurdle() -> None:
    """Net value is non-linear in gross value around the hurdle."""
    ledger = Ledger.empty(FULL)
    ledger.contribute(0.0, 100.0)
    gross = np.linspace(100, 160, 61)
    ratio = ledger.net_value(2.0, gross) / gross
    assert ratio.max() == APPROX(1.0)
    assert ratio.min() < 0.94
    assert len(np.unique(np.round(np.diff(ledger.net_value(2.0, gross)), 6))) >= 3


def test_carry_paid_alongside_lp_distributions_is_recovered() -> None:
    """Fund reports give only the LP side; the engine infers the manager's side."""
    ledger = Ledger.empty(FULL)
    ledger.contribute(0.0, 100.0)
    gp = ledger.record_lp_distribution(2.0, 140.0)
    assert gp == APPROX(10.0, abs=1e-6)
    assert ledger.lp_received == APPROX(140.0)


def test_terms_from_contract_report_every_default_used() -> None:
    row = {
        "carry_rate": 0.2,
        "hurdle_rate": None,
        "hurdle_compounding": "compound",
        "catch_up_share": float("nan"),
        "carry_type": "whole_fund",
    }
    defaults = {
        "carry": 0.2,
        "hurdle": 0.08,
        "compounding": "compound",
        "catch_up": 1.0,
        "carry_type": "whole_fund",
    }
    terms, imputed = Terms.from_contract(row, defaults)
    assert terms == Terms(0.2, 0.08)
    assert imputed == ["hurdle_rate", "catch_up_share"]


def test_invalid_terms_are_refused() -> None:
    with pytest.raises(ValueError):
        Terms(carry=0.2, catch_up=0.2)
    with pytest.raises(ValueError):
        Terms(carry=1.0)


# ------------------------------------------------------------------- deal by deal

AMERICAN = Terms(0.2, 0.08, carry_type="deal_by_deal", netting="none")
NETTED = Terms(0.2, 0.08, carry_type="deal_by_deal", netting="realised")


def _deals(a_proceeds: float) -> list[Deal]:
    return [Deal("A", 50.0, 0.0, 2.0, a_proceeds), Deal("B", 50.0, 0.0, 1.0, 0.0)]


def test_d1_per_deal_ignores_other_losses() -> None:
    assert deal_by_deal(_deals(120.0), AMERICAN)["A"] == (APPROX(106.0), APPROX(14.0))


def test_d2_realised_netting() -> None:
    assert deal_by_deal(_deals(120.0), NETTED)["A"] == (APPROX(116.64), APPROX(3.36))


def test_d3_a_loss_wipes_out_carry_only_with_netting() -> None:
    assert deal_by_deal(_deals(80.0), NETTED)["A"] == (APPROX(80.0), 0.0)
    assert deal_by_deal(_deals(80.0), AMERICAN)["A"] == (APPROX(74.0), APPROX(6.0))


def test_d4_per_deal_catch_up_incomplete() -> None:
    out = deal_by_deal([Deal("X", 100.0, 0.0, 2.0, 120.0)], AMERICAN)
    assert out["X"] == (APPROX(116.64), APPROX(3.36))


def test_deal_by_deal_liquidation_value() -> None:
    deals = [Deal("A", 50.0, 0.0), Deal("B", 50.0, 0.0, 1.0, 0.0)]
    netted = deal_by_deal_net_value(deals, {"A": 120.0}, 2.0, NETTED)
    per_deal = deal_by_deal_net_value(deals, {"A": 120.0}, 2.0, AMERICAN)
    assert float(netted) == APPROX(116.64)
    assert float(per_deal) == APPROX(106.0)


# ------------------------------------------------------------------ properties

amounts = st.floats(min_value=0.0, max_value=1e4, allow_nan=False)


@settings(max_examples=300, deadline=None)
@given(
    a=amounts,
    contributed=st.floats(1.0, 1e3),
    lp_received=st.floats(0.0, 2e3),
    hurdle_extra=st.floats(-500.0, 500.0),
    catch_up=st.sampled_from([0.0, 0.5, 0.8, 1.0]),
)
def test_split_properties(
    a: float, contributed: float, lp_received: float, hurdle_extra: float, catch_up: float
) -> None:
    terms = Terms(0.2, 0.08, catch_up=catch_up)
    profit_before = max(lp_received - contributed, 0.0)
    state = State(hurdle_extra, contributed, lp_received, 0.2 * profit_before * 0.5)
    lp, gp = split(a, state, terms)
    assert float(lp + gp) == APPROX(a)
    assert float(gp) >= -1e-9 and float(lp) >= -1e-9
    total_profit = lp_received + state.gp_received + a - contributed
    assert state.gp_received + float(gp) <= max(0.2 * total_profit, state.gp_received) + 1e-6
    if a <= max(hurdle_extra, contributed - lp_received, 0.0):
        assert float(gp) == 0.0


def test_capital_comes_back_before_any_carry_even_if_the_hurdle_reads_paid() -> None:
    """Found by the property test: a state claiming the hurdle is met while capital is
    still owed must not pay carry on capital."""
    state = State(hurdle_balance=0.0, contributed=1.0, lp_received=0.0, gp_received=0.0)
    lp, gp = split(1.0, state, FULL)
    assert (float(lp), float(gp)) == (1.0, 0.0)


@settings(max_examples=100, deadline=None)
@given(lp=st.floats(0.0, 500.0), catch_up=st.sampled_from([0.0, 0.8, 1.0]))
def test_gross_for_lp_inverts_split(lp: float, catch_up: float) -> None:
    terms = Terms(0.2, 0.08, catch_up=catch_up)
    state = State(116.64, 100.0, 0.0, 0.0)
    gross = gross_for_lp(lp, state, terms)
    assert float(split(gross, state, terms)[0]) == APPROX(lp, abs=1e-6)


def test_net_value_rises_with_gross_value() -> None:
    ledger = Ledger.empty(Terms(0.2, 0.08, catch_up=0.8))
    ledger.contribute(0.0, 100.0)
    net = ledger.net_value(3.0, np.linspace(0, 400, 801))
    assert np.all(np.diff(net) >= -1e-12)


def test_engine_agrees_with_the_generators_independent_waterfall() -> None:
    """Two separate implementations of whole-fund carry with a full catch-up must agree."""
    from pe_model.synth.waterfall import split_whole_fund

    rng = np.random.default_rng(0)
    for _ in range(500):
        contributed = rng.uniform(10, 1000)
        lp_received = rng.uniform(0, 2 * contributed)
        hb = contributed * rng.uniform(-1.0, 1.5)
        gp_received = rng.uniform(0, 0.2) * max(lp_received - contributed, 0.0)
        amount = rng.uniform(0, 2 * contributed)
        hb_consistent = max(hb, contributed - lp_received)
        state = State(hb_consistent, contributed, lp_received, gp_received)
        lp, gp = split(amount, state, FULL)
        lp2, gp2 = split_whole_fund(
            amount, hb_consistent, contributed, lp_received, gp_received, 0.2
        )
        assert float(lp) == APPROX(float(lp2), abs=1e-9)
        assert float(gp) == APPROX(float(gp2), abs=1e-9)
