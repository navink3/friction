"""Holdings sub-models recover planted values better than stale marks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pe_model.layer1.holdings.bottom_up import BottomUp, _Tables
from pe_model.layer1.holdings.common import merton_equity, survival_probability
from pe_model.layer1.holdings.mark_forward import floating_price
from pe_model.store import PointInTimeStore, assert_no_lookahead
from pe_model.synth.generate import SynthData, generate_profile


@pytest.fixture(scope="module")
def data() -> SynthData:
    return generate_profile("small", 7)


def test_merton_equity_is_never_zero_while_recovery_is_possible() -> None:
    """Levered equity behaves like an option."""
    assert merton_equity(100.0, 0.0, 0.3) == 100.0
    healthy = merton_equity(100.0, 40.0, 0.3, horizon=0.25)
    assert healthy == pytest.approx(60.0, rel=0.01)
    underwater = merton_equity(90.0, 100.0, 0.3, horizon=1.0)
    assert 0.0 < underwater < 15.0
    assert survival_probability(200.0, 100.0, 0.2) > survival_probability(110.0, 100.0, 0.2)


def test_leverage_magnifies_equity_moves() -> None:
    """A 10% fall in EV is roughly a 20% fall in equity at 50% leverage."""
    before = merton_equity(100.0, 50.0, 0.05, horizon=0.01)
    after = merton_equity(90.0, 50.0, 0.05, horizon=0.01)
    assert after / before - 1 == pytest.approx(-0.20, abs=0.005)


def test_floating_loan_prices_at_par_when_spreads_do_not_move() -> None:
    assert floating_price(0.03, 0.05, 0.05, 4.0) == pytest.approx(1.0, abs=1e-12)
    assert floating_price(0.03, 0.05, 0.07, 4.0) < 1.0 < floating_price(0.03, 0.05, 0.03, 4.0)


def _holding_errors(data: SynthData, bu: BottomUp) -> pd.DataFrame:
    store = PointInTimeStore(data.tables)
    hq = data.truth["holding_quarterly"]
    funds = data.truth["funds"].set_index("fund_id")
    tier1 = funds[funds.tier == 1].index
    rows = []
    for date in pd.date_range("2010-03-31", "2022-12-31", freq="2QE"):
        snap = store.as_known(pd.Timestamp(date.date(), tz="UTC") + pd.Timedelta(hours=21))
        t = _Tables(snap)
        for fid in tier1:
            marks = t.holdings[(t.holdings.fund_id == fid) & t.holdings.mark.notna()]
            if marks.empty:
                continue
            last = marks[marks.as_of == marks.as_of.max()].set_index("company_id")["mark"]
            hvs, look = bu.holdings(snap, fid, t)
            for h in hvs:
                tr = hq[(hq.fund_id == fid) & (hq.company_id == h.company_id) & (hq.date <= date)]
                if tr.empty or (date - tr.iloc[-1].date).days > 7:
                    continue
                true = tr.iloc[-1].value_fund_ccy
                if true <= 0 or h.company_id not in last:
                    continue
                rows.append(
                    {
                        "strategy": funds.at[fid, "strategy"],
                        "look": bool(look.get(h.company_id)),
                        "err_model": h.value / true - 1,
                        "err_stale": last[h.company_id] / true - 1,
                    }
                )
    return pd.DataFrame(rows)


def test_mark_forward_beats_the_stale_mark_where_markets_matter(data: SynthData) -> None:
    errs = _holding_errors(data, BottomUp(learn_effects=False))
    errs = errs[errs.look]
    med = errs.groupby("strategy")[["err_model", "err_stale"]].agg(lambda x: x.abs().median())
    for strategy in ("buyout", "growth", "private_credit", "real_estate"):
        assert med.at[strategy, "err_model"] < med.at[strategy, "err_stale"], strategy


def test_learned_venture_haircut_removes_most_of_the_headline_overstatement(
    data: SynthData,
) -> None:
    store = PointInTimeStore(data.tables)
    bu = BottomUp()
    bu.fit(store.as_known("2018-12-31 21:00+00:00"), None)
    assert 0.5 < bu.venture_haircut < 0.9
    errs = _holding_errors(data, bu)
    venture = errs[(errs.strategy == "venture") & errs.look]
    plain = _holding_errors(data, BottomUp(learn_effects=False))
    plain_v = plain[(plain.strategy == "venture") & plain.look]
    assert abs(venture.err_model.median()) < abs(plain_v.err_model.median())


def test_bottom_up_passes_the_no_lookahead_test(data: SynthData) -> None:
    funds = list(data.truth["funds"].query("tier == 1").fund_id)

    def run(snap):  # type: ignore[no-untyped-def]
        bu = BottomUp()
        bu.fit(snap, None)
        return bu.value(snap, funds)

    assert_no_lookahead(run, data.tables, ["2016-06-30 21:00+00:00"])


def test_bottom_up_net_value_tracks_the_true_lp_value(data: SynthData) -> None:
    """Fund level: bottom-up net value is closer to the planted LP value than stale NAV."""
    store = PointInTimeStore(data.tables)
    q = data.truth["fund_quarterly"]
    funds = data.truth["funds"].set_index("fund_id")
    tier1 = list(funds[funds.tier == 1].index)
    bu = BottomUp(learn_effects=False)
    errs, stale = [], []
    for date in pd.date_range("2011-03-31", "2022-12-31", freq="4QE"):
        at = pd.Timestamp(date.date(), tz="UTC") + pd.Timedelta(hours=21)
        snap = store.as_known(at)
        est = bu.value(snap, tier1)
        nav = snap.latest("fund_nav").sort_values("as_of").groupby("fund_id").tail(1)
        nav = nav.set_index("fund_id")["nav"]
        truth = q[q.as_of.dt.normalize() == at.normalize()].set_index("fund_id")["true_lp_net"]
        for fid in tier1:
            if (
                fid in truth.index
                and truth[fid] > 0
                and np.isfinite(est.at[fid, "point"])
                and fid in nav.index
            ):
                errs.append(abs(est.at[fid, "point"] / truth[fid] - 1))
                stale.append(abs(nav[fid] / truth[fid] - 1))
    assert len(errs) > 30
    assert np.median(errs) < np.median(stale)
