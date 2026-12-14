"""The fund-level benchmark. Its target is the flow-adjusted return
between two known NAVs, it never looks ahead, and it is scored by the harness like B2."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

from pe_model.backtest.harness import nav_events, walk_forward
from pe_model.backtest.interface import POINT
from pe_model.evaluate import benchmark as BM
from pe_model.store import PointInTimeStore, assert_no_lookahead
from pe_model.synth.generate import generate_profile

AT = pd.Timestamp("2018-01-15", tz="UTC")


@pytest.fixture(scope="module")
def small() -> Any:
    return generate_profile("small", 7)


def test_moves_by_hand() -> None:
    s = pd.Series(
        [100.0, 110.0, 121.0],
        index=pd.to_datetime(["2020-01-01", "2020-04-01", "2020-07-01"], utc=True),
    )
    start = pd.Series(pd.to_datetime(["2020-01-15", "2019-06-01"], utc=True))
    end = pd.Series(pd.to_datetime(["2020-07-01", "2020-04-02"], utc=True))
    assert BM._at(s, end).tolist() == [121.0, 110.0]
    got = BM._move(s, start, end, "log")
    assert got[0] == pytest.approx(np.log(1.21))
    assert np.isnan(got[1])  # before the series starts
    assert BM._move(s, start, end, "diff")[0] == pytest.approx(21.0)


def test_the_target_is_the_flow_adjusted_return(small: Any) -> None:
    snap = PointInTimeStore(small.tables).as_known(AT)
    p = BM.training_pairs(snap)
    assert len(p) > 0
    max_days = int(BM._cfg()["max_gap_quarters"]) * BM.QUARTER_DAYS + 15
    assert ((p["end"] - p["start"]).dt.days <= max_days).all()
    assert (p["end"] <= AT).all()

    r = p.iloc[len(p) // 2]
    f = small.tables["fund_cashflows"]
    f = f[(f["fund_id"] == r["fund_id"]) & (f["known_at"] <= AT)]
    when = pd.to_datetime(f["as_of"], utc=True)
    f = f[(when > r["start"]) & (when <= r["end"])]
    calls = f.loc[f["flow_type"] == "capital_call", "amount"].sum()
    dists = f.loc[f["flow_type"] == "distribution", "amount"].sum()
    expected = np.log((r["nav_end"] - calls + dists) / r["nav"])
    assert r["y"] == pytest.approx(expected)


def test_a_pair_with_no_log_return_is_dropped_quietly(small: Any) -> None:
    """A young fund can call more between two NAVs than the later NAV is worth, so the
    flow-adjusted ratio is not positive and the pair has no log return. The pair is left
    out, and no log of it is taken on the way (F-30)."""
    late = pd.Timestamp("2024-12-31", tz="UTC")
    snap = PointInTimeStore(small.tables).as_known(late)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = BM.training_pairs(snap)
    assert np.isfinite(p["y"]).all()

    nav = snap.latest("fund_nav")
    nav = nav.assign(fund_id=nav["fund_id"].astype(str), as_of=_utc(nav["as_of"]))
    pairs = nav.merge(nav, on="fund_id", suffixes=("", "_end"))
    days = (pairs["as_of_end"] - pairs["as_of"]).dt.days
    max_days = int(BM._cfg()["max_gap_quarters"]) * BM.QUARTER_DAYS + 15
    candidates = int(((days > 0) & (days <= max_days)).sum())
    assert (nav["nav"] > 0).all()
    assert 0 < candidates - len(p) < 10  # the case is in the data, and it is rare


def _utc(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True)


def test_the_benchmark_never_looks_ahead(small: Any) -> None:
    funds = list(small.tables["funds"]["fund_id"])

    def run(snap: Any) -> pd.DataFrame:
        m = BM.FundLadder()
        m.fit(snap, None)
        return m.value(snap, funds)

    assert_no_lookahead(run, small.tables, [AT])


def test_the_rung_is_chosen_again_every_few_fits(
    small: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = {"n": 0}
    real = BM.climb

    def counting(*a: Any, **kw: Any) -> Any:
        calls["n"] += 1
        return real(*a, **kw)

    monkeypatch.setattr(BM, "climb", counting)
    snap = PointInTimeStore(small.tables).as_known(AT)
    m = BM.FundLadder()
    every = int(BM._cfg()["reselect_every_fits"])
    for _ in range(every + 1):
        m.fit(snap, None)
    assert calls["n"] == 2
    assert m.fits == every + 1


def test_too_few_pairs_values_nothing(small: Any) -> None:
    snap = PointInTimeStore(small.tables).as_known(pd.Timestamp("2005-06-01", tz="UTC"))
    m = BM.FundLadder()
    m.fit(snap, None)
    assert m.model is None
    funds = list(small.tables["funds"]["fund_id"])
    assert m.value(snap, funds)[POINT].isna().all()


@pytest.mark.slow
def test_the_benchmark_scores_through_the_harness(small: Any) -> None:
    store = PointInTimeStore(small.tables)
    ev = nav_events(store)
    when = pd.to_datetime(ev["as_of"], utc=True)
    ev = ev[when >= "2019-01-01"]  # segments are set over these events: tests drop out
    out = walk_forward(BM.FundLadder(), store, ev)
    assert (out["model"] == "fund_ladder").all()
    scored = out[out["segment"] != "embargo"]
    assert scored[POINT].notna().mean() > 0.8
    rel = scored[POINT] / scored["truth"] - 1
    assert rel.abs().median() < 0.5
