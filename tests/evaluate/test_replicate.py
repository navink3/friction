"""The replicating portfolio of listed cash-flow strips. Exposures are
recovered when planted, a fund's strips are priced by hand, nothing looks ahead, and it is
scored by the harness like any other model."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from pe_model.backtest.harness import nav_events, walk_forward
from pe_model.backtest.interface import POINT
from pe_model.evaluate import replicate as R
from pe_model.store import PointInTimeStore, assert_no_lookahead
from pe_model.synth.generate import generate_profile

AT = pd.Timestamp("2021-01-15", tz="UTC")


@pytest.fixture(scope="module")
def small() -> Any:
    return generate_profile("small", 7)


def _flat(rate: float) -> Any:
    return lambda years: (1.0 + rate) ** -np.maximum(np.asarray(years, dtype=float), 0.0)


def _exposures(rows: list[tuple[int, float, float, float]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["age_year", "bond", "gain", "calls"]).set_index("age_year")
    return df.assign(funds=10, source="strategy")


def test_planted_exposures_are_recovered() -> None:
    rng = np.random.default_rng(0)
    gain = rng.uniform(0.8, 2.5, 200)
    h = pd.DataFrame(
        {
            "gain": gain,
            "distributions": 0.05 + 0.10 * gain + rng.normal(0, 0.002, 200),
            "calls": rng.uniform(0.0, 0.2, 200),
        }
    )
    bond, g, calls, n = R._estimate(h)
    assert bond == pytest.approx(0.05, abs=0.003) and g == pytest.approx(0.10, abs=0.003)
    assert calls == pytest.approx(h["calls"].mean()) and n == 200


def test_an_exposure_is_never_negative() -> None:
    gain = np.linspace(0.8, 2.5, 50)
    falling = pd.DataFrame({"gain": gain, "distributions": 0.3 - 0.1 * gain, "calls": 0.0})
    bond, g, _, _ = R._estimate(falling)
    assert bond > 0 and g == 0.0  # a short position in the index is not allowed


def test_strips_are_priced_by_hand() -> None:
    e = _exposures([(1, 0.0, 0.0, 0.5), (2, 0.10, 0.20, 0.25), (3, 0.30, 0.40, 0.0)])
    # Age 1.5: half of year 2 is left (paid in 0.25 years), all of year 3 (in 1.0 year).
    z2, z3 = 1.04**-0.25, 1.04**-1.0
    distributions = 100 * (0.5 * (0.10 * z2 + 0.20 * 1.5) + (0.30 * z3 + 0.40 * 1.5))
    calls = 100 * 0.5 * 0.25 * z2  # the pattern's own calls: unfunded unknown
    got = R.strip_value(e, 1.5, 1.5, 100.0, float("nan"), _flat(0.04))
    assert got == pytest.approx(distributions - calls)
    # A known unfunded commitment replaces the pattern's total, keeping its timing.
    scaled = R.strip_value(e, 1.5, 1.5, 100.0, 20.0, _flat(0.04))
    assert scaled == pytest.approx(distributions - 20.0 * z2)
    assert R.strip_value(e, 1.5, 1.5, 100.0, 0.0, _flat(0.04)) == pytest.approx(distributions)


def test_value_moves_with_rates_and_the_index() -> None:
    e = _exposures([(1, 0.1, 0.1, 0.0), (2, 0.2, 0.2, 0.0), (3, 0.3, 0.3, 0.0)])
    base = R.strip_value(e, 0.0, 1.0, 100.0, 0.0, _flat(0.04))
    assert R.strip_value(e, 0.0, 1.0, 100.0, 0.0, _flat(0.08)) < base  # bond strips fall
    assert R.strip_value(e, 0.0, 1.3, 100.0, 0.0, _flat(0.04)) > base  # gain strips rise
    up = R.strip_value(e, 0.0, 1.3, 100.0, 0.0, _flat(0.04)) - base
    assert up == pytest.approx(100 * 0.6 * 0.3)  # gain strips are not discounted
    # A pattern with no calls left assumes none, whatever the fund reports as unfunded.
    assert R.strip_value(e, 0.0, 1.0, 100.0, 1e9, _flat(0.04)) == base
    calling = _exposures([(1, 0.1, 0.1, 0.5), (2, 0.2, 0.2, 0.0)])
    assert R.strip_value(calling, 0.0, 1.0, 100.0, 1e9, _flat(0.04)) == 0.0  # floored at zero


def test_a_fund_past_the_horizon_is_not_valued() -> None:
    e = _exposures([(1, 0.1, 0.1, 0.0), (2, 0.2, 0.2, 0.0)])
    assert np.isnan(R.strip_value(e, 2.0, 1.0, 100.0, 0.0, _flat(0.04)))
    assert np.isfinite(R.strip_value(e, 1.99, 1.0, 100.0, 0.0, _flat(0.04)))


class _Curve:
    """A snapshot holding only two government yields."""

    at = AT

    def latest(self, name: str) -> pd.DataFrame:
        assert name == "instruments"
        return pd.DataFrame({"instrument_id": ["R2", "R10"], "tenor_years": [2.0, 10.0]})

    def series(self, iid: str, field: str) -> pd.Series:
        return pd.Series({"R2": [0.01, 0.02], "R10": [0.03, 0.04]}.get(iid, []), dtype=float)


def test_the_curve_is_interpolated_by_tenor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(R, "_cfg", lambda: {"curve": ["R10", "R2", "R-absent"]})
    factor = R.discount(_Curve())  # type: ignore[arg-type]
    got = factor(np.array([0.0, 1.0, 2.0, 6.0, 10.0, 30.0]))
    yields = [0.02, 0.02, 0.02, 0.03, 0.04, 0.04]  # the latest values; flat beyond the ends
    want = [(1 + y) ** -t for y, t in zip(yields, [0, 1, 2, 6, 10, 30], strict=True)]
    assert got == pytest.approx(want)
    monkeypatch.setattr(R, "_cfg", lambda: {"curve": ["R-absent"]})
    with pytest.raises(ValueError, match="no government yield"):
        R.discount(_Curve())  # type: ignore[arg-type]


def test_fund_years_by_hand(small: Any) -> None:
    snap = PointInTimeStore(small.tables).as_known(AT)
    fy = R.fund_years(snap)
    assert len(fy) and (fy["age_year"] >= 1).all()
    assert fy["age_year"].max() <= R._cfg()["max_age_years"]
    start = R.inception(snap)
    funds = small.tables["funds"].set_index("fund_id")
    r = fy[(fy["age_year"] == 4) & (fy["distributions"] > 0)].iloc[0]
    t0 = start[r["fund_id"]]
    assert t0 + 4 * R.YEAR <= AT  # only completed age-years
    f = small.tables["fund_cashflows"]
    f = f[(f["fund_id"] == r["fund_id"]) & (f["known_at"] <= AT) & (f["as_of"] <= AT)]
    when = pd.to_datetime(f["as_of"], utc=True)
    in_year = (when > t0 + 3 * R.YEAR) & (when <= t0 + 4 * R.YEAR)
    size = float(funds.at[r["fund_id"], "fund_size"])
    paid = f.loc[in_year & (f["flow_type"] == "distribution"), "amount"].sum()
    called = f.loc[in_year & (f["flow_type"] == "capital_call"), "amount"].sum()
    assert r["distributions"] == pytest.approx(paid / size)
    assert r["calls"] == pytest.approx(called / size)


def test_a_thin_strategy_takes_the_pooled_pattern(small: Any) -> None:
    snap = PointInTimeStore(small.tables).as_known(pd.Timestamp("2023-04-01", tz="UTC"))
    e = R.fit_exposures(snap)
    assert e, "no strategy reached the minimum horizon"
    least = int(R._cfg()["min_funds"])
    for table in e.values():
        years = table.index.to_list()
        assert years == list(range(1, len(years) + 1))  # ends at the first gap
        assert len(years) >= int(R._cfg()["min_horizon_years"])
        assert (table["funds"] >= least).all()
        assert (table[["bond", "gain", "calls"]] >= 0).all().all()
    assert (e["buyout"]["source"] == "strategy").any()  # the largest strategy has its own
    assert (e["venture"]["source"] == "pooled").all()  # one venture fund: all borrowed


def test_the_replication_never_looks_ahead(small: Any) -> None:
    funds = list(small.tables["funds"]["fund_id"])

    def run(snap: Any) -> pd.DataFrame:
        m = R.Replication()
        m.fit(snap, None)
        return m.value(snap, funds)

    assert_no_lookahead(run, small.tables, [AT])


def test_it_reads_no_reported_nav_or_mark(small: Any) -> None:
    """Independence: doubling every reported NAV and mark changes nothing."""
    tables = dict(small.tables)
    tables["fund_nav"] = tables["fund_nav"].assign(nav=tables["fund_nav"]["nav"] * 2.0)
    tables["holdings"] = tables["holdings"].assign(mark=tables["holdings"]["mark"] * 2.0)
    funds = list(small.tables["funds"]["fund_id"])

    def run(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
        snap = PointInTimeStore(t, validate_tables=False).as_known(AT)
        m = R.Replication()
        m.fit(snap, None)
        return m.value(snap, funds)

    a, b = run(small.tables), run(tables)
    assert a[POINT].notna().any()
    pd.testing.assert_frame_equal(a, b)


def test_too_little_history_values_nothing(small: Any) -> None:
    snap = PointInTimeStore(small.tables).as_known(pd.Timestamp("2009-06-01", tz="UTC"))
    m = R.Replication()
    m.fit(snap, None)
    assert m.exposures == {}
    funds = list(small.tables["funds"]["fund_id"])
    assert m.value(snap, funds)[POINT].isna().all()


@pytest.mark.slow
def test_the_replication_scores_through_the_harness(small: Any) -> None:
    store = PointInTimeStore(small.tables)
    ev = nav_events(store)
    ev = ev[pd.to_datetime(ev["as_of"], utc=True) >= "2019-01-01"]
    out = walk_forward(R.Replication(), store, ev)
    assert (out["model"] == "replication").all()
    scored = out[out["segment"] != "embargo"]
    valued = scored[scored[POINT].notna()]
    assert len(valued) > 0.3 * len(scored)  # funds past the horizon are not valued
    assert (valued[POINT] >= 0).all()
