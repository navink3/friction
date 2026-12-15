"""The full feature lists. Each feature matches a hand-computed
value, a missing input stays missing and is filled inside the model from training rows
only, and nothing is read from after the valuation time."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from friction.evaluate import features as F
from friction.layer1.multiples import training_table
from friction.store import PointInTimeStore, assert_no_lookahead
from friction.synth.generate import generate_profile

AT = pd.Timestamp("2018-01-15", tz="UTC")


@pytest.fixture(scope="module")
def small() -> Any:
    return generate_profile("small", 7)


def _company(**columns: list[float]) -> pd.DataFrame:
    n = len(next(iter(columns.values())))
    base = {
        "revenue": [100.0] * n,
        "ebitda": [20.0] * n,
        "ebit": [15.0] * n,
        "net_debt": [40.0] * n,
        "cash": [10.0] * n,
        "interest_expense": [4.0] * n,
        "operating_cash_flow": [14.0] * n,
        "recurring_revenue_share": [0.6] * n,
    }
    base.update(columns)
    return pd.DataFrame(base)


def _features(g: pd.DataFrame) -> pd.DataFrame:
    flat = np.full(len(g), 100.0)
    return F._one_company(g, flat, flat, np.full(len(g), 0.04))


def test_company_features_by_hand() -> None:
    # Nine periods: revenue 100 -> 110 -> 132 over two steps of four periods.
    revenue = [100.0, 100, 100, 100, 110, 110, 110, 110, 132]
    ebitda = [20.0, 20, 20, 20, 33, 33, 33, 33, 33]
    ebit = [10.0, 10, 10, 10, 12, 12, 12, 12, 18]
    f = _features(_company(revenue=revenue, ebitda=ebitda, ebit=ebit)).iloc[-1]
    assert f["growth_accel"] == pytest.approx(0.20 - 0.10)
    assert f["margin_trend"] == pytest.approx(33 / 132 - 33 / 110)
    assert f["operating_leverage"] == pytest.approx((18 / 12 - 1) / 0.20)
    assert f["leverage"] == pytest.approx(40 / 33)
    assert f["interest_cover"] == pytest.approx(33 / 4)
    assert f["cash_conversion"] == pytest.approx(14 / 33)
    assert f["recurring_share"] == pytest.approx(0.6)
    assert f["ebit_margin"] == pytest.approx(18 / 132)
    assert f["burn_rate"] == 0.0
    assert f["runway_months"] == 120.0  # burns no cash
    assert f["burn_multiple"] == 0.0


def test_a_company_burning_cash() -> None:
    revenue = [50.0, 50, 50, 50, 70]
    g = _company(
        revenue=revenue,
        ebitda=[-10.0] * 5,
        ebit=[-12.0] * 5,
        operating_cash_flow=[-24.0] * 5,
        cash=[30.0] * 5,
    )
    f = _features(g).iloc[-1]
    assert f["burn_rate"] == pytest.approx(24 / 70)
    assert f["runway_months"] == pytest.approx(30 / (24 / 12))
    assert f["burn_multiple"] == pytest.approx(24 / 20)
    # Ratios to a loss are undefined, not negative numbers that look like low leverage.
    assert np.isnan(f["leverage"]) and np.isnan(f["cash_conversion"])
    assert np.isnan(f["operating_leverage"])
    assert f["interest_cover"] == pytest.approx(-10 / 4)  # a loss cannot cover interest
    # Burning with no new revenue is the worst case, not a missing one.
    flat = _features(g.assign(revenue=50.0)).iloc[-1]
    assert flat["burn_multiple"] == F._cfg()["burn_multiple_cap"]


def test_a_missing_input_stays_missing() -> None:
    g = _company(revenue=[100.0] * 5)
    g["operating_cash_flow"] = np.nan
    g["interest_expense"] = 0.0
    f = _features(g).iloc[-1]
    for c in ("cash_conversion", "burn_rate", "runway_months", "burn_multiple", "interest_cover"):
        assert np.isnan(f[c]), c


def test_beta_is_recovered_and_uses_only_earlier_quarters() -> None:
    rng = np.random.default_rng(0)
    r_m = rng.normal(0.02, 0.08, 40)
    market = 100 * np.exp(np.cumsum(r_m))
    ev = 50 * np.exp(np.cumsum(1.5 * r_m + rng.normal(0, 0.005, 40)))
    beta = F._lagged_beta(ev, market, F._cfg())
    assert beta.iloc[-1] == pytest.approx(1.5, abs=0.1)
    assert beta.iloc[:8].isna().all()  # too few quarters
    shocked = ev.copy()
    shocked[-1] *= 3.0  # the row's own enterprise value is its target
    assert F._lagged_beta(shocked, market, F._cfg()).iloc[-1] == beta.iloc[-1]


def test_rate_sensitivity_and_cyclicality_are_recovered() -> None:
    rng = np.random.default_rng(1)
    n = 40
    r_m = rng.normal(0.02, 0.08, n)
    d_y = rng.normal(0.0, 0.004, n)
    market = 100 * np.exp(np.cumsum(r_m))
    rates = 0.04 + np.cumsum(d_y)
    # value falls 8% for each point the yield rises; revenue moves 0.5 for 1 with the market
    ev = 50 * np.exp(np.cumsum(1.2 * r_m - 8.0 * d_y + rng.normal(0, 0.002, n)))
    revenue = 100 * np.exp(np.cumsum(0.5 * r_m + rng.normal(0, 0.002, n)))
    g = _company(revenue=list(revenue))
    f = F._one_company(g, ev, market, rates).iloc[-1]
    assert f["revenue_cyclicality"] == pytest.approx(0.5, abs=0.05)
    # least squares on the twelve quarters before the row's own, by hand
    window = slice(-13, -1)
    design = np.column_stack([np.ones(12), np.diff(np.log(market))[window], np.diff(rates)[window]])
    by_hand = np.linalg.lstsq(design, np.diff(np.log(ev))[window], rcond=None)[0]
    assert f["rate_beta"] == pytest.approx(by_hand[2])
    assert f["rate_beta"] == pytest.approx(-8.0, abs=1.5)


def test_regions_are_one_hot_only_when_asked() -> None:
    t = pd.DataFrame(
        {
            **{c: [0.1, 0.2, 0.3] for c in (*F.BASE_FEATURES, *F.COMPANY_EXTRA)},
            "sector": ["a", "b", "a"],
            "region": ["Europe", None, "North America"],
            "period": [2019, 2019, 2020],
        }
    )
    _, plain, _ = F.company_design(t, ["a", "b"])
    assert not [c for c in plain if c.startswith("geo_")]
    x, numeric, monotone = F.company_design(t, ["a", "b"], ["Europe", "North America"])
    assert x["geo_Europe"].tolist() == [1.0, 0.0, 0.0]
    assert x["geo_North America"].tolist() == [0.0, 0.0, 1.0]
    assert len(numeric) == len(monotone) == len(plain) + 2


def test_missing_inputs_are_filled_with_training_medians_only() -> None:
    x = np.array([[1.0, np.nan, np.nan], [3.0, 10.0, np.nan], [5.0, 30.0, np.nan]])
    y = np.array([1.0, 2.0, 3.0])
    m = F.Imputed(LinearRegression).fit(x, y)
    assert m.medians.tolist() == [3.0, 20.0, 0.0]  # a column never seen is filled with 0
    later = np.array([[np.nan, np.nan, np.nan], [100.0, 100.0, 100.0]])
    filled = m._fill(later)
    assert filled[0].tolist() == [3.0, 20.0, 0.0]  # not the later rows' own medians
    assert filled[1].tolist() == [100.0, 100.0, 100.0]
    assert np.isfinite(m.predict(later)).all()


def test_the_full_table_keeps_the_frozen_rows(small: Any) -> None:
    snap = PointInTimeStore(small.tables).as_known(AT)
    base = training_table(snap)
    t = F.company_table(snap, base)
    assert len(t) == len(base)
    assert (t["target"].to_numpy() == base["target"].to_numpy()).all()
    private = t["private"] == 1.0
    assert private.any() and (~private).any()
    extra = [c for c in F.COMPANY_EXTRA if c not in F.COMPANY_NEVER_MISSING]
    assert t.loc[private, extra].isna().all().all()  # a deal reports none of these
    assert t.loc[~private, "leverage"].notna().mean() > 0.5
    assert np.allclose(t["rule_of_40"], t["growth"] + t["margin"])
    assert t.loc[private, "region"].notna().all()
    x, numeric, monotone = F.company_design(t, sorted(t["sector"].dropna().unique()))
    assert len(numeric) == len(monotone) == len(set(numeric))
    assert {"leverage", "leverage_missing", "rule_of_40"} <= set(numeric)
    assert "rule_of_40_missing" not in numeric
    signs = dict(zip(numeric, monotone, strict=True))
    assert signs["growth"] == 1 and signs["y10"] == -1 and signs["leverage"] == 0
    assert x.loc[private.to_numpy(), "leverage_missing"].eq(1.0).all()


def test_company_features_never_look_ahead(small: Any) -> None:
    def run(snap: Any) -> pd.DataFrame:
        t = F.company_table(snap, training_table(snap))
        return t[["group", "as_of", "region", *F.COMPANY_EXTRA]]

    assert_no_lookahead(run, small.tables, [AT])


def _labels(small: Any, at: pd.Timestamp, n: int = 12) -> pd.DataFrame:
    t = small.tables["secondary_trades"]
    t = t[(t["known_at"] <= at) & (t["as_of"] <= at)].sort_values("as_of").tail(n)
    return t[["trade_id", "fund_id", "as_of"]].reset_index(drop=True)


def test_stake_features_by_hand(small: Any) -> None:
    at = pd.Timestamp("2021-01-15", tz="UTC")
    snap = PointInTimeStore(small.tables).as_known(at)
    labels = _labels(small, at)
    x = F.stake_extras(snap, labels)
    assert list(x.columns) == F.STAKE_EXTRA and len(x) == len(labels)
    trades = small.tables["secondary_trades"].set_index("trade_id")
    assert np.allclose(
        x["log_stake_nav"], np.log(trades.loc[labels["trade_id"], "reference_nav"].to_numpy())
    )
    assert x["financial_conditions"].isna().all()  # the synthetic world has no such index
    assert (x["log_secondary_volume"] >= 0).all()

    with_holdings = x["concentration"].notna()
    assert with_holdings.any()
    i = int(np.flatnonzero(with_holdings.to_numpy())[0])
    fund, when = labels.loc[i, "fund_id"], pd.Timestamp(labels.loc[i, "as_of"])
    h = small.tables["holdings"]
    h = h[(h["fund_id"] == fund) & (h["known_at"] <= when) & (h["as_of"] <= when)]
    h = h[h["as_of"] == h["as_of"].max()]
    h = h[h["status"].isna() | (h["status"] == "active")]
    marks = h.loc[h["mark"] > 0, "mark"].to_numpy(dtype=float)
    assert x.loc[i, "concentration"] == pytest.approx(((marks / marks.sum()) ** 2).sum())
    assert 0 < x.loc[i, "concentration"] <= 1


def test_stake_features_never_look_ahead(small: Any) -> None:
    at = pd.Timestamp("2021-01-15", tz="UTC")
    labels = _labels(small, at)

    def run(snap: Any) -> pd.DataFrame:
        return F.stake_extras(snap, labels)

    assert_no_lookahead(run, small.tables, [at])


def test_a_trade_sees_only_what_was_known_on_its_date(small: Any) -> None:
    """The snapshot is the lock; each trade's features must still be those of its own
    date, so an earlier snapshot taken on that date gives the same row."""
    late = pd.Timestamp("2021-01-15", tz="UTC")
    labels = _labels(small, pd.Timestamp("2019-01-15", tz="UTC"), n=6)
    store = PointInTimeStore(small.tables)
    from_lock = F.stake_extras(store.as_known(late), labels)
    for i, lab in labels.iterrows():
        then = store.as_known(pd.Timestamp(lab["as_of"]))
        own = F.stake_extras(then, labels.loc[[i]])
        for c in ("concentration", "manager_tvpi", "marking_gap"):
            a, b = from_lock.loc[i, c], own.loc[i, c]
            assert (np.isnan(a) and np.isnan(b)) or a == pytest.approx(b), c
