"""The data check passes clean synthetic data and flags each planted fault."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from friction.contract.tables import coerce
from friction.intake.checks import CheckResult, check_tables, render, required_series
from friction.synth.generate import generate_profile

NOW = pd.Timestamp("2026-12-02", tz="UTC")
Tables = dict[str, pd.DataFrame]

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def tables() -> Tables:
    return {k: coerce(k, v) for k, v in generate_profile("small", 7).tables.items()}


@pytest.fixture(scope="module")
def clean(tables: Tables) -> CheckResult:
    return check_tables(tables, NOW)


def test_clean_synthetic_data_has_no_errors(clean: CheckResult) -> None:
    assert not clean.errors, render(clean, "clean")
    assert {"no_reporting_lag", "short_history", "missing_series"}.isdisjoint(clean.codes())


def test_the_small_profile_shows_its_known_shortfalls(clean: CheckResult) -> None:
    """148 trades on 30 funds: every strategy is below the 50-trade cut-off (F-14)."""
    layer2 = [c for c in clean.cutoffs if c["component"].startswith("Layer 2 learned")]
    assert len(layer2) == 6 and not any(c["met"] for c in layer2)
    assert all("fallback" in c["if_not_met"] for c in layer2)


def _orphan(t: Tables) -> None:
    extra = t["fund_nav"].iloc[[0]].assign(fund_id="F9999")
    t["fund_nav"] = pd.concat([t["fund_nav"], extra], ignore_index=True)


def _no_lag(t: Tables) -> None:
    t["fund_nav"] = t["fund_nav"].assign(known_at=t["fund_nav"]["as_of"])


def _drop_series(iid: str) -> Callable[[Tables], None]:
    def f(t: Tables) -> None:
        t["market_series"] = t["market_series"][t["market_series"]["instrument_id"] != iid]

    return f


def _future(t: Tables) -> None:
    t["fund_nav"] = t["fund_nav"].copy()
    t["fund_nav"].loc[0, ["as_of", "known_at"]] = [NOW + pd.Timedelta(days=30)] * 2


def _negative(t: Tables) -> None:
    t["fund_nav"] = t["fund_nav"].copy()
    t["fund_nav"].loc[0, "nav"] = -1.0


def _short(t: Tables) -> None:
    cut = pd.Timestamp("2019-01-01", tz="UTC")
    t["fund_nav"] = t["fund_nav"][t["fund_nav"]["as_of"] >= cut]


def _drop_table(name: str) -> Callable[[Tables], None]:
    def f(t: Tables) -> None:
        del t[name]

    return f


def _other_currency(name: str) -> Callable[[Tables], None]:
    """One row labelled in a currency no synthetic fund, company or series is in."""

    def f(t: Tables) -> None:
        t[name] = t[name].copy()
        t[name].loc[t[name].index[0], "currency"] = "JPY"

    return f


def _percent_yields(t: Tables) -> None:
    """The 10-year yield delivered as 4.2 for 4.2%, still labelled a decimal."""
    ms = t["market_series"].copy()
    rows = (ms["instrument_id"] == "RATE-UST10Y") & (ms["field"] == "level")
    ms.loc[rows, "value"] = ms.loc[rows, "value"] * 100.0
    t["market_series"] = ms


def _spread_in_basis_points(t: Tables) -> None:
    """The label says basis points; the values were already converted."""
    ms = t["market_series"].copy()
    ms.loc[(ms["instrument_id"] == "SPRD-HY") & (ms["field"] == "level"), "unit"] = "bps"
    t["market_series"] = ms


@pytest.mark.parametrize(
    ("plant", "code", "level"),
    [
        (_orphan, "orphan_id", "error"),
        (_no_lag, "no_reporting_lag", "warning"),
        (_drop_series("IDX-VC"), "missing_series", "error"),
        (_drop_series("IDX-VC"), "no_strategy_index", "error"),
        (_drop_series("FX-EURUSD"), "missing_fx", "error"),
        (_future, "future_time", "error"),
        (_negative, "schema", "error"),
        (_short, "short_history", "error"),
        (_drop_table("fund_cashflows"), "missing_core_table", "error"),
        (_drop_table("stakes"), "no_stakes", "warning"),
        (_other_currency("fund_nav"), "currency_mismatch", "error"),
        (_other_currency("stake_accounts"), "currency_mismatch", "error"),
        (_other_currency("holdings"), "currency_mismatch", "error"),
        (_other_currency("company_financials"), "currency_mismatch", "error"),
        (_other_currency("listed_company_fundamentals"), "currency_mismatch", "error"),
        (_other_currency("listed_vehicle_navs"), "currency_mismatch", "error"),
        (_percent_yields, "rate_not_decimal", "error"),
        (_spread_in_basis_points, "rate_not_decimal", "error"),
    ],
)
def test_each_planted_fault_is_flagged(
    tables: Tables, plant: Callable[[Tables], None], code: str, level: str
) -> None:
    t = dict(tables)
    plant(t)
    r = check_tables(t, NOW)
    assert code in r.codes(level), render(r, code)


def test_a_currency_mismatch_names_the_table_and_counts_the_rows(tables: Tables) -> None:
    """F-32: no model reads these rows' own currency, so the audit must."""
    t = dict(tables)
    t["fund_cashflows"] = t["fund_cashflows"].copy()
    rows = t["fund_cashflows"].index[:3]
    t["fund_cashflows"].loc[rows, "currency"] = "JPY"
    found = [f for f in check_tables(t, NOW).findings if f.code == "currency_mismatch"]
    assert [(f.where, f.rows) for f in found] == [("fund_cashflows.currency", 3)]
    assert "JPY for" in found[0].message and "funds.currency" in found[0].message


def test_revenue_in_several_currencies_is_a_warning_and_one_currency_is_not(
    tables: Tables, clean: CheckResult
) -> None:
    """The multiples model's size input is not converted (F-32)."""
    assert "size_in_several_currencies" in clean.codes("warning")
    assert {"currency_mismatch", "rate_not_decimal"}.isdisjoint(clean.codes())
    t = dict(tables)
    for name in ("listed_company_fundamentals", "private_deals", "company_financials"):
        t[name] = t[name].assign(currency="USD")
    assert "size_in_several_currencies" not in check_tables(t, NOW).codes()


def test_the_report_names_every_section(clean: CheckResult) -> None:
    text = render(clean, "Data check")
    for heading in (
        "## Coverage",
        "## Tier each fund can reach",
        "## Public series",
        "## Frozen cut-offs against this data",
        "## Tables",
    ):
        assert heading in text


def test_required_series_cover_every_instrument_the_code_reads() -> None:
    """A series read anywhere in model code must be in the list the data check asks for."""
    src = Path(__file__).resolve().parents[2] / "src" / "friction"
    found = set()
    for path in src.rglob("*.py"):
        if "synth" in path.parts or "intake" in path.parts:
            continue
        found |= set(re.findall(r"\"((?:EQ|IDX|SPRD|RATE|VOL|FAC)-[A-Z0-9]+)\"", path.read_text()))
    listed = {
        s["instrument_id"]
        for s in required_series(
            ["buyout", "growth", "venture", "private_credit", "real_estate", "infrastructure"]
        )
    }
    assert found <= listed, sorted(found - listed)
