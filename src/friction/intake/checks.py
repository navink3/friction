"""`friction check-data`: the automated part of the data audit.

Run on a dataset folder before any fit. It reports, without fitting anything:

1. tables present, and the four the model cannot run without;
2. schema errors against the contract;
3. identifiers that point at nothing;
4. rows whose `currency` is not the one the models take their table to be in, and yields
   or spreads that are not decimals;
5. timestamp problems, above all knowledge dates that look like they were never recorded;
6. coverage: history length, funds by strategy, reporting lags;
7. the tier each fund can reach;
8. the public series each strategy needs, and whether they cover the funds' history;
9. every frozen cut-off against the data, and what the model will do where data falls short.

Errors stop `fit`. Warnings are for the data audit's reader.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from pandera.errors import SchemaErrors

from friction import config
from friction.contract.tables import TABLES, validate
from friction.intake.dataset import read_tables

CORE = ["funds", "fund_nav", "fund_cashflows", "market_series"]
OWNERS = {
    "manager_id": "managers",
    "fund_id": "funds",
    "stake_id": "stakes",
    "company_id": "companies",
    "instrument_id": "instruments",
}
# Series read in code rather than through configuration (file: what for).
CODE_SERIES = [
    ("EQ-MKT", "total_return_index", "layer2/features.py: drawdown; leakage test"),
    ("RATE-UST10Y", "level", "layer2/features.py: government yield"),
    ("SPRD-HY", "level", "layer2/features.py: high-yield spread"),
    ("VOL-VIX", "level", "layer2/features.py: volatility"),
    ("RATE-REAL10Y", "level", "layer1/holdings/independent.py: cap rates, infrastructure"),
]
FX_PATTERN = "FX-{ccy}USD"
# The currency each table's money is taken to be in (F-32). The models read `currency`
# from `funds`, `stakes` and `companies` only: a row of these tables in another currency
# would be valued as if it were in this one.
FUND_MONEY = (
    "stakes",
    "fund_nav",
    "fund_cashflows",
    "stake_accounts",
    "holdings",
    "realisations",
    "secondary_trades",
)
COMPANY_MONEY = (
    "company_financials",
    "venture_rounds",
    "credit_positions",
    "infra_cashflows",
    "real_estate_assets",
)
# Money in these tables is divided by one of the instrument's own series.
LISTED_MONEY = {"listed_company_fundamentals": "enterprise_value", "listed_vehicle_navs": "price"}
# Revenue in these tables is the multiples model's size input, taken at face value.
SIZE_TABLES = ("listed_company_fundamentals", "private_deals", "company_financials")
# Yields and spreads are read as decimals, whatever the row's `unit` says (F-32).
RATE_PREFIXES = ("RATE-", "SPRD-")
RATE_MAX_DECIMAL = 1.0  # a typical yield or spread above 100% is a percentage, not a decimal
CASHFLOW_NOTICE_DAYS = 30  # D-15: calls are noticed about 10 days ahead


@dataclass
class Finding:
    code: str
    level: str  # error | warning | info
    where: str
    message: str
    rows: int | None = None


@dataclass
class CheckResult:
    findings: list[Finding] = field(default_factory=list)
    tables: dict[str, dict[str, Any]] = field(default_factory=dict)
    coverage: dict[str, Any] = field(default_factory=dict)
    tiers: list[dict[str, Any]] = field(default_factory=list)
    series: list[dict[str, Any]] = field(default_factory=list)
    cutoffs: list[dict[str, Any]] = field(default_factory=list)

    def add(self, code: str, level: str, where: str, message: str, rows: int | None = None) -> None:
        self.findings.append(Finding(code, level, where, message, rows))

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.level == "error"]

    def codes(self, level: str | None = None) -> set[str]:
        return {f.code for f in self.findings if level is None or f.level == level}

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["n_errors"] = len(self.errors)
        return out


# ---------------------------------------------------------------- required public series


def required_series(strategies: list[str]) -> list[dict[str, Any]]:
    """Every public series the frozen models read, for the strategies present."""
    l1 = config.load("layer1")
    need: dict[tuple[str, str], set[str]] = {}

    def add(iid: str, fld: str, why: str) -> None:
        need.setdefault((iid, fld), set()).add(why)

    for s in strategies:
        for factor in l1["strategy_factors"].get(s, {}):
            spec = l1["factors"][factor]
            add(spec["instrument_id"], spec["field"], f"factor model ({s})")
        idx = config.load("baselines")["strategy_index"].get(s)
        if idx:
            add(idx["instrument_id"], idx["field"], f"strategy index ({s}): B2, leakage test")
    for name, spec in config.load("backtest")["leakage_features"].items():
        if "instrument_id" in spec:
            add(spec["instrument_id"], spec["field"], f"leakage test ({name})")
    for iid, fld, why in CODE_SERIES:
        add(iid, fld, why)
    return [
        {"instrument_id": i, "field": f, "used_for": "; ".join(sorted(w))}
        for (i, f), w in sorted(need.items())
    ]


def _currencies(tables: dict[str, pd.DataFrame]) -> set[str]:
    found: set[str] = set()
    for name, df in tables.items():
        if name == "market_series":
            continue
        for c in TABLES[name].columns:
            if c.kind == "currency" and c.name in df.columns:
                found |= {str(v) for v in df[c.name].dropna().unique()}
    return found


# ---------------------------------------------------------------- the checks


def _schema(tables: dict[str, pd.DataFrame], r: CheckResult) -> bool:
    ok = True
    for name, df in tables.items():
        try:
            validate(name, df)
        except SchemaErrors as exc:
            ok = False
            cases = exc.failure_cases
            for (column, check), g in cases.groupby(["column", "check"], dropna=False):
                sample = ", ".join(map(str, g["failure_case"].head(3)))
                r.add("schema", "error", name, f"`{column}` fails {check}: {sample}", len(g))
        except Exception as exc:  # a column of the wrong type can break a check itself
            ok = False
            r.add("schema", "error", name, f"cannot be validated: {exc}")
    return ok


def _identifiers(tables: dict[str, pd.DataFrame], r: CheckResult) -> None:
    for col, owner in OWNERS.items():
        if owner not in tables:
            continue
        known = set(tables[owner][col].dropna().astype(str))
        for name, df in tables.items():
            if name == owner or col not in df.columns:
                continue
            values = df[col].dropna().astype(str)
            orphans = sorted(set(values) - known)
            if orphans:
                n = int(values.isin(orphans).sum())
                r.add(
                    "orphan_id",
                    "error",
                    f"{name}.{col}",
                    f"{len(orphans)} ids not in `{owner}`: {', '.join(orphans[:5])}",
                    n,
                )


def _reference_currency(df: pd.DataFrame, key: str) -> pd.Series:
    """The latest `currency` recorded for each id of a reference table."""
    df = df.sort_values("known_at") if "known_at" in df.columns else df
    return df.drop_duplicates(key, keep="last").set_index(key)["currency"]


def _money(tables: dict[str, pd.DataFrame], r: CheckResult) -> None:
    """Each row's `currency` against the currency the models take its table to be in."""
    empty = pd.Series(dtype=object)
    fund = _reference_currency(tables["funds"], "fund_id") if "funds" in tables else empty
    company = (
        _reference_currency(tables["companies"], "company_id") if "companies" in tables else empty
    )
    stake_fund = (
        tables["stakes"].drop_duplicates("stake_id", keep="last").set_index("stake_id")["fund_id"]
        if "stakes" in tables
        else empty
    )
    ms = tables.get("market_series")
    series = (
        ms.dropna(subset=["currency"])
        .drop_duplicates(["instrument_id", "field"], keep="last")
        .set_index(["instrument_id", "field"])["currency"]
        if ms is not None
        else empty
    )

    def compare(name: str, expected: pd.Series, whose: str, read_from: str) -> None:
        got = tables[name]["currency"]
        want = pd.Series(expected.to_numpy(), index=got.index)
        wrong = got.notna() & want.notna() & (got.astype(str) != want.astype(str))
        if wrong.any():
            pairs = sorted({f"{g} for {w}" for g, w in zip(got[wrong], want[wrong], strict=True)})
            r.add(
                "currency_mismatch",
                "error",
                f"{name}.currency",
                f"rows not in {whose} currency ({', '.join(pairs[:5])}). The models take this"
                f" table's money to be in {whose} currency (`{read_from}`) and do not read the"
                " row's own, so these rows would be valued as if they were in it. Convert the"
                " amounts, or correct the label",
                int(wrong.sum()),
            )

    for name in FUND_MONEY:
        if name not in tables:
            continue
        df = tables[name]
        ids = df["fund_id"] if "fund_id" in df.columns else df["stake_id"].map(stake_fund)
        compare(name, ids.map(fund), "the fund's", "funds.currency")
    for name in COMPANY_MONEY:
        if name in tables:
            expected = tables[name]["company_id"].map(company)
            compare(name, expected, "the company's", "companies.currency")
    for name, fld in LISTED_MONEY.items():
        if name in tables and len(series):
            keys = pd.MultiIndex.from_arrays(
                [tables[name]["instrument_id"], [fld] * len(tables[name])]
            )
            expected = pd.Series(series.reindex(keys).to_numpy(), index=tables[name].index)
            compare(name, expected, f"its `{fld}` series'", "market_series.currency")
    sized = {n: set(tables[n]["currency"].dropna().astype(str)) for n in SIZE_TABLES if n in tables}
    seen = sorted(set().union(*sized.values())) if sized else []
    if len(seen) > 1:
        r.add(
            "size_in_several_currencies",
            "warning",
            ", ".join(sized),
            f"revenue is in {len(seen)} currencies ({', '.join(seen)}). The multiples model"
            " takes the size of revenue as an input and does not convert it, so companies"
            " are compared at face value across currencies: harmless between currencies of"
            " similar value, misleading otherwise (F-32)",
        )


def _rate_units(tables: dict[str, pd.DataFrame], r: CheckResult) -> None:
    """Yield and spread levels against the decimal scale the models read them on."""
    ms = tables.get("market_series")
    if ms is None:
        return
    rates = ms["instrument_id"].astype(str).str.startswith(RATE_PREFIXES)
    for iid, g in ms[rates & (ms["field"] == "level")].groupby("instrument_id"):
        units = sorted(set(g["unit"].dropna().astype(str)) - {"decimal"})
        median = float(g["value"].abs().median())
        if units or median > RATE_MAX_DECIMAL:
            said = f"`unit` is {', '.join(units)}" if units else f"the median level is {median:.2f}"
            r.add(
                "rate_not_decimal",
                "error",
                f"market_series: {iid}",
                f"{said}. The models read yields and spreads as decimals (0.04 = 4%) and do"
                " not read `unit`. List the value under `percent` in the mapping file, or"
                " correct the label",
                len(g),
            )


def _timestamps(tables: dict[str, pd.DataFrame], r: CheckResult, now: pd.Timestamp) -> None:
    for name, df in tables.items():
        for c in ("as_of", "known_at"):
            if c in df.columns and len(df):
                future = int((pd.to_datetime(df[c], utc=True) > now).sum())
                if future:
                    r.add(
                        "future_time", "error", f"{name}.{c}", f"after now ({now:%Y-%m-%d})", future
                    )
    nav = tables.get("fund_nav")
    if nav is not None and len(nav):
        lag = (nav["known_at"] - nav["as_of"]).dt.total_seconds() / 86400
        same = int((lag < 1).sum())
        if same:
            r.add(
                "no_reporting_lag",
                "warning",
                "fund_nav",
                "NAVs known within a day of the date they describe; real NAVs arrive 45 to 90"
                " days late. If the source did not record when each NAV arrived, the backtest"
                " will overstate accuracy",
                same,
            )
        late = int((lag > 365).sum())
        if late:
            r.add("very_late_nav", "warning", "fund_nav", "NAVs known over a year late", late)
    flows = tables.get("fund_cashflows")
    if flows is not None and len(flows):
        early = (flows["as_of"] - flows["known_at"]).dt.days > CASHFLOW_NOTICE_DAYS
        if int(early.sum()):
            r.add(
                "flow_known_early",
                "warning",
                "fund_cashflows",
                f"flows known more than {CASHFLOW_NOTICE_DAYS} days before their value date",
                int(early.sum()),
            )


def _quarters(nav: pd.DataFrame) -> pd.PeriodIndex:
    return pd.PeriodIndex(pd.DatetimeIndex(nav["as_of"]).tz_convert(None), freq="Q")


def _coverage(tables: dict[str, pd.DataFrame], r: CheckResult) -> None:
    for name, df in tables.items():
        info: dict[str, Any] = {"rows": len(df)}
        if len(df) and "as_of" in df.columns:
            info["as_of"] = [str(df["as_of"].min().date()), str(df["as_of"].max().date())]
        r.tables[name] = info
    funds, nav = tables.get("funds"), tables.get("fund_nav")
    if funds is None or nav is None:
        return
    navs_per_fund = nav.groupby("fund_id").size()
    lag_days = (nav["known_at"] - nav["as_of"]).dt.total_seconds() / 86400
    q = _quarters(nav) if len(nav) else pd.PeriodIndex([], freq="Q")
    r.coverage = {
        "funds": len(funds),
        "funds_by_strategy": funds["strategy"].value_counts().sort_index().to_dict(),
        "funds_with_nav": int(navs_per_fund.size),
        "navs_per_fund": {
            "median": float(navs_per_fund.median()) if len(navs_per_fund) else 0.0,
            "min": int(navs_per_fund.min()) if len(navs_per_fund) else 0,
            "max": int(navs_per_fund.max()) if len(navs_per_fund) else 0,
        },
        "nav_quarters": int(q.nunique()),
        "nav_span": [str(q.min()), str(q.max())] if len(q) else [],
        "median_reporting_lag_days": float(lag_days.median()) if len(lag_days) else None,
    }


def _series(tables: dict[str, pd.DataFrame], r: CheckResult) -> dict[str, bool]:
    """Coverage of each required series; returns, per strategy, whether its index exists."""
    funds = tables.get("funds")
    strategies = sorted(funds["strategy"].dropna().unique()) if funds is not None else []
    ms = tables.get("market_series", pd.DataFrame(columns=["instrument_id", "field", "as_of"]))
    nav = tables.get("fund_nav")
    first_nav = nav["as_of"].min() if nav is not None and len(nav) else None
    last_nav = nav["as_of"].max() if nav is not None and len(nav) else None
    needed = required_series(strategies)
    for ccy in sorted(_currencies(tables) - {"USD"}):
        needed.append(
            {
                "instrument_id": FX_PATTERN.format(ccy=ccy),
                "field": "fx_rate",
                "used_for": f"currency conversion ({ccy})",
            }
        )
    groups = {k: g["as_of"] for k, g in ms.groupby(["instrument_id", "field"])} if len(ms) else {}
    late: list[str] = []
    early: list[str] = []
    for row in needed:
        s = groups.get((row["instrument_id"], row["field"]))
        row["present"] = s is not None
        if s is None:
            fx = row["field"] == "fx_rate"
            r.add(
                "missing_fx" if fx else "missing_series",
                "error",
                f"{row['instrument_id']} {row['field']}",
                f"not in market_series; needed for {row['used_for']}",
            )
        else:
            row["first"], row["last"], row["observations"] = (
                str(s.min().date()),
                str(s.max().date()),
                len(s),
            )
            name = f"{row['instrument_id']} ({s.min():%Y-%m-%d} to {s.max():%Y-%m-%d})"
            if first_nav is not None and s.min() > first_nav - pd.DateOffset(years=1):
                late.append(name)
            if last_nav is not None and s.max() < last_nav:
                early.append(name)
        r.series.append(row)
    if late:
        r.add(
            "series_starts_late",
            "warning",
            "market_series",
            f"start less than a year before the first NAV ({first_nav:%Y-%m-%d}), so lagged"
            f" factors are missing for the earliest quarters: {', '.join(late)}",
            len(late),
        )
    if early:
        r.add(
            "series_ends_early",
            "warning",
            "market_series",
            f"end before the last NAV ({last_nav:%Y-%m-%d}): {', '.join(early)}",
            len(early),
        )
    index = config.load("baselines")["strategy_index"]
    return {
        s: (index[s]["instrument_id"], index[s]["field"]) in groups if s in index else False
        for s in strategies
    }


def _tiers(tables: dict[str, pd.DataFrame], r: CheckResult, has_index: dict[str, bool]) -> None:
    funds = tables.get("funds")
    if funds is None:
        return
    nav = tables.get("fund_nav", pd.DataFrame(columns=["fund_id"]))
    holdings = tables.get("holdings", pd.DataFrame(columns=["fund_id"]))
    with_nav, with_holdings = set(nav["fund_id"]), set(holdings["fund_id"])
    for s, g in funds.groupby("strategy"):
        ids = set(g["fund_id"])
        tier2 = len((ids & with_nav) - with_holdings)
        tier1 = len(ids & with_nav & with_holdings)
        r.tiers.append(
            {
                "strategy": str(s),
                "funds": len(ids),
                "tier3_only": len(ids - with_nav),
                "tier2": tier2,
                "tier1_possible": tier1,
            }
        )
        if (tier2 or tier1) and not has_index.get(str(s), False):
            r.add(
                "no_strategy_index",
                "error",
                str(s),
                "funds report NAVs but the strategy's public index is missing, so none can"
                " run above Tier 3",
                tier2 + tier1,
            )


def _eligible_trades(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Trades Layer 2 can label (layer2/labels.py: reference NAV, not a portfolio deal, and
    a NAV known for the fund by the trade, D-23)."""
    trades = tables.get("secondary_trades")
    nav = tables.get("fund_nav")
    funds = tables.get("funds")
    if trades is None or nav is None or funds is None or trades.empty:
        return pd.DataFrame(columns=["strategy"])
    t = trades[trades["reference_nav"].notna() & (trades["deal_type"] != "portfolio")]
    first = nav.groupby("fund_id")["known_at"].min()
    t = t[t["as_of"] >= t["fund_id"].map(first)]
    return t.assign(strategy=t["fund_id"].map(funds.set_index("fund_id")["strategy"]))


def _cutoffs(tables: dict[str, pd.DataFrame], r: CheckResult, store_ok: bool) -> None:
    cut = config.load("cutoffs")
    sel, rep = cut["model_selection"], cut["reporting"]
    l1 = config.load("layer1")
    splits = config.load("backtest")["splits"]
    funds = tables.get("funds", pd.DataFrame(columns=["fund_id", "strategy"]))
    nav = tables.get("fund_nav", pd.DataFrame(columns=["fund_id", "as_of"]))
    exits = tables.get("realisations", pd.DataFrame(columns=["fund_id"]))
    strategy = funds.set_index("fund_id")["strategy"] if len(funds) else pd.Series(dtype=object)

    def row(component: str, rule: str, have: Any, need: Any, ok: bool, short: str) -> None:
        r.cutoffs.append(
            {
                "component": component,
                "rule": rule,
                "available": have,
                "needed": need,
                "met": bool(ok),
                "if_not_met": "" if ok else short,
            }
        )

    quarters = int(_quarters(nav).nunique()) if len(nav) else 0
    held = splits["test_quarters"] + splits["validation_quarters"] + 2 * splits["embargo_quarters"]
    need_q = held + l1["factor_model"]["min_obs_per_fund"]
    row(
        "Splits (test 2 years, validation 2 years, embargoes)",
        "quarters of NAV history",
        quarters,
        need_q,
        quarters >= need_q,
        "too little history to train before the held-out windows",
    )
    if quarters < need_q:
        r.add(
            "short_history",
            "error",
            "fund_nav",
            f"{quarters} quarters of NAV history; the held-out test and validation windows take"
            f" {held}, leaving fewer than the {l1['factor_model']['min_obs_per_fund']} quarters"
            " a fund needs to be fitted on",
        )
    returns = nav.groupby(nav["fund_id"].map(strategy)).size() - funds.groupby("strategy").size()
    for s in sorted(funds["strategy"].dropna().unique()) if len(funds) else []:
        n = int(max(returns.get(s, 0), 0))
        m = l1["unsmoothing"]["min_obs_per_strategy"]
        row(
            f"Unsmoothing ({s})",
            "reported quarterly returns",
            n,
            m,
            n >= m,
            "uses the smoothing model pooled over all strategies",
        )
    per_fund = nav.groupby("fund_id").size()
    m = l1["factor_model"]["min_obs_per_fund"]
    own = int((per_fund >= m).sum())
    row(
        "Factor model, per-fund betas",
        f"funds with ≥ {m} NAVs",
        own,
        "any",
        own > 0,
        "every fund takes its strategy's pooled betas",
    )
    m_ex = l1["holdings"]["marking"]["min_exits_per_strategy"]
    by_s = exits.groupby(exits["fund_id"].map(strategy)).size() if len(exits) else pd.Series()
    for s in sorted(funds["strategy"].dropna().unique()) if len(funds) else []:
        n = int(by_s.get(s, 0))
        row(
            f"Manager marking effects ({s})",
            "realised exits",
            n,
            m_ex,
            n >= m_ex,
            "no manager effect; marks taken at face value",
        )
    if store_ok:
        from friction.layer1.holdings.independent import re_training_table
        from friction.layer1.multiples import training_table
        from friction.store import PointInTimeStore

        snap = PointInTimeStore(tables, validate_tables=False).as_known(
            pd.Timestamp("2200-01-01", tz="UTC")
        )
        min_rows = l1["independent"]["min_rows"]
        n = len(training_table(snap))
        row(
            "Multiples ladder (independent revaluation)",
            "listed and private company-periods",
            n,
            min_rows,
            n >= min_rows,
            "no independent check on manager marks",
        )
        net = sel["multiples_network_min_company_periods"]
        row(
            "Multiples ladder, network rung",
            "company-periods",
            n,
            net,
            n >= net,
            "the ladder stops at gradient boosting",
        )
        n = len(re_training_table(snap))
        row(
            "Cap-rate ladder (real estate)",
            "property observations",
            n,
            min_rows,
            n >= min_rows,
            "no independent check on property appraisals",
        )
    n_nav, n_exits = len(nav), len(exits)
    row(
        "Layer 1 correction network",
        "NAVs (upper bound on truth events) and exits",
        f"{n_nav} NAVs, {n_exits} exits",
        f"{sel['layer1_correction_min_truth_events']} and {sel['layer1_correction_min_exits']}",
        n_nav >= sel["layer1_correction_min_truth_events"]
        and n_exits >= sel["layer1_correction_min_exits"],
        "not trained; the filter is used alone",
    )
    trades = _eligible_trades(tables)
    by = trades.groupby("strategy").size() if len(trades) else pd.Series(dtype=int)
    m_t = sel["layer2_learned_min_trades_per_strategy"]
    for s in sorted(funds["strategy"].dropna().unique()) if len(funds) else []:
        n = int(by.get(s, 0))
        row(
            f"Layer 2 learned required return ({s})",
            "trades with a usable price",
            n,
            m_t,
            n >= m_t,
            "rule-based fallback; status at best wide_band",
        )
    for rung, key in (
        ("boosted", "layer2_boosted_min_trades"),
        ("network", "layer2_network_min_trades"),
    ):
        row(
            f"Layer 2 {rung} challenger",
            "trades with a usable price",
            len(trades),
            sel[key],
            len(trades) >= sel[key],
            "not fitted",
        )
    groups = nav.groupby(nav["fund_id"].map(strategy)).size() if len(nav) else pd.Series()
    g_min = rep["conformal_min_group"]
    for s in sorted(funds["strategy"].dropna().unique()) if len(funds) else []:
        n = int(groups.get(s, 0))
        row(
            f"Band calibration by group ({s})",
            "truth events (NAVs)",
            n,
            g_min,
            n >= g_min,
            "calibrated on scores pooled across groups",
        )
    d_min = rep["leakage_min_dates"]
    row(
        "Leakage test",
        "distinct valuation dates",
        quarters,
        d_min,
        quarters >= d_min,
        "not informative; reported as not run",
    )
    if quarters < d_min:
        r.add(
            "leakage_untestable",
            "warning",
            "fund_nav",
            f"{quarters} distinct NAV dates; the leakage test needs {d_min}",
        )
    row(
        "Particle filter",
        "Gaussian check on the filter's innovations",
        "decided at fit",
        "Jarque-Bera p < 0.01 and excess kurtosis > 3",
        True,
        "",
    )


def check_tables(tables: dict[str, pd.DataFrame], now: pd.Timestamp | None = None) -> CheckResult:
    now = now or pd.Timestamp.now(tz="UTC")
    r = CheckResult()
    for name in CORE:
        if name not in tables or tables[name].empty:
            r.add(
                "missing_core_table",
                "error",
                name,
                "required: without it no model can be fitted (funds, NAVs, cash flows and"
                " public series are the smallest dataset that trains anything)",
            )
    if "stakes" not in tables or tables["stakes"].empty:
        r.add(
            "no_stakes",
            "warning",
            "stakes",
            "no stakes: funds can be fitted and scored, but no stake can be valued",
        )
    for name in TABLES:
        if name not in tables or tables[name].empty:
            r.add("absent_table", "info", name, "not delivered; the model runs without it")
    present = {k: v for k, v in tables.items() if not v.empty}
    store_ok = _schema(present, r)
    sections = [
        ("identifiers", lambda: _identifiers(present, r)),
        ("currencies", lambda: _money(present, r)),
        ("rate units", lambda: _rate_units(present, r)),
        ("timestamps", lambda: _timestamps(present, r, now)),
        ("coverage", lambda: _coverage(present, r)),
    ]
    for label, run in sections:
        try:
            run()
        except Exception as exc:
            r.add("check_failed", "warning", label, f"could not run: {exc}")
    try:
        has_index = _series(present, r)
        _tiers(present, r, has_index)
    except Exception as exc:
        r.add("check_failed", "warning", "series and tiers", f"could not run: {exc}")
    try:
        _cutoffs(present, r, store_ok and not r.codes("error") & {"orphan_id", "schema"})
    except Exception as exc:
        r.add("check_failed", "warning", "cut-offs", f"could not run: {exc}")
    return r


def check_dataset(path: Path | str, now: pd.Timestamp | None = None) -> CheckResult:
    return check_tables(read_tables(path), now)


# ---------------------------------------------------------------- report


def _cell(v: Any) -> str:
    return re.sub(r"\|", "/", str(v))


def render(r: CheckResult, title: str) -> str:
    n_err = len(r.errors)
    n_warn = len([f for f in r.findings if f.level == "warning"])
    lines = [
        f"# {title}",
        "",
        f"**{n_err} errors, {n_warn} warnings.** "
        + ("Fix the errors before `friction fit`." if n_err else "Nothing blocks `friction fit`."),
        "",
    ]
    for level, heading in (("error", "Errors"), ("warning", "Warnings")):
        rows = [f for f in r.findings if f.level == level]
        if rows:
            lines += [f"## {heading}", "", "| Check | Where | What | Rows |", "|---|---|---|---|"]
            lines += [
                f"| {f.code} | {_cell(f.where)} | {_cell(f.message)} | "
                f"{'' if f.rows is None else f'{f.rows:,}'} |"
                for f in rows
            ]
            lines.append("")
    if r.coverage:
        c = r.coverage
        by_strategy = ", ".join(f"{k} {v}" for k, v in c["funds_by_strategy"].items())
        lines += [
            "## Coverage",
            "",
            f"- {c['funds']} funds ({by_strategy}); {c['funds_with_nav']} with NAVs.",
            f"- NAV history: {c['nav_quarters']} quarters"
            + (f", {c['nav_span'][0]} to {c['nav_span'][1]}" if c["nav_span"] else "")
            + f"; NAVs per fund: median {c['navs_per_fund']['median']:g},"
            f" {c['navs_per_fund']['min']} to {c['navs_per_fund']['max']}.",
            f"- Median reporting lag: {c['median_reporting_lag_days']:.0f} days."
            if c["median_reporting_lag_days"] is not None
            else "- No NAVs.",
            "",
        ]
    if r.tiers:
        lines += [
            "## Tier each fund can reach",
            "",
            "| Strategy | Funds | Tier 3 only (no NAV) | Tier 2 | Tier 1 possible (holdings) |",
            "|---|---|---|---|---|",
        ]
        lines += [
            f"| {t['strategy']} | {t['funds']} | {t['tier3_only']} | {t['tier2']} | "
            f"{t['tier1_possible']} |"
            for t in r.tiers
        ]
        lines += [
            "",
            "Tier 1 is decided per holding at each valuation (docs/spec/data-contract.md,"
            " section 4); this counts funds with any holdings data.",
            "",
        ]
    if r.series:
        lines += [
            "## Public series the models read",
            "",
            "| Series | Field | Present | From | To | Used for |",
            "|---|---|---|---|---|---|",
        ]
        lines += [
            f"| {s['instrument_id']} | {s['field']} | {'yes' if s['present'] else '**no**'} | "
            f"{s.get('first', '')} | {s.get('last', '')} | {s['used_for']} |"
            for s in r.series
        ]
        lines.append("")
    if r.cutoffs:
        lines += [
            "## Frozen cut-offs against this data",
            "",
            "| Component | Counts | Available | Needed | Met | If not met |",
            "|---|---|---|---|---|---|",
        ]
        lines += [
            f"| {c['component']} | {c['rule']} | {c['available']} | {c['needed']} | "
            f"{'yes' if c['met'] else '**no**'} | {c['if_not_met']} |"
            for c in r.cutoffs
        ]
        lines.append("")
    if r.tables:
        lines += ["## Tables", "", "| Table | Rows | as_of from | to |", "|---|---|---|---|"]
        for name in TABLES:
            t = r.tables.get(name)
            if t is None:
                lines.append(f"| {name} | – | | |")
            else:
                span = t.get("as_of", ["", ""])
                lines.append(f"| {name} | {t['rows']:,} | {span[0]} | {span[1]} |")
        lines.append("")
    info = [f for f in r.findings if f.level == "info"]
    if info:
        lines += ["Not delivered: " + ", ".join(f"`{f.where}`" for f in info) + ".", ""]
    return "\n".join(lines).rstrip() + "\n"
