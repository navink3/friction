"""The full feature lists (F-28), built beside the frozen models' shorter ones.

The frozen multiples ladder predicts from growth, margin, size, the 10-year yield and
sector, and the frozen required-return models from 17 fund, stake and market features.
The original design lists more. They are built here from contract fields
only, each from rows known at the time, so that `evaluate.challengers` can test whether
they improve on the frozen lists (D-38, D-41). Nothing here feeds a valuation.

**Company features** (`COMPANY_EXTRA`), per listed company-period. Changes are over four
reporting periods, as the frozen growth is.

| Feature | From |
|---|---|
| `growth_accel` | growth less growth four periods earlier |
| `margin_trend` | EBITDA margin less the margin four periods earlier |
| `operating_leverage` | % change in EBIT over % change in revenue |
| `leverage` | net debt over EBITDA (profitable companies) |
| `interest_cover` | EBITDA over interest expense |
| `cash_conversion` | cash from operations over EBITDA (profitable companies) |
| `recurring_share` | recurring share of revenue |
| `ebit_margin` | EBIT over revenue |
| `rule_of_40` | growth plus EBITDA margin |
| `burn_rate` | cash burned from operations over revenue (0 when not burning) |
| `runway_months` | cash over monthly burn, capped at 120 (120 when not burning) |
| `burn_multiple` | cash burned over net new revenue, capped at 10 (0 when not burning) |
| `loss_making` | 1 when EBITDA is negative |
| `market_beta` | beta of enterprise-value returns to the equity market, earlier quarters only |
| `rate_beta` | the same to changes in the 10-year yield, market held fixed (duration) |
| `revenue_cyclicality` | beta of revenue changes to the equity market (cyclicality) |
| `geo_<region>` | one column per region, when the table has more than one |

Private deals report only revenue, EBITDA and growth, so every other feature is missing
on those rows.

**Required-return features** (`STAKE_EXTRA`), per trade, as known on the trade date.

| Feature | From |
|---|---|
| `concentration` | sum of squared shares of the fund's latest marks (1 = one holding) |
| `manager_tvpi` | mean TVPI of the manager's earlier-vintage funds |
| `marking_gap` | how far the manager's past exits came in above their earlier marks (below) |
| `log_stake_nav` | log of the stake's reference NAV (stake size) |
| `financial_conditions` | level of the financial-conditions index, where the data has one |
| `log_secondary_volume` | log of one plus the trades known over the past year |

`marking_gap` is the mean log of exit proceeds over the mark two quarters before, across
the manager's full exits, shrunk toward zero. Positive means conservative marks.

A missing value stays missing here. Each feature that can be missing has a `_missing`
flag column, and the median is filled in inside each training fold (`Imputed`): median
imputation with a missing-value flag.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from pe_model import config
from pe_model.layer1.multiples import BASE_FEATURES, MONOTONE, _asof
from pe_model.store import Snapshot

COMPANY_EXTRA = [
    "growth_accel",
    "margin_trend",
    "operating_leverage",
    "leverage",
    "interest_cover",
    "cash_conversion",
    "recurring_share",
    "ebit_margin",
    "rule_of_40",
    "burn_rate",
    "runway_months",
    "burn_multiple",
    "loss_making",
    "market_beta",
    "rate_beta",
    "revenue_cyclicality",
]
# Always defined on a training row (from revenue, EBITDA and growth alone).
COMPANY_NEVER_MISSING = ("rule_of_40", "loss_making")
STAKE_EXTRA = [
    "concentration",
    "manager_tvpi",
    "marking_gap",
    "log_stake_nav",
    "financial_conditions",
    "log_secondary_volume",
]
YEAR = pd.Timedelta(days=365.25)


def _cfg() -> dict[str, Any]:
    cfg: dict[str, Any] = config.load("ml")["features"]
    return cfg


class Imputed:
    """A model whose missing inputs are filled with the medians of the rows it was fitted
    on (a column with no value at all is filled with 0). `make` builds the model."""

    def __init__(self, make: Callable[[], Any]) -> None:
        self.model = make()

    def _fill(self, x: np.ndarray) -> np.ndarray:
        a = np.asarray(x, dtype=float)
        return np.where(np.isnan(a), self.medians[None, :], a)

    def fit(self, x: np.ndarray, y: np.ndarray) -> Imputed:
        a = np.asarray(x, dtype=float)
        seen = ~np.isnan(a).all(axis=0)
        self.medians = np.zeros(a.shape[1])
        if seen.any():
            self.medians[seen] = np.nanmedian(a[:, seen], axis=0)
        self.model.fit(self._fill(a), y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(self._fill(x)), dtype=float).ravel()


# ---------------------------------------------------------------------- companies


def _ratio(num: pd.Series, den: pd.Series, positive_den: bool = True) -> pd.Series:
    """num / den, missing where the denominator is missing, zero or (by default) negative."""
    n, d = num.astype(float), den.astype(float)
    ok = (d > 0) if positive_den else (d != 0)
    return (n / d.where(ok)).astype(float)


def _one_company(
    g: pd.DataFrame, ev: np.ndarray, market: np.ndarray, rates: np.ndarray
) -> pd.DataFrame:
    """The features of one listed company, rows in time order."""
    cfg = _cfg()
    lag = int(cfg["change_periods"])
    cols = (
        "revenue",
        "ebitda",
        "ebit",
        "net_debt",
        "cash",
        "interest_expense",
        "operating_cash_flow",
        "recurring_revenue_share",
    )
    f = {c: pd.to_numeric(g[c], errors="coerce").astype(float) for c in cols}
    rev, ebitda, ebit, ocf = f["revenue"], f["ebitda"], f["ebit"], f["operating_cash_flow"]
    growth = rev.pct_change(lag, fill_method=None)
    margin = _ratio(ebitda, rev)
    out = pd.DataFrame(index=g.index)
    out["growth_accel"] = growth - growth.shift(lag)
    out["margin_trend"] = margin - margin.shift(lag)
    ebit_change = _ratio(ebit - ebit.shift(lag), ebit.shift(lag))
    cap = float(cfg["operating_leverage_cap"])
    out["operating_leverage"] = (ebit_change / growth.where(growth.abs() >= 0.01)).clip(-cap, cap)
    out["leverage"] = _ratio(f["net_debt"], ebitda)
    out["interest_cover"] = _ratio(ebitda, f["interest_expense"])
    out["cash_conversion"] = _ratio(ocf, ebitda)
    out["recurring_share"] = f["recurring_revenue_share"]
    out["ebit_margin"] = _ratio(ebit, rev)
    burn = (-ocf).clip(lower=0.0)  # missing where cash from operations is missing
    out["burn_rate"] = _ratio(burn, rev)
    months = float(cfg["runway_cap_months"])
    runway = (f["cash"] / (burn / 12.0).where(burn > 0)).clip(0.0, months)
    out["runway_months"] = runway.where(burn > 0, months).where(burn.notna() & f["cash"].notna())
    new_revenue = rev - rev.shift(lag)
    bm_cap = float(cfg["burn_multiple_cap"])
    multiple = (burn / new_revenue.where(new_revenue > 0)).clip(0.0, bm_cap)
    # Burning cash with no new revenue is the worst case, not a missing one.
    multiple = multiple.where(new_revenue > 0, bm_cap).where(burn > 0, 0.0)
    out["burn_multiple"] = multiple.where(burn.notna() & new_revenue.notna())
    r_ev, r_market = _log_change(ev), _log_change(market)
    out["market_beta"] = _rolling_beta(r_ev, r_market, cfg, cfg["beta_clip"]).to_numpy()
    d_rate = pd.Series(np.diff(np.asarray(rates, dtype=float), prepend=np.nan))
    out["rate_beta"] = _rolling_partial_beta(r_ev, d_rate, r_market, cfg).to_numpy()
    r_revenue = _log_change(rev.to_numpy())
    out["revenue_cyclicality"] = _rolling_beta(
        r_revenue, r_market, cfg, cfg["cyclicality_clip"]
    ).to_numpy()
    return out


def _log_change(level: np.ndarray) -> pd.Series:
    with np.errstate(divide="ignore", invalid="ignore"):
        return pd.Series(np.diff(np.log(np.where(level > 0, level, np.nan)), prepend=np.nan))


def _rolling_beta(y: pd.Series, x: pd.Series, cfg: dict[str, Any], clip: Any) -> pd.Series:
    """Rolling slope of `y` on `x` over the periods before each row's own, so the row's
    target is never in its feature."""
    n, least = int(cfg["beta_quarters"]), int(cfg["beta_min_quarters"])
    var = x.rolling(n, min_periods=least).var()
    beta = y.rolling(n, min_periods=least).cov(x) / var.where(var > 0)
    lo, hi = clip
    return beta.shift(1).clip(float(lo), float(hi))


def _rolling_partial_beta(
    y: pd.Series, x: pd.Series, control: pd.Series, cfg: dict[str, Any]
) -> pd.Series:
    """Rolling slope of `y` on `x` with `control` held fixed (least squares on the two),
    over the periods before each row's own: a company's value moves with the market far
    more than with rates, so the market has to be taken out to see the rate."""
    ok = y.notna() & x.notna() & control.notna()
    y, x, control = y.where(ok), x.where(ok), control.where(ok)
    n, least = int(cfg["beta_quarters"]), int(cfg["beta_min_quarters"])

    def cov(a: pd.Series, b: pd.Series) -> pd.Series:
        return a.rolling(n, min_periods=least).cov(b)

    spread = cov(x, x) * cov(control, control) - cov(x, control) ** 2
    slope = (cov(y, x) * cov(control, control) - cov(y, control) * cov(x, control)) / (
        spread.where(spread > 0)
    )
    lo, hi = cfg["rate_beta_clip"]
    return slope.shift(1).clip(float(lo), float(hi))


def _lagged_beta(ev: np.ndarray, market: np.ndarray, cfg: dict[str, Any]) -> pd.Series:
    """Rolling beta of log enterprise-value returns to log market returns."""
    return _rolling_beta(_log_change(ev), _log_change(market), cfg, cfg["beta_clip"])


def listed_features(snap: Snapshot) -> pd.DataFrame:
    """`COMPANY_EXTRA` (less the two computed from the training table itself) for every
    listed company-period known at `snap`, keyed by `group` (the instrument) and `as_of`."""
    extra = [c for c in COMPANY_EXTRA if c not in COMPANY_NEVER_MISSING]
    lf = snap.latest("listed_company_fundamentals")
    lf = lf[(lf["period_type"] == "ltm") & (lf["as_of"] <= snap.at)].sort_values("as_of")
    market = snap.series(str(_cfg()["market_instrument"]), "total_return_index")
    rates = snap.series(str(_cfg()["rate_instrument"]), "level")
    parts = []
    for iid, g in lf.groupby("instrument_id"):
        ev = _asof(snap.series(str(iid), "enterprise_value"), g["as_of"])
        f = _one_company(g, ev, _asof(market, g["as_of"]), _asof(rates, g["as_of"]))
        f.insert(0, "as_of", pd.to_datetime(g["as_of"], utc=True).to_numpy())
        f.insert(0, "group", str(iid))
        parts.append(f)
    if not parts:
        return pd.DataFrame(columns=["group", "as_of", *extra])
    return pd.concat(parts, ignore_index=True).drop_duplicates(["group", "as_of"], keep="last")


def company_table(snap: Snapshot, base: pd.DataFrame) -> pd.DataFrame:
    """The frozen training table (`layer1.multiples.training_table`) with `COMPANY_EXTRA`
    and each row's `region` added, row for row. Private-deal rows keep only what a deal
    reports."""
    t = base.copy()
    extra = listed_features(snap)
    key = pd.MultiIndex.from_arrays([t["group"].astype(str), pd.to_datetime(t["as_of"], utc=True)])
    found = extra.set_index(["group", "as_of"]).reindex(key)
    listed = (t["private"].to_numpy(dtype=float) == 0.0)[:, None]
    for c in found.columns:
        t[c] = np.where(listed[:, 0], found[c].to_numpy(dtype=float), np.nan)
    t["rule_of_40"] = t["growth"].astype(float) + t["margin"].astype(float)
    t["loss_making"] = (t["ebitda"].astype(float) < 0).astype(float)
    t["region"] = t["group"].map(_regions(snap))
    return t


def _regions(snap: Snapshot) -> pd.Series:
    """Region by training-table group: a listed company's, or a private deal's."""
    region = snap.latest("instruments").set_index("instrument_id")["geography"]
    deals = snap.latest("private_deals")
    if len(deals):
        group = deals["company_id"].fillna(deals["deal_id"])
        by_deal = deals.assign(group=group).drop_duplicates("group").set_index("group")
        region = pd.concat([region, by_deal.loc[~by_deal.index.isin(region.index), "geography"]])
    return region


def flagged(features: list[str], never_missing: tuple[str, ...] = ()) -> list[str]:
    return [f"{c}_missing" for c in features if c not in never_missing]


def company_design(
    t: pd.DataFrame, sectors: list[str], regions: Sequence[str] = ()
) -> tuple[pd.DataFrame, list[str], list[int]]:
    """Numeric design on the full list: the frozen features, `COMPANY_EXTRA`, a missing
    flag for each extra that can be missing, one-hot sectors and, when given, one-hot
    regions; with the monotone signs (the frozen ones; no sign is imposed on an added
    feature)."""
    x = t[[*BASE_FEATURES, *COMPANY_EXTRA]].astype(float).copy()
    for c in COMPANY_EXTRA:
        if c not in COMPANY_NEVER_MISSING:
            x[f"{c}_missing"] = t[c].isna().astype(float)
    for s in sectors:
        x[f"sec_{s}"] = (t["sector"] == s).astype(float)
    for r in regions:
        x[f"geo_{r}"] = (t["region"] == r).astype(float)
    numeric = list(x.columns)
    monotone = [MONOTONE.get(c, 0) for c in numeric]
    return pd.concat([x, t[["sector", "period"]]], axis=1), numeric, monotone


# ------------------------------------------------------------------------- stakes


def _known(df: pd.DataFrame, at: pd.Timestamp) -> pd.DataFrame:
    return df[(df["known_at"] <= at) & (df["as_of"] <= at)]


def _concentration(holdings: pd.DataFrame, at: pd.Timestamp) -> float:
    """Sum of squared shares of the fund's marks in its latest report known at `at`."""
    h = _known(holdings, at)
    if h.empty:
        return float("nan")
    h = h[h["as_of"] == h["as_of"].max()].drop_duplicates("company_id", keep="last")
    if "status" in h:
        h = h[h["status"].isna() | (h["status"].astype(str) == "active")]
    marks = h["mark"].astype(float)
    marks = marks[marks > 0]
    total = float(marks.sum())
    return float(((marks / total) ** 2).sum()) if total > 0 else float("nan")


def _tvpi(nav: pd.DataFrame, at: pd.Timestamp) -> float:
    n = _known(nav, at)
    if n.empty:
        return float("nan")
    last = n.sort_values(["as_of", "known_at"]).iloc[-1]
    paid = float(last["paid_in_total"]) if pd.notna(last["paid_in_total"]) else float("nan")
    if not paid > 0 or pd.isna(last["nav"]) or pd.isna(last["distributed_total"]):
        return float("nan")
    return float((float(last["nav"]) + float(last["distributed_total"])) / paid)


def _exit_gaps(snap: Snapshot) -> pd.DataFrame:
    """One row per full exit: its fund, when it became known, and the log of proceeds over
    the mark standing `marking_gap_days` before the exit."""
    cfg = _cfg()
    real = snap.latest("realisations")
    real = real[real["share_sold"].fillna(1.0).astype(float) >= float(cfg["full_exit_share"])]
    holdings = snap.table("holdings")
    by_pair = {k: g for k, g in holdings.groupby(["fund_id", "company_id"])}
    rows = []
    for r in real.to_dict("records"):
        h = by_pair.get((r["fund_id"], r["company_id"]))
        if h is None:
            continue
        before = pd.Timestamp(r["as_of"]) - pd.Timedelta(days=int(cfg["marking_gap_days"]))
        h = h[(h["as_of"] <= before) & (h["known_at"] <= pd.Timestamp(r["known_at"]))]
        if h.empty:
            continue
        mark = float(h.sort_values(["as_of", "known_at"])["mark"].iloc[-1])
        proceeds = float(r["proceeds"])
        if mark > 0 and proceeds > 0:
            rows.append(
                {
                    "fund_id": str(r["fund_id"]),
                    "known_at": pd.Timestamp(r["known_at"]),
                    "log_gap": float(np.log(proceeds / mark)),
                }
            )
    return pd.DataFrame(rows, columns=["fund_id", "known_at", "log_gap"])


def stake_extras(snap: Snapshot, labels: pd.DataFrame) -> pd.DataFrame:
    """`STAKE_EXTRA` for each labelled trade, from what was known on its trade date.
    `labels` needs `trade_id`, `fund_id` and `as_of`."""
    cfg = _cfg()
    funds = snap.latest("funds").set_index("fund_id")
    manager = funds["manager_id"].where(funds["manager_id"].notna(), funds.index.to_series())
    vintage = funds["vintage_year"].astype(float)
    holdings = {str(k): g for k, g in snap.table("holdings").groupby("fund_id")}
    nav = {str(k): g for k, g in snap.table("fund_nav").groupby("fund_id")}
    trades = snap.latest("secondary_trades")
    stake_nav = trades.set_index("trade_id")["reference_nav"].astype(float)
    gaps = _exit_gaps(snap)
    gaps = gaps.assign(manager=gaps["fund_id"].map(manager.rename(index=str)).to_numpy())
    instruments = snap.latest("instruments")
    fci_ids = instruments.loc[instruments["kind"] == "financial_conditions", "instrument_id"]
    fci = snap.series(str(fci_ids.iloc[0]), "level") if len(fci_ids) else pd.Series(dtype=float)
    shrink = float(cfg["marking_gap_prior_exits"])
    rows = []
    for lab in labels.to_dict("records"):
        fid, at = str(lab["fund_id"]), pd.Timestamp(lab["as_of"])
        mgr = manager.get(fid, fid)
        peers = [
            str(p)
            for p in funds.index[(manager == mgr).to_numpy()]
            if str(p) != fid and vintage.get(p, np.nan) < vintage.get(fid, np.nan)
        ]
        tvpis = [_tvpi(nav[p], at) for p in peers if p in nav]
        tvpis = [v for v in tvpis if np.isfinite(v)]
        g = gaps[(gaps["manager"] == mgr) & (gaps["known_at"] <= at)]["log_gap"]
        ref = stake_nav.get(lab.get("trade_id"), np.nan)
        volume = int(((trades["as_of"] > at - YEAR) & (trades["as_of"] < at)).sum())
        rows.append(
            {
                "concentration": (
                    _concentration(holdings[fid], at) if fid in holdings else float("nan")
                ),
                "manager_tvpi": float(np.mean(tvpis)) if tvpis else float("nan"),
                "marking_gap": (
                    float(g.mean() * len(g) / (len(g) + shrink)) if len(g) else float("nan")
                ),
                "log_stake_nav": float(np.log(ref)) if np.isfinite(ref) and ref > 0 else np.nan,
                "financial_conditions": float(_asof(fci, pd.Series([at]))[0]),
                "log_secondary_volume": float(np.log1p(volume)),
            }
        )
    return pd.DataFrame(rows, index=labels.index, columns=STAKE_EXTRA)
