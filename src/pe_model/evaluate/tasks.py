"""The classification tasks of D-33, built point in time from the contract tables.

Every row is a moment `t` at which a prediction could have been made (when a mark, a loan
report, a funding round or a quarter end became known); its features use only what was
known at `t`, and its label only what happened after `t`. A row whose outcome window runs
past the end of the data (`snap.at`) is dropped, not labelled negative.

| Task | Row | Positive when | Benchmark |
|---|---|---|---|
| `write_off` | holding mark | written off within `horizon_quarters` | Merton default probability |
| `exit` | holding mark | sold (any exit but a write-off) within one quarter | base rate |
| `non_accrual` | loan report | goes on non-accrual within `horizon_quarters` | rate by grade |
| `down_round` | venture round | the next round prices below this one | base rate |
| `fund_trades` | fund quarter end | its LP interests trade in the next quarter | Heckman logit |

`exit` is a discrete-time hazard: a logit on holding-quarter rows with the holding's age is
a hazard model with a logit as its baseline. It also carries the exit
prospects (D-38): the sponsor's exit record and how open the exit markets are
(`_exit_record`), beside the holding period. `down_round` sees only companies
that raised again: a company that failed without another round is not a row, so its base
rate understates trouble (survivorship, stated in the report).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from pe_model import config
from pe_model.layer1.holdings.common import survival_probability
from pe_model.store import Snapshot

QUARTER = pd.DateOffset(months=3)
YEAR = pd.Timedelta(days=365.25)
GRADES = {"AAA": 1, "AA": 2, "A": 3, "BBB": 4, "BB": 5, "B": 6, "CCC": 7, "CC": 8, "C": 9, "D": 10}


@dataclass
class Task:
    name: str
    description: str
    x: pd.DataFrame  # numeric features, plus any key column a benchmark reads
    numeric: list[str]
    y: np.ndarray
    groups: pd.Series  # the entity no fold may split
    as_of: pd.Series  # when the prediction is made
    benchmark: str  # base_rate | structural | grade | selection_logit
    note: str = ""


def _cfg() -> dict[str, Any]:
    cfg: dict[str, Any] = config.load("ml")["classifiers"]
    return cfg


def _ts(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True).astype("datetime64[ns, UTC]")


def _series_at(snap: Snapshot, iid: str, field: str, times: pd.Series) -> np.ndarray:
    s = snap.series(iid, field)
    if s.empty:
        return np.full(len(times), np.nan)
    idx = pd.DatetimeIndex(s.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    pos = idx.searchsorted(pd.DatetimeIndex(_ts(times)), side="right") - 1
    vals = s.to_numpy(dtype=float)
    return np.where(pos >= 0, vals[np.maximum(pos, 0)], np.nan)


def _return_1y(snap: Snapshot, iid: str, field: str, times: pd.Series) -> np.ndarray:
    now = _series_at(snap, iid, field, times)
    then = _series_at(snap, iid, field, _ts(times) - YEAR)
    with np.errstate(divide="ignore", invalid="ignore"):
        return now / then - 1.0


def _latest_known(
    rows: pd.DataFrame, table: pd.DataFrame, by: list[str], cols: list[str]
) -> pd.DataFrame:
    """For each row, the table's latest values known at the row's `t` (by `known_at`)."""
    if table.empty or rows.empty:
        return pd.DataFrame(np.nan, index=rows.index, columns=cols)
    left = rows[[*by, "t"]].astype({b: str for b in by}).reset_index().sort_values("t")
    right = table[[*by, "known_at", *cols]].astype({b: str for b in by})
    right = right.assign(t=_ts(right["known_at"])).drop(columns="known_at").sort_values("t")
    m = pd.merge_asof(left, right, on="t", by=by, direction="backward")
    return m.set_index("index").reindex(rows.index)[cols]


def _next_event(rows: pd.DataFrame, events: pd.DataFrame, by: list[str]) -> pd.Series:
    """For each row, the first event date strictly after its `t` (events: by + `date`)."""
    if events.empty or rows.empty:
        return pd.Series(pd.NaT, index=rows.index, dtype="datetime64[ns, UTC]")
    left = rows[[*by, "t"]].astype({b: str for b in by}).reset_index().sort_values("t")
    right = events[[*by, "date"]].astype({b: str for b in by})
    right = right.assign(t=_ts(right["date"]), next_date=_ts(right["date"]))
    right = right.drop(columns="date").sort_values("t")
    m = pd.merge_asof(left, right, on="t", by=by, direction="forward", allow_exact_matches=False)
    return m.set_index("index").reindex(rows.index)["next_date"]


def _years(delta: pd.Series) -> pd.Series:
    return delta.dt.total_seconds() / YEAR.total_seconds()


def _dummies(values: pd.Series, prefix: str) -> pd.DataFrame:
    cats = sorted(values.dropna().astype(str).unique())
    return pd.DataFrame(
        {f"{prefix}_{c}": (values.astype(str) == c).astype(float) for c in cats},
        index=values.index,
    )


def _within(t: pd.Series, nxt: pd.Series, quarters: int) -> np.ndarray:
    limit = _ts(t) + quarters * QUARTER
    return (nxt.notna() & (nxt <= limit)).to_numpy(dtype=float)


def _censored(t: pd.Series, quarters: int, end: pd.Timestamp) -> np.ndarray:
    """True where the whole outcome window is observed."""
    return np.asarray(_ts(t) + quarters * QUARTER <= end, dtype=bool)


# ------------------------------------------------------------------- holdings


def _financials(snap: Snapshot) -> pd.DataFrame:
    f = snap.latest("company_financials")
    f = f[f["period_type"] == "ltm"].sort_values(["company_id", "as_of"]).copy()
    if f.empty:
        return f.assign(**dict.fromkeys(FIN, np.nan), net_debt=np.nan)
    rev = f["revenue"].astype(float)
    ebitda = f["ebitda"].astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        f["growth"] = f.groupby("company_id")["revenue"].pct_change(4)
        f["log_revenue"] = np.where(rev > 0, np.log(rev), np.nan)
        f["ebitda_margin"] = np.where(rev > 0, ebitda / rev, np.nan)
        f["leverage"] = np.where(ebitda > 0, f["net_debt"].astype(float) / ebitda, np.nan)
        ie = f["interest_expense"].astype(float)
        f["interest_cover"] = np.where(ie > 0, ebitda / ie, np.nan)
        ocf = f["operating_cash_flow"].astype(float)
        runway = np.where(ocf < 0, f["cash"].astype(float) / (-ocf / 12.0), 120.0)
        f["runway_months"] = np.clip(runway, 0.0, 120.0)
    return f


FIN = ["growth", "log_revenue", "ebitda_margin", "leverage", "interest_cover", "runway_months"]


def _holding_rows(snap: Snapshot) -> pd.DataFrame:
    h = snap.latest("holdings").copy()
    if h.empty:
        return h
    h["t"] = _ts(h["known_at"])
    funds = snap.latest("funds").set_index("fund_id")
    h["strategy"] = h["fund_id"].map(funds["strategy"]).astype(str)
    sector = snap.latest("companies").set_index("company_id")["sector"]
    h["sector"] = h["company_id"].map(sector)
    r = snap.latest("realisations")
    full = r[r["share_sold"].isna() | (r["share_sold"] >= 0.999)]
    gone = full.groupby(["fund_id", "company_id"])["as_of"].min().rename("exit_at")
    h = h.join(gone, on=["fund_id", "company_id"])
    h = h[h["exit_at"].isna() | (h["t"] < _ts(h["exit_at"]))].copy()
    mark, cost = h["mark"].astype(float), h["cost"].astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        h["log_mark_to_cost"] = np.where((mark > 0) & (cost > 0), np.log(mark / cost), np.nan)
    e = snap.latest("holding_entries")
    entry = e.groupby(["fund_id", "company_id"])["as_of"].min().rename("entry_at")
    first = h.groupby(["fund_id", "company_id"])["as_of"].transform("min")
    h = h.join(entry, on=["fund_id", "company_id"])
    start = _ts(h["entry_at"].fillna(first))
    h["age_years"] = _years(h["t"] - start)
    fin = _financials(snap)
    h[[*FIN, "net_debt"]] = _latest_known(h, fin, ["company_id"], [*FIN, "net_debt"]).to_numpy()
    h["hy"] = _series_at(snap, "SPRD-HY", "level", h["t"])
    h["eq_1y"] = _return_1y(snap, "EQ-MKT", "total_return_index", h["t"])
    return h.reset_index(drop=True)


def _structural_pd(h: pd.DataFrame, years: float) -> np.ndarray:
    """1 - Merton survival over `years`: EV from the mark grossed up by ownership plus net
    debt, struck at net debt, with volatility hypot(0.2, strategy prior) as the
    mark-forward model uses when a comparable set's volatility is unknown."""
    cfg = config.load("layer1")["holdings"]
    strategy = h["strategy"].astype(str)
    own = h["ownership_share"].astype(float)
    own = own.where(np.isfinite(own) & (own > 0), strategy.map(cfg["default_ownership"]))
    idio = strategy.map(cfg["idio_vol"]).astype(float).to_numpy()
    own_a = own.astype(float).to_numpy()
    debt = h["net_debt"].astype(float).to_numpy()
    mark = h["mark"].astype(float).to_numpy()
    out = np.full(len(h), np.nan)
    for i in np.flatnonzero(np.isfinite(own_a) & (own_a > 0) & np.isfinite(idio)):
        if not (np.isfinite(debt[i]) and np.isfinite(mark[i])):
            continue
        ev = mark[i] / own_a[i] + debt[i]
        vol = float(np.hypot(0.2, idio[i]))
        out[i] = 1.0 - survival_probability(float(ev), float(debt[i]), vol, years)
    return out


HOLDING_NUMERIC = ["log_mark_to_cost", "ownership_share", "age_years", *FIN, "hy", "eq_1y"]


def _holding_x(h: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    x = h[HOLDING_NUMERIC].astype(float)
    x = pd.concat([x, _dummies(h["sector"], "sector"), _dummies(h["strategy"], "strategy")], axis=1)
    return x, list(x.columns)


def write_off_task(snap: Snapshot) -> Task | str:
    h = _holding_rows(snap)
    if h.empty:
        return "no holdings"
    hq = int(_cfg()["horizon_quarters"])
    r = snap.latest("realisations")
    events = [r.loc[r["exit_type"] == "write_off", ["fund_id", "company_id", "as_of"]]]
    events.append(h.loc[h["status"] == "written_off", ["fund_id", "company_id", "as_of"]])
    ev = pd.concat(events).rename(columns={"as_of": "date"})
    h["next"] = _next_event(h, ev, ["fund_id", "company_id"])
    h = h[_censored(h["t"], hq, snap.at)].reset_index(drop=True)
    if h.empty:
        return "no holding mark has a complete outcome window"
    x, numeric = _holding_x(h)
    x["structural_pd"] = _structural_pd(h, hq / 4.0)
    return Task(
        "write_off",
        f"Holding written off within {hq} quarters of a mark",
        x,
        numeric,
        _within(h["t"], h["next"], hq),
        h["company_id"].astype(str),
        h["t"],
        "structural",
    )


EXIT_PROSPECTS = ["sponsor_exit_rate", "exit_volume_1y"]


def _ns(s: pd.Series) -> np.ndarray:
    return _ts(s).astype("int64").to_numpy()


def _first(rows: pd.DataFrame, column: str) -> pd.DataFrame:
    """Per holding (fund and company), the first moment in `column`, as `when`."""
    when = rows.assign(when=_ns(rows[column])).groupby(["fund_id", "company_id"])["when"].min()
    return when.reset_index()


def _exit_record(snap: Snapshot, h: pd.DataFrame) -> pd.DataFrame:
    """Exit prospects as known at each row's moment. `sponsor_exit_rate`: of the holdings
    the fund's manager had reported by then, the share it had sold in full (any exit but
    a write-off). `exit_volume_1y`: log of one plus the full exits, across every fund,
    that became known over the year before: how open the exit markets are."""
    manager = snap.latest("funds").set_index("fund_id")["manager_id"]
    r = snap.latest("realisations")
    full = r["share_sold"].isna() | (r["share_sold"] >= 0.999)
    sold = _first(r[full & (r["exit_type"] != "write_off")], "known_at")
    held = _first(h, "t")
    t = _ns(h["t"])
    every = np.sort(sold["when"].to_numpy())
    year = int(YEAR.total_seconds() * 1e9)
    volume = np.searchsorted(every, t, side="right") - np.searchsorted(
        every, t - year, side="right"
    )
    rate = np.full(len(h), np.nan)
    by_row = h["fund_id"].map(manager).to_numpy(dtype=object)
    for m in pd.unique(by_row[pd.notna(by_row)]):
        rows = by_row == m
        reported = np.sort(held.loc[(held["fund_id"].map(manager) == m).to_numpy(), "when"])
        exited = np.sort(sold.loc[(sold["fund_id"].map(manager) == m).to_numpy(), "when"])
        n = np.searchsorted(reported, t[rows], side="right")
        k = np.searchsorted(exited, t[rows], side="right")
        rate[rows] = np.clip(k / np.maximum(n, 1), 0.0, 1.0)
    return pd.DataFrame(
        {"sponsor_exit_rate": rate, "exit_volume_1y": np.log1p(volume.astype(float))},
        index=h.index,
    )


def exit_task(snap: Snapshot) -> Task | str:
    h = _holding_rows(snap)
    if h.empty:
        return "no holdings"
    r = snap.latest("realisations")
    sold = r.loc[r["exit_type"] != "write_off", ["fund_id", "company_id", "as_of"]]
    h["next"] = _next_event(h, sold.rename(columns={"as_of": "date"}), ["fund_id", "company_id"])
    h[EXIT_PROSPECTS] = _exit_record(snap, h)
    h = h[_censored(h["t"], 1, snap.at)].reset_index(drop=True)
    if h.empty:
        return "no holding mark has a complete outcome window"
    x, numeric = _holding_x(h)
    x[EXIT_PROSPECTS] = h[EXIT_PROSPECTS].astype(float)
    numeric = [*numeric, *EXIT_PROSPECTS]
    return Task(
        "exit",
        "Holding sold (any exit but a write-off) within one quarter of a mark",
        x,
        numeric,
        _within(h["t"], h["next"], 1),
        h["company_id"].astype(str),
        h["t"],
        "base_rate",
    )


# ----------------------------------------------------------------------- credit


def _grade_rank(g: pd.Series) -> np.ndarray:
    core = g.astype(str).str.upper().str.replace(r"[+\-0-9 ]", "", regex=True)
    return core.map(GRADES).to_numpy(dtype=float)


def non_accrual_task(snap: Snapshot) -> Task | str:
    c = snap.latest("credit_positions").copy()
    if c.empty:
        return "no credit positions"
    hq = int(_cfg()["horizon_quarters"])
    c["t"] = _ts(c["known_at"])
    bad = c.loc[c["non_accrual"].fillna(False).astype(bool), ["facility_id", "as_of"]]
    c["next"] = _next_event(c, bad.rename(columns={"as_of": "date"}), ["facility_id"])
    first_bad = bad.groupby("facility_id")["as_of"].min()
    already = c["facility_id"].map(first_bad)
    c = c[already.isna() | (c["t"] < _ts(already))]
    c = c[~c["non_accrual"].fillna(False).astype(bool)]
    c = c[_censored(c["t"], hq, snap.at)].reset_index(drop=True)
    if c.empty:
        return "no loan report has a complete outcome window"
    fin = _financials(snap)
    c[["leverage", "interest_cover"]] = _latest_known(
        c, fin, ["company_id"], ["leverage", "interest_cover"]
    ).to_numpy()
    x = pd.DataFrame(
        {
            "spread_bps": c["spread_bps"].astype(float),
            "coupon_rate": c["coupon_rate"].astype(float),
            "floating": (c["coupon_type"] == "floating").astype(float),
            "pik_share": c["pik_share"].astype(float),
            "years_to_maturity": _years(_ts(c["maturity_date"]) - c["t"]),
            "grade_rank": _grade_rank(c["grade"]),
            "leverage": c["leverage"].astype(float),
            "interest_cover": c["interest_cover"].astype(float),
            "hy": _series_at(snap, "SPRD-HY", "level", c["t"]),
        }
    )
    x = pd.concat([x, _dummies(c["seniority"], "seniority")], axis=1)
    numeric = list(x.columns)
    x["grade"] = c["grade"].astype(str)
    return Task(
        "non_accrual",
        f"Loan goes on non-accrual within {hq} quarters of a report",
        x,
        numeric,
        _within(c["t"], c["next"], hq),
        c["company_id"].astype(str),
        c["t"],
        "grade",
    )


# ---------------------------------------------------------------------- venture


def down_round_task(snap: Snapshot) -> Task | str:
    v = snap.latest("venture_rounds").sort_values(["company_id", "as_of"]).copy()
    if v.empty:
        return "no venture rounds"
    v["t"] = _ts(v["known_at"])
    g = v.groupby("company_id")
    v["next_post"] = g["post_money"].shift(-1)
    v["round_number"] = g.cumcount() + 1.0
    v["months_since_previous"] = _years(v["t"] - g["t"].shift(1)) * 12.0
    v = v[(v["post_money"] > 0) & (v["next_post"] > 0)].reset_index(drop=True)
    if v.empty:
        return "no company has two priced rounds"
    sector = snap.latest("companies").set_index("company_id")["sector"]
    raised = v["amount_raised"].astype(float)
    post = v["post_money"].astype(float)
    x = pd.DataFrame(
        {
            "log_post_money": np.log(post),
            "log_raised": np.where(raised > 0, np.log(raised.where(raised > 0)), np.nan),
            "dilution": raised / post,
            "round_number": v["round_number"],
            "months_since_previous": v["months_since_previous"],
            "liquidation_preference": v["liquidation_preference_multiple"].astype(float),
            "participating": v["participating"].astype(float),
            "vc_1y": _return_1y(snap, "IDX-VC", "total_return_index", v["t"]),
            "hy": _series_at(snap, "SPRD-HY", "level", v["t"]),
        }
    )
    x = pd.concat([x, _dummies(v["company_id"].map(sector), "sector")], axis=1)
    return Task(
        "down_round",
        "The next funding round prices below this one",
        x,
        list(x.columns),
        (v["next_post"] < v["post_money"]).to_numpy(dtype=float),
        v["company_id"].astype(str),
        v["t"],
        "base_rate",
        note="Only companies that raised again are rows: failures without a next round are"
        " missing, so the base rate understates trouble.",
    )


# ------------------------------------------------------------------------ funds


def fund_trade_task(snap: Snapshot) -> Task | str:
    trades = snap.latest("secondary_trades")
    nav = snap.latest("fund_nav")
    if trades.empty or nav.empty:
        return "no secondary trades" if trades.empty else "no fund NAVs"
    funds = snap.latest("funds").set_index("fund_id")
    q_end = pd.date_range(_ts(nav["as_of"]).min(), snap.at, freq="QE", tz="UTC")
    rows = pd.MultiIndex.from_product([funds.index.astype(str), q_end], names=["fund_id", "t"])
    f = rows.to_frame(index=False)
    f["t"] = _ts(f["t"])
    navs = nav.assign(nav_as_of=_ts(nav["as_of"]))
    cols = ["nav", "paid_in_total", "distributed_total", "nav_as_of"]
    f[cols] = _latest_known(f, navs, ["fund_id"], cols).to_numpy()
    f["staleness_days"] = (f["t"] - _ts(f["nav_as_of"])).dt.days
    f = f[f["staleness_days"].between(0, 365)]  # a fund with no NAV for a year is not quoted
    f = f[_censored(f["t"], 1, snap.at)].reset_index(drop=True)
    if f.empty:
        return "no fund quarter has a complete outcome window"
    t_ev = trades[["fund_id", "as_of"]].rename(columns={"as_of": "date"})
    f["next"] = _next_event(f, t_ev, ["fund_id"])
    vintage = f["fund_id"].map(funds["vintage_year"]).astype(float)
    start = _ts(f["fund_id"].map(funds["first_close"])).fillna(
        pd.to_datetime(vintage.astype("Int64").astype(str) + "-01-01", utc=True, errors="coerce")
    )
    paid = f["paid_in_total"].astype(float)
    dist = f["distributed_total"].astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = pd.DataFrame(
            {
                "age": _years(f["t"] - start).astype(float),
                "log_size": np.log(f["fund_id"].map(funds["fund_size"]).astype(float)),
                "hy": _series_at(snap, "SPRD-HY", "level", f["t"]),
                "dpi": np.where(paid > 0, dist / paid, np.nan),
                "tvpi": np.where(paid > 0, (f["nav"].astype(float) + dist) / paid, np.nan),
                "staleness_days": f["staleness_days"].astype(float),
            }
        )
    strategy = f["fund_id"].map(funds["strategy"])
    x = pd.concat([x, _dummies(strategy, "strategy")], axis=1)
    manager = f["fund_id"].map(funds["manager_id"]).fillna(f["fund_id"]).astype(str)
    return Task(
        "fund_trades",
        "The fund's LP interests trade in the next quarter",
        x,
        list(x.columns),
        _within(f["t"], f["next"], 1),
        manager,
        f["t"],
        "selection_logit",
    )


BUILDERS = {
    "write_off": write_off_task,
    "exit": exit_task,
    "non_accrual": non_accrual_task,
    "down_round": down_round_task,
    "fund_trades": fund_trade_task,
}


def all_tasks(snap: Snapshot) -> dict[str, Task | str]:
    """Every task, or why it cannot be built from this data."""
    return {name: build(snap) for name, build in BUILDERS.items()}
