"""The fund-level benchmark (D-34): the model ladder, fitted on reported NAVs alone.

It predicts each fund's flow-adjusted log return from its last known NAV to the valuation
date, from market moves and the fund's own figures, and values the fund as

    last NAV x exp(predicted return) + calls - distributions since that NAV.

Training pairs are every two NAVs of one fund, both known at the fit time and at most
`ml.benchmark.max_gap_quarters` apart; the target is log((NAV_1 - net flows) / NAV_0),
the same return B2 assumes equals the strategy index's. The ladder (OLS to network,
`ml/ladder.py`) is climbed on folds grouped by manager every `reselect_every_fits` fits;
between climbs the chosen rung is refitted on the new data.

It is a benchmark only. Its target is the *reported* NAV, a smoothed proxy of value, which
biased the model trained on it in rehearsal (F-25); it is scored by the harness beside B2
and the Layer 1 model and never feeds a valuation.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from friction import config
from friction.backtest.baselines import rollforward, strategy_index_series
from friction.backtest.interface import POINT
from friction.ml.ladder import MedianRule, climb, rungs
from friction.store import Snapshot

YEAR = pd.Timedelta(days=365.25)
QUARTER_DAYS = 365.25 / 4
MARKET = (
    ("eq_log_return", "EQ-MKT", "total_return_index", "log"),
    ("hy_change", "SPRD-HY", "level", "diff"),
)
NUMERIC_BASE = [
    "gap_years",
    "index_log_return",
    "eq_log_return",
    "hy_change",
    "age_years",
    "log_nav",
    "tvpi",
    "dpi",
    "net_flow_share",
]
MONOTONE_BASE = {"index_log_return": 1, "eq_log_return": 1}


def _cfg() -> dict[str, Any]:
    cfg: dict[str, Any] = config.load("ml")["benchmark"]
    return cfg


def strategies() -> list[str]:
    """A fixed list, so the dummy columns are the same at every fit and valuation."""
    return sorted(config.load("baselines")["strategy_index"])


def numeric() -> list[str]:
    return [*NUMERIC_BASE, *(f"strategy_{s}" for s in strategies())]


def monotone() -> list[int]:
    return [MONOTONE_BASE.get(c, 0) for c in numeric()]


def _at(series: pd.Series, times: pd.Series) -> np.ndarray:
    """The series' last value at or before each time (NaN before it starts)."""
    out = np.full(len(times), np.nan)
    if series.empty:
        return out
    idx = pd.DatetimeIndex(series.index)
    t = pd.DatetimeIndex(pd.to_datetime(times, utc=True))
    ok = np.asarray(t.notna(), dtype=bool)
    pos = idx.searchsorted(t[ok], side="right") - 1
    vals = np.where(pos >= 0, series.to_numpy(dtype=float)[np.maximum(pos, 0)], np.nan)
    out[ok] = vals
    return out


def _move(series: pd.Series, start: pd.Series, end: pd.Series, how: str) -> np.ndarray:
    a, b = _at(series, start), _at(series, end)
    if how == "diff":
        return b - a
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((a > 0) & (b > 0), np.log(b / a), np.nan)


def features(snap: Snapshot, rows: pd.DataFrame) -> pd.DataFrame:
    """Rows need fund_id, start (the NAV date), end, nav, paid_in_total, distributed_total
    and net_flow (calls less distributions between start and end)."""
    funds = snap.latest("funds").set_index("fund_id")
    fid = rows["fund_id"].astype(str)
    start = pd.to_datetime(rows["start"], utc=True)
    end = pd.to_datetime(rows["end"], utc=True)
    strategy = fid.map(funds["strategy"]).astype(str)
    nav = rows["nav"].astype(float)
    paid = rows["paid_in_total"].astype(float)
    dist = rows["distributed_total"].astype(float)
    x = pd.DataFrame(index=rows.index)
    x["gap_years"] = (end - start).dt.total_seconds() / YEAR.total_seconds()
    x["index_log_return"] = np.nan
    for s in strategy.unique():
        m = (strategy == s).to_numpy()
        x.loc[m, "index_log_return"] = _move(
            strategy_index_series(snap, s), start[m], end[m], "log"
        )
    for col, iid, field, how in MARKET:
        x[col] = _move(snap.series(iid, field), start, end, how)
    first = pd.to_datetime(fid.map(funds["first_close"]), utc=True, errors="coerce")
    vintage = pd.to_datetime(
        fid.map(funds["vintage_year"]).astype("Int64").astype(str) + "-01-01",
        utc=True,
        errors="coerce",
    )
    x["age_years"] = (end - first.fillna(vintage)).dt.total_seconds() / YEAR.total_seconds()
    with np.errstate(divide="ignore", invalid="ignore"):
        x["log_nav"] = np.where(nav > 0, np.log(nav), np.nan)
        x["tvpi"] = np.where(paid > 0, (nav + dist) / paid, np.nan)
        x["dpi"] = np.where(paid > 0, dist / paid, np.nan)
        x["net_flow_share"] = np.where(nav > 0, rows["net_flow"].astype(float) / nav, np.nan)
    for s in strategies():
        x[f"strategy_{s}"] = (strategy == s).astype(float).to_numpy()
    x["strategy"] = strategy.to_numpy()
    return x


def _signed_flows(snap: Snapshot) -> pd.DataFrame:
    cfg = config.load("baselines")["rollforward"]
    f = snap.table("fund_cashflows")
    f = f[f["as_of"] <= snap.at]
    sign = f["flow_type"].map(
        {**dict.fromkeys(cfg["add"], 1.0), **dict.fromkeys(cfg["subtract"], -1.0)}
    )
    f = f[sign.notna()]
    return pd.DataFrame(
        {
            "fund_id": f["fund_id"].astype(str).to_numpy(),
            "as_of": pd.to_datetime(f["as_of"], utc=True).to_numpy(),
            "signed": (f["amount"].astype(float) * sign[sign.notna()]).to_numpy(),
        }
    )


def training_pairs(snap: Snapshot, window_start: pd.Timestamp | None = None) -> pd.DataFrame:
    """Every pair of one fund's known NAVs at most `max_gap_quarters` apart, with the
    target, the features as they stood at the later NAV date, and the manager."""
    nav = snap.latest("fund_nav").copy()
    if nav.empty:
        return pd.DataFrame()
    nav["fund_id"] = nav["fund_id"].astype(str)
    nav["as_of"] = pd.to_datetime(nav["as_of"], utc=True)
    if window_start is not None:
        nav = nav[nav["as_of"] >= window_start]
    nav = nav.sort_values(["fund_id", "as_of"]).reset_index(drop=True)
    max_days = int(_cfg()["max_gap_quarters"]) * QUARTER_DAYS + 15
    cols = ["fund_id", "as_of", "nav", "paid_in_total", "distributed_total"]
    left = nav[cols].rename(columns={"as_of": "start"})
    right = nav[["fund_id", "as_of", "nav"]].rename(columns={"as_of": "end", "nav": "nav_end"})
    p = left.merge(right, on="fund_id")
    days = (p["end"] - p["start"]).dt.days
    p = p[(days > 0) & (days <= max_days)].reset_index(drop=True)
    if p.empty:
        return p
    flows = _signed_flows(snap)
    m = p[["fund_id", "start", "end"]].reset_index().merge(flows, on="fund_id")
    m = m[(m["as_of"] > m["start"]) & (m["as_of"] <= m["end"])]
    p["net_flow"] = m.groupby("index")["signed"].sum().reindex(p.index, fill_value=0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (p["nav_end"].astype(float) - p["net_flow"]) / p["nav"].astype(float)
    ok = (p["nav"] > 0) & (ratio > 0)
    p["y"] = np.where(ok, np.log(ratio.where(ok, 1.0)), np.nan)
    p = p[np.isfinite(p["y"])].reset_index(drop=True)
    x = features(snap, p)
    funds = snap.latest("funds").set_index("fund_id")
    manager = p["fund_id"].map(funds["manager_id"]).fillna(p["fund_id"]).astype(str)
    return pd.concat([p, x], axis=1).assign(manager=manager.to_numpy())


class FundLadder:
    """A `FundValuer` (backtest/interface.py), scored by `walk_forward` like B2."""

    name = "fund_ladder"

    def __init__(self) -> None:
        self.fits = 0
        self.chosen: str | None = None
        self.model: Any = None
        self.medians: pd.Series | None = None
        self.n_train = 0

    def fit(self, snap: Snapshot, window_start: pd.Timestamp | None) -> None:
        cfg = _cfg()
        pairs = training_pairs(snap, window_start)
        cols = numeric()
        if not pairs.empty:
            pairs = pairs.dropna(subset=cols).reset_index(drop=True)
        self.n_train = len(pairs)
        k = int(cfg["folds"])
        if len(pairs) < int(cfg["min_rows"]) or pairs["manager"].nunique() < k:
            self.model = None
            return
        x, y, mono = pairs[[*cols, "strategy"]], pairs["y"].to_numpy(dtype=float), monotone()
        if self.chosen is None or self.fits % int(cfg["reselect_every_fits"]) == 0:
            self.chosen = climb(x, y, pairs["manager"], cols, ["strategy"], mono, k=k).chosen
        self.fits += 1
        self.medians = pairs[cols].median()
        self.model = self._fit_chosen(x, y, mono)

    def _fit_chosen(self, x: pd.DataFrame, y: np.ndarray, mono: list[int]) -> Any:
        cols = numeric()
        if self.chosen == "median_rule":
            return ("frame", MedianRule(["strategy"]).fit(x, y))
        made = {r.name: r.make for r in rungs(mono, len(y))}
        names = ["boosting", "network"] if self.chosen == "stack" else [str(self.chosen)]
        models = [made[n]().fit(x[cols].to_numpy(dtype=float), y) for n in names]
        return ("array", models)

    def _predict(self, x: pd.DataFrame) -> np.ndarray:
        kind, m = self.model
        if kind == "frame":
            return np.asarray(m.predict(x), dtype=float)
        a = x[numeric()].fillna(self.medians).to_numpy(dtype=float)
        return np.mean([np.asarray(mm.predict(a), dtype=float).ravel() for mm in m], axis=0)

    def value(self, snap: Snapshot, fund_ids: Sequence[str]) -> pd.DataFrame:
        rf = rollforward(snap, fund_ids)
        out = pd.DataFrame({POINT: np.nan}, index=rf.index)
        if self.model is None:
            return out
        nav = snap.latest("fund_nav").sort_values(["fund_id", "as_of"])
        last = nav.groupby("fund_id").tail(1).set_index("fund_id").reindex(rf.index)
        rows = pd.DataFrame(
            {
                "fund_id": rf.index.astype(str),
                "start": rf["nav_as_of"].to_numpy(),
                "end": snap.at,
                "nav": rf["nav"].to_numpy(dtype=float),
                "paid_in_total": last["paid_in_total"].to_numpy(dtype=float),
                "distributed_total": last["distributed_total"].to_numpy(dtype=float),
                "net_flow": (rf["calls"] - rf["distributions"]).to_numpy(dtype=float),
            }
        )
        ok = rows["nav"].notna().to_numpy() & rows["start"].notna().to_numpy()
        if not ok.any():
            return out
        x = features(snap, rows[ok].reset_index(drop=True))
        pred = self._predict(x)
        nav0 = rows.loc[ok, "nav"].to_numpy(dtype=float)
        net = rows.loc[ok, "net_flow"].to_numpy(dtype=float)
        out.loc[rf.index[ok], POINT] = nav0 * np.exp(pred) + net
        return out
