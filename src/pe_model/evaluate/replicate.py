"""A replicating portfolio of listed cash-flow strips (D-42): an
independent cross-check on fund value, after Gupta and Van Nieuwerburgh.

A fund's future cash flows are matched by two kinds of listed claim, and the fund is worth
what those claims cost today. It never reads a reported NAV or a manager's mark, which is
what makes it independent of everything else in the model.

**The strips.** For a fund of a strategy, per unit of commitment and per year of fund age:

- a *bond strip* pays 1 in that year, whatever happens. It costs the discount factor of
  the government curve for the time left.
- a *gain strip* pays the gross return of the strategy's public index from the fund's
  inception to that year. A total-return index is the value of a reinvested holding, so
  the strip costs the index's gross return from inception to today, with no discounting.

**Exposures.** For each strategy and age-year, the distributions paid in that year by
every fund that has completed it, per unit of commitment, are regressed on 1 and on the
index's gross return to the middle of that year, with both coefficients held at zero or
above (non-negative least squares): `bond` and `gain`. Capital calls take the mean share
of commitment called in that year. An age-year completed by fewer than `min_funds` funds
of the strategy takes the estimate pooled over every strategy (marked `pooled`), if that
many funds of any strategy completed it. The pattern ends at the first age-year with no
estimate (its *horizon*): later cash flows are left out, which understates value by
whatever funds still pay after it. A strategy whose horizon is under `min_horizon_years`
is not valued at all, nor is a fund older than its strategy's horizon.

**Value** of a fund of age `a`, commitment `K`, with index return `G` since inception:

    K x sum over the years left of [bond x discount factor + gain x G]  -  PV of calls,

where the calls left follow the strategy's pattern, scaled to the fund's reported unfunded
commitment when it is known, and are discounted on the government curve. The current
age-year counts for its remaining fraction.

This is a simplification of the paper, which prices dividend and capital-gain strips of
several listed factors with an estimated asset-pricing model; here there is one index per
strategy and the curve is the government yields in `ml.replication.curve`. It is a
cross-check only: scored by the harness beside the emitted model and B2, never adopted,
and it feeds no valuation.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from pe_model import config
from pe_model.backtest.baselines import rollforward, strategy_index_series
from pe_model.backtest.interface import POINT
from pe_model.evaluate.benchmark import _at
from pe_model.store import Snapshot

YEAR = pd.Timedelta(days=365.25)
COLUMNS = ["bond", "gain", "calls", "funds", "source"]


def _cfg() -> dict[str, Any]:
    cfg: dict[str, Any] = config.load("ml")["replication"]
    return cfg


def inception(snap: Snapshot) -> pd.Series:
    """Each fund's start: its first close, else its first cash flow, else 1 January of its
    vintage year."""
    funds = snap.latest("funds").set_index("fund_id")
    first = pd.to_datetime(funds["first_close"], utc=True, errors="coerce")
    flows = snap.latest("fund_cashflows")
    flows = flows[flows["as_of"] <= snap.at]
    first_flow = pd.to_datetime(flows.groupby("fund_id")["as_of"].min(), utc=True)
    vintage = pd.to_datetime(
        funds["vintage_year"].astype("Int64").astype(str) + "-01-01", utc=True, errors="coerce"
    )
    return first.fillna(first_flow.reindex(funds.index)).fillna(vintage)


def fund_years(snap: Snapshot) -> pd.DataFrame:
    """One row per fund and completed age-year: distributions and calls per unit of
    commitment, and the index's gross return from inception to the middle of the year."""
    cfg = _cfg()
    funds = snap.latest("funds").set_index("fund_id")
    size = pd.to_numeric(funds["fund_size"], errors="coerce").astype(float)
    start = inception(snap)
    done = np.floor((snap.at - start).dt.total_seconds() / YEAR.total_seconds())
    ok = (size > 0) & start.notna() & (done >= 1)
    columns = ["fund_id", "strategy", "age_year", "distributions", "calls", "gain"]
    if not ok.any():
        return pd.DataFrame(columns=columns)
    grid = pd.DataFrame(
        [
            (fid, y)
            for fid, n in done[ok].items()
            for y in range(1, int(min(n, cfg["max_age_years"])) + 1)
        ],
        columns=["fund_id", "age_year"],
    )
    flows = snap.latest("fund_cashflows")
    flows = flows[(flows["as_of"] <= snap.at) & flows["fund_id"].isin(grid["fund_id"])]
    since = pd.to_datetime(flows["as_of"], utc=True) - flows["fund_id"].map(start)
    age = since.dt.total_seconds() / YEAR.total_seconds()
    flows = flows.assign(age_year=np.maximum(np.ceil(age.astype(float)), 1.0).astype(int))
    for col, kind in (("distributions", "distribution"), ("calls", "capital_call")):
        paid = flows[flows["flow_type"] == kind].groupby(["fund_id", "age_year"])["amount"].sum()
        key = pd.MultiIndex.from_frame(grid[["fund_id", "age_year"]])
        grid[col] = paid.reindex(key).fillna(0.0).to_numpy(dtype=float) / grid["fund_id"].map(size)
    grid["strategy"] = grid["fund_id"].map(funds["strategy"]).astype(str)
    t0 = grid["fund_id"].map(start)
    mid = t0 + (grid["age_year"] - 0.5) * YEAR
    grid["gain"] = np.nan
    for s in grid["strategy"].unique():
        m = (grid["strategy"] == s).to_numpy()
        index = strategy_index_series(snap, s)
        with np.errstate(divide="ignore", invalid="ignore"):
            grid.loc[m, "gain"] = _at(index, mid[m]) / _at(index, t0[m])
    return grid[columns]


def _estimate(h: pd.DataFrame) -> tuple[float, float, float, int]:
    design = np.column_stack([np.ones(len(h)), h["gain"].to_numpy(dtype=float)])
    (bond, gain), _ = nnls(design, h["distributions"].to_numpy(dtype=float))
    return float(bond), float(gain), float(h["calls"].mean()), len(h)


def _by_year(frame: pd.DataFrame) -> list[tuple[Any, pd.DataFrame]]:
    return list(frame.groupby("age_year"))


def fit_exposures(snap: Snapshot) -> dict[str, pd.DataFrame]:
    """Per strategy: for each age-year up to the horizon, the bond and gain strips its
    distributions load on, the mean share of commitment called, the funds behind the
    estimate and whether it is the strategy's own or the pooled one."""
    cfg = _cfg()
    least = int(cfg["min_funds"])
    fy = fund_years(snap)
    fy = fy[np.isfinite(fy["gain"].astype(float))] if len(fy) else fy
    pooled = {int(y): _estimate(h) for y, h in _by_year(fy) if len(h) >= least}
    out: dict[str, pd.DataFrame] = {}
    for s, g in fy.groupby("strategy"):
        own = {int(y): _estimate(h) for y, h in _by_year(g) if len(h) >= least}
        rows = []
        for y in range(1, int(cfg["max_age_years"]) + 1):
            if y in own:
                rows.append((y, *own[y], "strategy"))
            elif y in pooled:
                rows.append((y, *pooled[y], "pooled"))
            else:
                break  # the horizon: no estimate for this age-year
        if len(rows) >= int(cfg["min_horizon_years"]):
            out[str(s)] = pd.DataFrame(rows, columns=["age_year", *COLUMNS]).set_index("age_year")
    return out


def discount(snap: Snapshot) -> Callable[[np.ndarray], np.ndarray]:
    """Discount factors from the government yields in `curve`, interpolated by tenor and
    flat beyond the ends; one yield is a flat curve."""
    instruments = snap.latest("instruments").set_index("instrument_id")
    points = []
    for iid in _cfg()["curve"]:
        s = snap.series(str(iid), "level")
        if s.empty or iid not in instruments.index:
            continue
        tenor = instruments.loc[iid].get("tenor_years")
        points.append((float(tenor) if pd.notna(tenor) else 10.0, float(s.iloc[-1])))
    if not points:
        raise ValueError("no government yield known for the replicating portfolio")
    points.sort()
    tenors, yields = np.array([p[0] for p in points]), np.array([p[1] for p in points])

    def factor(years: np.ndarray) -> np.ndarray:
        t = np.maximum(np.asarray(years, dtype=float), 0.0)
        return np.asarray((1.0 + np.interp(t, tenors, yields)) ** -t)

    return factor


def strip_value(
    exposures: pd.DataFrame,
    age: float,
    gain_now: float,
    commitment: float,
    unfunded: float,
    factor: Callable[[np.ndarray], np.ndarray],
) -> float:
    """The strips a fund of this age still holds, at today's prices, less its calls. NaN
    for a fund older than the pattern's horizon: it has no strips left to price."""
    years = exposures.index.to_numpy(dtype=float)
    if age >= years.max():
        return float("nan")
    weight = np.clip(years - age, 0.0, 1.0)  # the current age-year counts for what is left
    # Time to the middle of what is left of each year.
    wait = np.where(years - age < 1.0, weight / 2.0, years - 0.5 - age)
    z = factor(wait)
    bond, gain = exposures["bond"].to_numpy(float), exposures["gain"].to_numpy(float)
    distributions = commitment * weight * (bond * z + gain * gain_now)
    pattern = commitment * weight * exposures["calls"].to_numpy(dtype=float)
    if np.isfinite(unfunded):
        total = float(pattern.sum())
        pattern = pattern * (max(unfunded, 0.0) / total) if total > 0 else pattern * 0.0
    return float(max(distributions.sum() - (pattern * z).sum(), 0.0))


class Replication:
    """A `FundValuer` (backtest/interface.py), scored by `walk_forward` like B2."""

    name = "replication"

    def __init__(self) -> None:
        self.exposures: dict[str, pd.DataFrame] = {}

    def fit(self, snap: Snapshot, window_start: pd.Timestamp | None) -> None:
        self.exposures = fit_exposures(snap)

    def value(self, snap: Snapshot, fund_ids: Sequence[str]) -> pd.DataFrame:
        rf = rollforward(snap, fund_ids)
        out = pd.DataFrame({POINT: np.nan}, index=rf.index)
        if not self.exposures:
            return out
        funds = snap.latest("funds").set_index("fund_id")
        start = inception(snap)
        nav = snap.latest("fund_nav").sort_values(["fund_id", "as_of"])
        unfunded = nav.groupby("fund_id")["unfunded_total"].last()
        factor = discount(snap)
        now = pd.Series([snap.at])
        sizes = pd.to_numeric(funds["fund_size"], errors="coerce").astype(float)
        for fid in rf.index:
            if fid not in funds.index:
                continue
            strategy = str(funds.at[fid, "strategy"])
            size = float(sizes[fid])
            t0 = start.get(fid)
            if strategy not in self.exposures or pd.isna(t0) or not size > 0:
                continue
            index = strategy_index_series(snap, strategy)
            base = float(_at(index, pd.Series([t0]))[0])
            gain_now = float(_at(index, now)[0]) / base if base > 0 else np.nan
            if not np.isfinite(gain_now):
                continue
            u = unfunded.get(fid, np.nan)
            out.at[fid, POINT] = strip_value(
                self.exposures[strategy],
                float((snap.at - t0) / YEAR),
                gain_now,
                size,
                float(u) if pd.notna(u) else float("nan"),
                factor,
            )
        return out
