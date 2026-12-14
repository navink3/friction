"""Fund-level truth events for real data.

Each reported NAV is an event: the model's estimate standing at the NAV's date is scored
when the NAV is known. The value it is scored against can be read three ways (D-28):

- `reported_nav`: the NAV as reported (the latest restatement), smoothed and late;
- `unsmoothed_nav`: that NAV moved by the gap between true and reported level that the
  fitted smoothing model implies (`layer1.corrected.level_gaps`, the reading the filter's
  catch-up uses);
- `unsmoothed_nav_manager`: the above, adjusted by the manager's marking effect, estimated
  from realised exits (the correction network's target, D-20).

The two unsmoothed truths are fitted once, on what was known when the fit is locked, and
never on the window they score beyond that. `truth_known_at` is when the NAV first arrived.
Exits, the cleanest truth, are holding-level and are scored separately (`run.holdings`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pe_model import config
from pe_model.layer1 import unsmooth as U
from pe_model.layer1.corrected import level_gaps
from pe_model.layer1.holdings.bottom_up import BottomUp
from pe_model.layer1.returns import reported_returns
from pe_model.store import PointInTimeStore, Snapshot

END_OF_TIME = pd.Timestamp("2200-01-01", tz="UTC")
TRUTHS = ["reported_nav", "unsmoothed_nav", "unsmoothed_nav_manager"]


def nav_truth_events(store: PointInTimeStore) -> pd.DataFrame:
    """One event per fund and NAV date: the latest reported value, when it first arrived,
    the fund's strategy and commitments."""
    everything = store.as_known(END_OF_TIME)
    nav = everything.table("fund_nav").sort_values("known_at")
    first = nav.groupby(["fund_id", "as_of"])["known_at"].min().rename("truth_known_at")
    latest = nav.groupby(["fund_id", "as_of"]).tail(1).set_index(["fund_id", "as_of"])
    funds = everything.latest("funds").set_index("fund_id")
    ev = latest[["nav", "total_commitments"]].join(first).reset_index()
    return pd.DataFrame(
        {
            "fund_id": ev["fund_id"].astype(str),
            "as_of": ev["as_of"],
            "truth": ev["nav"].astype(float),
            "reported_nav": ev["nav"].astype(float),
            "commitments": ev["total_commitments"].astype(float),
            "strategy": ev["fund_id"].map(funds["strategy"]).astype(str),
            "truth_known_at": ev["truth_known_at"],
        }
    )


def add_unsmoothed(events: pd.DataFrame, snap: Snapshot) -> pd.DataFrame:
    """Add `unsmoothed_nav` and `unsmoothed_nav_manager` to `events`, fitted at `snap`.
    Where the smoothing model gives no gap (a fund's first NAV), the reported NAV stands."""
    funds = snap.latest("funds").set_index("fund_id")
    cfg = config.load("layer1")["unsmoothing"]
    smoothing = U.fit_by_strategy(
        reported_returns(snap), funds["strategy"], cfg["kind"], cfg["min_obs_per_strategy"]
    )
    keys = pd.MultiIndex.from_frame(events[["fund_id", "as_of"]])
    gaps = level_gaps(snap, smoothing, funds["strategy"]).reindex(keys).fillna(0.0)
    bottom = BottomUp(independent=False)  # marking effects only; no revaluation ladders
    bottom.fit(snap, None)
    effect = np.array(
        [
            bottom.effect(str(funds.at[f, "manager_id"]), str(funds.at[f, "strategy"]))
            if f in funds.index
            else 0.0
            for f in events["fund_id"]
        ],
        dtype=float,
    )
    out = events.copy()
    out["unsmoothed_nav"] = out["reported_nav"] * np.exp(gaps.to_numpy())
    out["unsmoothed_nav_manager"] = out["unsmoothed_nav"] * np.exp(effect)
    return out


def with_truth(events: pd.DataFrame, truth: str) -> pd.DataFrame:
    """`events` scored against one of TRUTHS (sets the `truth` column)."""
    if truth not in TRUTHS:
        raise ValueError(f"unknown truth {truth!r}; one of {TRUTHS}")
    return events.assign(truth=events[truth])


def selection_truth() -> str:
    name: str = config.load("run")["selection_truth"]
    return name
