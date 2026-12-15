"""Quarterly returns of reported NAVs, net of cash flows."""

from __future__ import annotations

import numpy as np
import pandas as pd

from friction import config
from friction.store import Snapshot

MAX_GAP = pd.Timedelta(days=100)  # consecutive NAVs further apart are not one quarter


def reported_returns(snap: Snapshot) -> pd.DataFrame:
    """One row per fund and reported quarter: the NAV return over the quarter.

    r = (NAV_t + distributions - calls) / NAV_{t-1} - 1, with cash flows whose value date
    falls in (t-1, t]. Quarters with a gap, or a starting NAV too small for a meaningful
    percentage, are dropped.
    """
    rf = config.load("baselines")["rollforward"]
    floor = config.load("thresholds")["scoring"]["min_truth_share_of_commitments"]
    nav = snap.latest("fund_nav").sort_values(["fund_id", "as_of"])
    nav = nav[["fund_id", "as_of", "nav", "total_commitments"]].copy()
    nav["prev_as_of"] = nav.groupby("fund_id")["as_of"].shift()
    nav["prev_nav"] = nav.groupby("fund_id")["nav"].shift()
    nav = nav.dropna(subset=["prev_as_of"])

    flows = snap.table("fund_cashflows")
    flows = flows[flows["as_of"] <= snap.at]
    sign = pd.Series(0.0, index=flows.index)
    sign[flows["flow_type"].isin(rf["add"])] = 1.0
    sign[flows["flow_type"].isin(rf["subtract"])] = -1.0
    flows = flows.assign(net=flows["amount"] * sign)[["fund_id", "as_of", "net"]]

    merged = nav.merge(flows, on="fund_id", how="left", suffixes=("", "_flow"))
    inside = (merged["as_of_flow"] > merged["prev_as_of"]) & (
        merged["as_of_flow"] <= merged["as_of"]
    )
    merged["net"] = merged["net"].where(inside, 0.0).fillna(0.0)
    keys = ["fund_id", "as_of"]
    net = merged.groupby(keys, sort=False)["net"].sum()
    out = nav.set_index(keys).join(net).reset_index()
    out["ret"] = (out["nav"] - out["net"]) / out["prev_nav"] - 1.0
    ok = (out["as_of"] - out["prev_as_of"] <= MAX_GAP) & (out["prev_nav"] > 0)
    ok &= out["prev_nav"] >= floor * out["total_commitments"].fillna(0.0)
    out = out[ok & np.isfinite(out["ret"])]
    return out[["fund_id", "as_of", "prev_as_of", "nav", "prev_nav", "net", "ret"]].reset_index(
        drop=True
    )
