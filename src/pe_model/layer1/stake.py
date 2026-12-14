"""From fund to stake: the stake's share of fund fair value, in
the stake's reporting currency at live rates, with the unfunded commitment it carries."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import pandas as pd

from pe_model.backtest.interface import POINT, QUANTILES
from pe_model.layer1.holdings.common import conv
from pe_model.store import Snapshot

VALUE_COLUMNS = [POINT, *QUANTILES.values()]


def stake_values(
    snap: Snapshot, fund_values: pd.DataFrame, stake_ids: Sequence[str] | None = None
) -> pd.DataFrame:
    """One row per stake: share, FX, values in reporting currency, unfunded, last NAV.

    The share is the stake's capital account over the fund NAV at the latest date both are
    known; otherwise commitment over fund size (recorded in `share_source`).
    """
    stakes = snap.latest("stakes").set_index("stake_id")
    if stake_ids is not None:
        stakes = stakes.reindex(list(stake_ids)).dropna(subset=["fund_id"])
    funds = snap.latest("funds").set_index("fund_id")
    nav = snap.latest("fund_nav")
    acc = snap.latest("stake_accounts")
    flows = snap.table("fund_cashflows")
    flows = flows[(flows["as_of"] <= snap.at) & (flows["flow_type"] == "capital_call")]
    rows = {}
    for sid, s in stakes.iterrows():
        fid = str(s["fund_id"])
        fund_ccy = str(funds["currency"].get(fid, s.get("currency")))
        reporting = str(s.get("reporting_currency") or fund_ccy)
        a = acc[acc["stake_id"] == sid].sort_values("as_of")
        n = nav[nav["fund_id"] == fid].sort_values("as_of")
        share, source = np.nan, "commitment"
        if len(a) and len(n):
            both = a.merge(n[["as_of", "nav", "known_at"]], on="as_of", suffixes=("", "_fund"))
            both = both[(both["nav_fund"] > 0) & both["nav"].notna()]
            if len(both):
                share, source = (
                    float(both["nav"].iloc[-1] / both["nav_fund"].iloc[-1]),
                    "capital_account",
                )
        size = funds["fund_size"].get(fid)
        if not np.isfinite(share) and size is not None and np.isfinite(size) and size > 0:
            share = float(s["commitment"]) / float(size)
        fx = conv(snap, fund_ccy, reporting, snap.at)
        row: dict[str, object] = {
            "fund_id": fid,
            "currency": reporting,
            "fund_currency": fund_ccy,
            "share": share,
            "share_source": source,
            "fx": fx,
        }
        fv = fund_values.loc[fid] if fid in fund_values.index else None
        for c in VALUE_COLUMNS:
            v = fv.get(c, np.nan) if fv is not None else np.nan
            row[c] = float(v) * share * fx if pd.notna(v) else np.nan
        row["tier"] = float(cast(Any, fv.get("tier", np.nan))) if fv is not None else np.nan
        if len(a):
            last = a.iloc[-1]
            called = flows[(flows["fund_id"] == fid) & (flows["as_of"] > last["as_of"])][
                "amount"
            ].sum()
            unfunded = (
                max(float(last["unfunded"]) - share * float(called), 0.0)
                if pd.notna(last["unfunded"])
                else np.nan
            )
            row.update(
                {
                    "nav_reported": float(last["nav"]) * fx if pd.notna(last["nav"]) else np.nan,
                    "nav_as_of": last["as_of"],
                    "nav_known_at": last["known_at"],
                }
            )
        else:
            unfunded = float(s["commitment"]) if pd.notna(s["commitment"]) else np.nan
            row.update({"nav_reported": np.nan, "nav_as_of": pd.NaT, "nav_known_at": pd.NaT})
        row["unfunded"] = unfunded * fx if np.isfinite(unfunded) else np.nan
        rows[sid] = row
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("stake_id")
