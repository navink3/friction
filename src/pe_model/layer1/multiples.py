"""Training data for the EV/revenue multiples ladder: listed
comparables and realised private deals, as known at the snapshot."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pe_model.store import Snapshot

BASE_FEATURES = ["growth", "margin", "log_revenue", "y10", "private"]
# Economics fixes the sign: higher growth and margin raise the multiple, higher rates lower it.
MONOTONE = {"growth": 1, "margin": 1, "log_revenue": 0, "y10": -1, "private": 0}


def _asof(s: pd.Series, times: pd.Series) -> np.ndarray:
    if s.empty:
        return np.full(len(times), np.nan)
    pos = s.index.searchsorted(pd.DatetimeIndex(times), side="right") - 1
    return np.where(pos >= 0, s.to_numpy()[np.maximum(pos, 0)], np.nan)


def training_table(snap: Snapshot) -> pd.DataFrame:
    rates = snap.series("RATE-UST10Y", "level")
    rows = []
    lf = snap.latest("listed_company_fundamentals")
    lf = lf[(lf["period_type"] == "ltm") & (lf["as_of"] <= snap.at)].sort_values("as_of")
    sectors = snap.latest("instruments").set_index("instrument_id")["sector"]
    for iid, g in lf.groupby("instrument_id"):
        ev = _asof(snap.series(str(iid), "enterprise_value"), g["as_of"])
        rows.append(
            pd.DataFrame(
                {
                    "group": str(iid),
                    "sector": sectors.get(iid),
                    "as_of": g["as_of"].to_numpy(),
                    "revenue": g["revenue"].to_numpy(),
                    "ebitda": g["ebitda"].to_numpy(),
                    "ev": ev,
                    "growth": g["revenue"].pct_change(4).to_numpy(),
                    "private": 0.0,
                }
            )
        )
    deals = snap.latest("private_deals")
    deals = deals[deals["as_of"] <= snap.at]
    if len(deals):
        rows.append(
            pd.DataFrame(
                {
                    "group": deals["company_id"].fillna(deals["deal_id"]).to_numpy(),
                    "sector": deals["sector"].to_numpy(),
                    "as_of": deals["as_of"].to_numpy(),
                    "revenue": deals["revenue"].to_numpy(),
                    "ebitda": deals["ebitda"].to_numpy(),
                    "ev": deals["enterprise_value"].to_numpy(),
                    "growth": deals["revenue_growth"].to_numpy(),
                    "private": 1.0,
                }
            )
        )
    if not rows:
        return pd.DataFrame()
    t = pd.concat(rows, ignore_index=True)
    t["as_of"] = pd.to_datetime(t["as_of"], utc=True)
    t["margin"] = t["ebitda"] / t["revenue"]
    t["log_revenue"] = np.log(t["revenue"])
    t["y10"] = _asof(rates, t["as_of"])
    t["period"] = t["as_of"].dt.year
    t["target"] = np.log(t["ev"] / t["revenue"])
    ok = (
        (t["revenue"] > 0)
        & (t["ev"] > 0)
        & np.isfinite(t[["target", "growth", "margin", "y10"]]).all(axis=1)
    )
    return t[ok].reset_index(drop=True)


def design(t: pd.DataFrame, sectors: list[str]) -> tuple[pd.DataFrame, list[str], list[int]]:
    """Numeric design: base features plus one-hot sectors; and the monotone signs."""
    x = t[BASE_FEATURES].copy()
    for s in sectors:
        x[f"sec_{s}"] = (t["sector"] == s).astype(float)
    numeric = list(x.columns)
    monotone = [MONOTONE.get(c, 0) for c in numeric]
    return pd.concat([x, t[["sector", "period"]]], axis=1), numeric, monotone
