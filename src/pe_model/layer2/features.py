"""Required-return features.

One function builds them for a stake at a moment, used both for training labels (at each
trade date) and for pricing (now), so the two can never drift apart.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd

from pe_model.layer2.regime import stress_probability
from pe_model.store import Snapshot

STRATEGIES = ["buyout", "growth", "venture", "private_credit", "real_estate", "infrastructure"]

# The required return may only rise with duration, unfunded share, staleness and
# market stress. +1 = may only raise the required return.
SIGNS: dict[str, int] = {
    "remaining_life": 1,
    "unfunded_share": 1,
    "staleness_days": 1,
    "fv_log_sd": 1,
    "hy": 1,
    "vix": 1,
    "drawdown_1y": 1,
    "listed_discount": 1,
    "regime_stress": 1,
}
NUMERIC = [
    "age",
    "remaining_life",
    "log_size",
    "dpi",
    "tvpi",
    "rvpi",
    "borrowing_share",
    "unfunded_share",
    "transfer_consent",
    "staleness_days",
    "fv_log_sd",
    "y10",
    "hy",
    "vix",
    "drawdown_1y",
    "listed_discount",
    "regime_stress",
]


def _level(snap: Snapshot, iid: str, field: str) -> float:
    s = snap.series(iid, field)
    return float(s.iloc[-1]) if len(s) else float("nan")


def market_features(snap: Snapshot) -> dict[str, float]:
    mkt = snap.series("EQ-MKT", "total_return_index")
    if len(mkt) > 252:
        window = mkt.iloc[-253:].to_numpy()
        drawdown = float(1.0 - window[-1] / window.max())
    else:
        drawdown = float("nan")
    return {
        "y10": _level(snap, "RATE-UST10Y", "level"),
        "hy": _level(snap, "SPRD-HY", "level"),
        "vix": _level(snap, "VOL-VIX", "level"),
        "drawdown_1y": drawdown,
        "listed_discount": listed_discount(snap),
        "regime_stress": stress_probability(snap),
    }


def listed_discount(snap: Snapshot) -> float:
    """Average discount of listed private-equity vehicles to their latest published NAV."""
    navs = snap.latest("listed_vehicle_navs")
    if navs.empty:
        return float("nan")
    navs = navs.sort_values("as_of").groupby("instrument_id").tail(1)
    out = []
    for _, n in navs.iterrows():
        px = snap.series(str(n["instrument_id"]), "price")
        if len(px) and n["nav_per_share"] > 0:
            out.append(1.0 - float(px.iloc[-1]) / float(n["nav_per_share"]))
    return float(np.mean(out)) if out else float("nan")


def stake_features(
    snap: Snapshot,
    fund_id: str,
    fv: float,
    unfunded: float,
    fv_log_sd: float,
    life: float,
    market: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Features of one stake in `fund_id`, worth `fv` with `unfunded` outstanding."""
    funds = snap.latest("funds").set_index("fund_id")
    f: dict[Any, Any] = funds.loc[fund_id].to_dict() if fund_id in funds.index else {}
    first = f.get("first_close")
    age = (
        float((snap.at - pd.Timestamp(first)).days / 365.25)
        if first is not None and pd.notna(first)
        else np.nan
    )
    nav = snap.latest("fund_nav")
    nav = nav[nav["fund_id"] == fund_id].sort_values("as_of")
    last: dict[Any, Any] = nav.iloc[-1].to_dict() if len(nav) else {}
    paid = float(last.get("paid_in_total") or np.nan)
    dist = float(last["distributed_total"]) if last.get("distributed_total") is not None else np.nan
    navv = float(last["nav"]) if last.get("nav") is not None else np.nan
    terms = snap.latest("fund_terms")
    terms = terms[terms["fund_id"] == fund_id]
    consent = terms["transfer_consent_required"].dropna()
    row: dict[str, Any] = {
        "strategy": f.get("strategy"),
        "vintage": f.get("vintage_year"),
        "age": age,
        "remaining_life": max(life - age, 0.0) if np.isfinite(age) else np.nan,
        "log_size": float(np.log(f["fund_size"])) if f.get("fund_size") else np.nan,
        "dpi": dist / paid if paid and np.isfinite(paid) and paid > 0 else np.nan,
        "tvpi": (dist + navv) / paid if paid and np.isfinite(paid) and paid > 0 else np.nan,
        "rvpi": navv / paid if paid and np.isfinite(paid) and paid > 0 else np.nan,
        "borrowing_share": (
            (
                float(last.get("subscription_line_balance") or 0.0)
                + float(last.get("nav_facility_balance") or 0.0)
            )
            / navv
            if navv and np.isfinite(navv) and navv > 0
            else np.nan
        ),
        "unfunded_share": min(unfunded / fv, 5.0) if fv > 0 and np.isfinite(unfunded) else np.nan,
        "transfer_consent": float(bool(consent.iloc[-1])) if len(consent) else np.nan,
        "staleness_days": float((snap.at - pd.Timestamp(last["as_of"])).days) if last else np.nan,
        "fv_log_sd": fv_log_sd,
    }
    row.update(market if market is not None else market_features(snap))
    return row


def design(
    rows: pd.DataFrame, medians: dict[str, float] | None = None
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Numeric design: median-imputed features with missing flags, plus strategy dummies.

    Median imputation with a missing-value flag; the medians come from the
    training rows and are reused unchanged when pricing.
    """
    x = pd.DataFrame(index=rows.index)
    meds = dict(medians or {})
    for c in NUMERIC:
        v = (
            pd.to_numeric(rows[c], errors="coerce")
            if c in rows
            else pd.Series(np.nan, index=rows.index)
        )
        if c not in meds:
            meds[c] = float(cast(Any, v.median())) if v.notna().any() else 0.0
        x[f"{c}_missing"] = v.isna().astype(float)
        x[c] = v.fillna(meds[c])
    for s in STRATEGIES:
        x[f"is_{s}"] = (rows["strategy"] == s).astype(float)
    return x, meds


def monotone(columns: list[str]) -> list[int]:
    return [SIGNS.get(c, 0) for c in columns]
