"""Shared pieces of the holdings sub-models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from pe_model.store import Snapshot

YEAR_DAYS = 365.25


@dataclass
class HoldingValue:
    """One holding's value from one method: what every sub-model returns."""

    fund_id: str
    company_id: str
    method: str  # "mark_forward" or "independent"
    value: float  # fund's share, fund currency
    log_var: float  # variance of log value
    drivers: dict[str, float] = field(default_factory=dict)
    imputed: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


def years(a: pd.Timestamp, b: pd.Timestamp) -> float:
    return float((b - a).total_seconds() / 86400 / YEAR_DAYS)


def level(snap: Snapshot, instrument_id: str, field_name: str, at: pd.Timestamp) -> float:
    s = snap.series(instrument_id, field_name)
    if s.empty:
        return float("nan")
    v = s.asof(at)
    return float(v) if pd.notna(v) else float("nan")


def comparable_log_index(snap: Snapshot, set_id: str, times: list[pd.Timestamp]) -> np.ndarray:
    """Weighted log level of a comparable set at each time (equities by enterprise value,
    indices by total return). Only differences between times are meaningful."""
    members = snap.latest("comparable_members")
    members = members[members["comparable_set_id"] == set_id]
    if members.empty:
        return np.full(len(times), np.nan)
    kinds = snap.latest("instruments").set_index("instrument_id")["kind"]
    total = np.zeros(len(times))
    weight = 0.0
    for _, m in members.iterrows():
        iid = str(m["instrument_id"])
        field_name = "enterprise_value" if kinds.get(iid) == "equity" else "total_return_index"
        vals = np.array([level(snap, iid, field_name, t) for t in times])
        if np.any(~np.isfinite(vals)) or np.any(vals <= 0):
            continue
        w = float(m["weight"]) if pd.notna(m["weight"]) else 1.0
        total += w * np.log(vals)
        weight += w
    return total / weight if weight > 0 else np.full(len(times), np.nan)


def comparable_vol(snap: Snapshot, set_id: str, days: int = 252) -> float:
    """Annualised volatility of the comparable set's daily log index over the last year."""
    members = snap.latest("comparable_members")
    members = members[members["comparable_set_id"] == set_id]
    kinds = snap.latest("instruments").set_index("instrument_id")["kind"]
    rets = []
    for _, m in members.iterrows():
        iid = str(m["instrument_id"])
        field_name = "enterprise_value" if kinds.get(iid) == "equity" else "total_return_index"
        s = snap.series(iid, field_name)
        if len(s) > days:
            rets.append(np.diff(np.log(s.to_numpy()[-days - 1 :])))
    if not rets:
        return float("nan")
    index_ret = np.mean(rets, axis=0)
    return float(np.std(index_ret) * np.sqrt(252))


def usd_per(snap: Snapshot, ccy: str, at: pd.Timestamp) -> float:
    if ccy == "USD":
        return 1.0
    return level(snap, f"FX-{ccy}USD", "fx_rate", at)


def conv(snap: Snapshot, local: str, fund: str, at: pd.Timestamp) -> float:
    """Fund-currency units per one unit of local currency at `at`."""
    return usd_per(snap, local, at) / usd_per(snap, fund, at)


def merton_equity(ev: float, debt: float, sigma: float, horizon: float = 1.0) -> float:
    """Equity as a call on enterprise value struck at the debt: never zero while
    recovery is possible, and close to EV - debt when debt is small."""
    if debt <= 0:
        return ev
    if ev <= 0:
        return 0.0
    s = max(sigma, 1e-6) * np.sqrt(horizon)
    d1 = (np.log(ev / debt) + 0.5 * s * s) / s
    return float(ev * norm.cdf(d1) - debt * norm.cdf(d1 - s))


def survival_probability(ev: float, debt: float, sigma: float, horizon: float = 1.0) -> float:
    """Merton probability that enterprise value stays above the debt over `horizon`."""
    if debt <= 0:
        return 1.0
    if ev <= 0:
        return 0.0
    s = max(sigma, 1e-6) * np.sqrt(horizon)
    return float(norm.cdf((np.log(ev / debt) - 0.5 * s * s) / s))


def latest_by(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Most recent row (by as_of) per key."""
    if df.empty:
        return df
    return df.sort_values("as_of").groupby(keys, sort=False).tail(1)


def as_dict(row: pd.Series) -> dict[str, Any]:
    return {str(k): v for k, v in row.items()}
