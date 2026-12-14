"""Scoring a model's walk-forward estimates: accuracy and coverage metrics from the store alone.

The synthetic proof scores the same way (`prove.score`) but takes market volatility from the
planted truth; here it comes from the equity index in the store, as it must on real data.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from pe_model.backtest.metrics import (
    leakage_by_horizon,
    leakage_features,
    leakage_test,
    realised_leakage,
    stress_label,
    summary,
    with_errors,
)
from pe_model.store import PointInTimeStore

END_OF_TIME = pd.Timestamp("2200-01-01", tz="UTC")
MARKET = ("EQ-MKT", "total_return_index")
VOL_DAYS = 63


def market_vol(store: PointInTimeStore, at: pd.Timestamp | None = None) -> pd.Series:
    """Annualised volatility of daily equity-index returns over the last quarter, by date
    (naive, normalised), from what was known at `at` (default: everything)."""
    s = store.as_known(at if at is not None else END_OF_TIME).series(*MARKET)
    if s.empty:
        return pd.Series(dtype=float)
    r = pd.Series(np.log(s.astype(float).to_numpy()), index=s.index).diff()
    vol = r.rolling(VOL_DAYS).std() * np.sqrt(252)
    vol.index = pd.DatetimeIndex(vol.index).tz_convert(None).normalize()
    return vol[~vol.index.duplicated(keep="last")]


def vol_at(vol: pd.Series, times: pd.Series) -> np.ndarray:
    """Volatility standing at each time (last value on or before its date)."""
    if vol.empty:
        return np.full(len(times), np.nan)
    days = pd.DatetimeIndex(pd.to_datetime(times, utc=True)).tz_convert(None).normalize()
    return vol.reindex(days, method="ffill").to_numpy(dtype=float)


def score(store: PointInTimeStore, pred: pd.DataFrame, vol: pd.Series) -> dict[str, Any]:
    """Metrics for one model's estimates (needs fund_id, as_of, truth, point;
    strategy and tier for the group breakdowns)."""
    s = leakage_features(store, with_errors(pred))
    s["period"] = stress_label(s["as_of"])
    s["mkt_vol"] = vol_at(vol, s["as_of"])
    return {
        "summary": summary(s),
        "leakage": leakage_test(s),
        "horizons": leakage_by_horizon(s),
        "realised": realised_leakage(s),
        "scored": s,
    }
