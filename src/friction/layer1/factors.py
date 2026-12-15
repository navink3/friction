"""Public factors as the model sees them: quarterly changes and moves since a date."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from friction import config
from friction.store import Snapshot


def _spec(name: str) -> dict[str, Any]:
    spec: dict[str, Any] = config.load("layer1")["factors"][name]
    return spec


def level_at(snap: Snapshot, factor: str, times: pd.DatetimeIndex | pd.Series) -> np.ndarray:
    """Factor level (index or rate) last observed at or before each time."""
    spec = _spec(factor)
    s = snap.series(spec["instrument_id"], spec["field"])
    if s.empty:
        return np.full(len(times), np.nan)
    pos = s.index.searchsorted(pd.DatetimeIndex(times), side="right") - 1
    vals = s.to_numpy()[np.maximum(pos, 0)].astype(float)
    return np.where(pos >= 0, vals, np.nan)


def move(snap: Snapshot, factor: str, start: pd.Series, end: pd.Timestamp) -> np.ndarray:
    """Factor move from each `start` to `end`: log return, or change in level."""
    kind = _spec(factor)["kind"]
    a = level_at(snap, factor, pd.DatetimeIndex(start))
    b = level_at(snap, factor, pd.DatetimeIndex([end]))[0]
    return np.log(b / a) if kind == "return" else b - a


def quarterly(snap: Snapshot, factor: str, quarter_ends: pd.DatetimeIndex) -> pd.Series:
    """Factor move over each quarter ending at `quarter_ends` (aligned to the input)."""
    kind = _spec(factor)["kind"]
    lv = level_at(snap, factor, quarter_ends)
    prev = np.concatenate([[np.nan], lv[:-1]])
    vals = np.log(lv / prev) if kind == "return" else lv - prev
    return pd.Series(vals, index=quarter_ends, name=factor)


def design(snap: Snapshot, strategy: str, quarter_ends: pd.DatetimeIndex) -> pd.DataFrame:
    """Factor columns with Dimson lags for one strategy, indexed by quarter end.

    Column names are `<factor>_l<lag>`.
    """
    spec: dict[str, list[int]] = config.load("layer1")["strategy_factors"][strategy]
    qe = pd.DatetimeIndex(sorted(set(quarter_ends)))
    cols = {}
    for factor, lags in spec.items():
        base = quarterly(snap, factor, qe)
        for lag in lags:
            cols[f"{factor}_l{lag}"] = base.shift(lag)
    return pd.DataFrame(cols, index=qe)


def strategy_factors(strategy: str) -> dict[str, list[int]]:
    spec: dict[str, list[int]] = config.load("layer1")["strategy_factors"][strategy]
    return spec
