"""The no-look-ahead test, reusable by every later step.

A computation is free of look-ahead at time `t` if changing anything that became known
after `t` cannot change what it returns at `t`. `assert_no_lookahead` checks exactly that:
it perturbs every row known after each `t` (numbers rescaled, text scrambled, extra future
rows added) and requires identical output.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import pandas as pd

from pe_model.contract.tables import TABLES
from pe_model.store.pit import LookAheadError, PointInTimeStore, Snapshot, utc

PROTECTED = {"as_of", "known_at"}


def perturb_after(
    tables: dict[str, pd.DataFrame], at: pd.Timestamp, seed: int = 0
) -> dict[str, pd.DataFrame]:
    """Copy of `tables` in which every row known after `at` is altered, and a duplicate of
    each altered row is appended (a fake restatement), also known after `at`."""
    rng = np.random.default_rng(seed)
    at = utc(at)
    out = {}
    for name, df in tables.items():
        late = df["known_at"] > at
        if not bool(late.any()):
            out[name] = df
            continue
        df = df.copy()
        for col in df.columns:
            if col in PROTECTED:
                continue
            s = df[col]
            idx = df.index[late]
            if pd.api.types.is_float_dtype(s):
                df.loc[idx, col] = s[idx] * rng.uniform(0.5, 1.5, len(idx)) + rng.normal(
                    0, 1, len(idx)
                )
            elif pd.api.types.is_integer_dtype(s):
                df.loc[idx, col] = s[idx] + 1
            elif pd.api.types.is_bool_dtype(s):
                df.loc[idx, col] = ~s[idx].fillna(False).astype(bool)
            elif s.dtype == object and col not in TABLES[name].key:
                df.loc[idx, col] = s[idx].map(lambda v: f"~{v}" if isinstance(v, str) else v)
        extra = df[late].copy()
        extra["known_at"] = extra["known_at"] + pd.Timedelta(seconds=1)
        out[name] = pd.concat([df, extra], ignore_index=True)
    return out


def _equal(a: Any, b: Any) -> bool:
    if isinstance(a, pd.DataFrame):
        try:
            pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))
            return True
        except AssertionError:
            return False
    if isinstance(a, pd.Series):
        return bool(a.equals(b))
    if isinstance(a, np.ndarray):
        return bool(np.array_equal(a, b, equal_nan=True))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float) and isinstance(b, float):
        return (np.isnan(a) and np.isnan(b)) or a == b
    return bool(a == b)


def assert_no_lookahead(
    fn: Callable[[Snapshot], Any],
    tables: dict[str, pd.DataFrame],
    times: Iterable[pd.Timestamp | str],
    seed: int = 0,
) -> None:
    """Raise LookAheadError if `fn`'s output at any of `times` depends on later data."""
    base = PointInTimeStore(tables, validate_tables=False)
    for i, t in enumerate(times):
        at = utc(t)
        expected = fn(base.as_known(at))
        changed = PointInTimeStore(perturb_after(tables, at, seed + i), validate_tables=False)
        got = fn(changed.as_known(at))
        if not _equal(expected, got):
            raise LookAheadError(f"output at {at} changed when only later data changed")
