"""The point-in-time store.

The only way model code reads data. `store.as_known(at)` returns a snapshot that can see a
row only if its `known_at` is at or before `at`. `at` is a moment with a time of day, not a
date: a NAV received at 14:00 is invisible at 13:59.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from pe_model.contract import empty, validate
from pe_model.contract.tables import TABLES


class LookAheadError(RuntimeError):
    """Raised when data known after the valuation time reaches a computation."""


def utc(at: pd.Timestamp | str) -> pd.Timestamp:
    ts = pd.Timestamp(at)
    if ts.tzinfo is None:
        raise ValueError(f"valuation time must carry a time zone: {at!r}")
    return ts.tz_convert("UTC")


class PointInTimeStore:
    """All contract tables, ordered by knowledge time."""

    def __init__(self, tables: dict[str, pd.DataFrame], validate_tables: bool = True) -> None:
        unknown = set(tables) - set(TABLES)
        if unknown:
            raise ValueError(f"tables not in the contract: {sorted(unknown)}")
        self._tables: dict[str, pd.DataFrame] = {}
        self._known: dict[str, pd.DatetimeIndex] = {}
        for name in TABLES:
            df = tables.get(name)
            if df is None:
                df = empty(name)
            elif validate_tables:
                df = validate(name, df)
            df = df.sort_values("known_at", kind="stable").reset_index(drop=True)
            self._tables[name] = df
            self._known[name] = pd.DatetimeIndex(df["known_at"])
        self._series_index: dict[tuple[str, str], pd.DataFrame] | None = None

    @classmethod
    def from_dir(cls, path: Path | str) -> PointInTimeStore:
        """Read `<path>/tables/<name>.parquet` for every contract table present."""
        base = Path(path) / "tables"
        tables = {
            name: pd.read_parquet(base / f"{name}.parquet")
            for name in TABLES
            if (base / f"{name}.parquet").exists()
        }
        return cls(tables)

    def as_known(self, at: pd.Timestamp | str) -> Snapshot:
        return Snapshot(self, utc(at))

    # internal ----------------------------------------------------------------

    def _visible(self, name: str, at: pd.Timestamp) -> pd.DataFrame:
        k = int(self._known[name].searchsorted(at, side="right"))
        return self._tables[name].iloc[:k]

    def _series(self) -> dict[tuple[str, str], pd.DataFrame]:
        if self._series_index is None:
            ms = self._tables["market_series"]
            self._series_index = {
                (str(iid), str(field)): g.reset_index(drop=True)
                for (iid, field), g in ms.groupby(["instrument_id", "field"], sort=False)
            }
        return self._series_index


class Snapshot:
    """What was known at one moment. Every accessor returns only rows known by `at`."""

    def __init__(self, store: PointInTimeStore, at: pd.Timestamp) -> None:
        self._store = store
        self.at = at

    def table(self, name: str) -> pd.DataFrame:
        """Every row of `name` known by `at`, restatements included."""
        if name not in TABLES:
            raise KeyError(name)
        return self._store._visible(name, self.at)

    def latest(self, name: str) -> pd.DataFrame:
        """One row per key: the most recent restatement known by `at`."""
        key = [k for k in TABLES[name].key if k != "known_at"]
        return self.table(name).drop_duplicates(subset=key, keep="last")

    def series(self, instrument_id: str, field: str) -> pd.Series:
        """A public series as known at `at`: latest value per observation time."""
        g = self._store._series().get((instrument_id, field))
        if g is None:
            return pd.Series(dtype=float, name=f"{instrument_id}.{field}")
        k = int(pd.DatetimeIndex(g["known_at"]).searchsorted(self.at, side="right"))
        seen = g.iloc[:k].drop_duplicates(subset=["as_of"], keep="last").sort_values("as_of")
        out = pd.Series(seen["value"].to_numpy(), index=pd.DatetimeIndex(seen["as_of"]))
        out.name = f"{instrument_id}.{field}"
        return out

    def earlier(self, at: pd.Timestamp) -> Snapshot:
        """The snapshot at an earlier moment (never a later one)."""
        at = utc(at)
        if at > self.at:
            raise LookAheadError(f"cannot see {at} from {self.at}")
        return Snapshot(self._store, at)

    def check(self, df: pd.DataFrame) -> pd.DataFrame:
        """Raise if any row of `df` was known after `at`; return `df` unchanged otherwise."""
        if "known_at" in df.columns and len(df):
            late = df["known_at"] > self.at
            if bool(late.any()):
                first = df.loc[late, "known_at"].min()
                raise LookAheadError(
                    f"{int(late.sum())} row(s) known after {self.at} (first known at {first})"
                )
        return df
