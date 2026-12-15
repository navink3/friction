"""A dataset folder: `tables/<name>.parquet`, `manifest.json`, and its content hash.

The hash is taken over table contents, not file bytes, so the same data written by another
library version keeps its hash. `fit` records it with every run.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from friction.contract.tables import TABLES


def table_hash(df: pd.DataFrame) -> str:
    """Content hash of a table, independent of row order and file format."""
    if df.empty:
        return hashlib.sha256(",".join(df.columns).encode()).hexdigest()
    cols = sorted(df.columns)
    # Same text for a missing value whatever the dtype (None, NaN, NA, NaT), so a table
    # hashes the same in memory and read back from parquet.
    values = df[cols].astype(object)
    ordered = values.where(values.notna(), "<missing>").astype(str)
    rows = pd.util.hash_pandas_object(ordered, index=False).sort_values().to_numpy()
    h = hashlib.sha256(",".join(ordered.columns).encode())
    h.update(rows.tobytes())
    return h.hexdigest()


def read_tables(path: Path | str) -> dict[str, pd.DataFrame]:
    """Every contract table present in `<path>/tables/` (not validated), with text columns
    as Python strings (None when missing), as the models were written and proved with.

    pandas 3 reads parquet text as Arrow-backed strings, and some frozen code breaks on them
    (`Series.map` of a label to a number keeps the string type: F-21)."""
    base = Path(path) / "tables"
    out = {}
    for name in TABLES:
        p = base / f"{name}.parquet"
        if p.exists():
            out[name] = _plain_text(pd.read_parquet(p))
    return out


def _plain_text(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in df.columns:
        if isinstance(df[c].dtype, pd.StringDtype) or pd.api.types.is_string_dtype(df[c].dtype):
            values = df[c].astype(object)
            df[c] = values.where(df[c].notna(), None)
    return df


def data_hash(tables: dict[str, pd.DataFrame]) -> str:
    h = hashlib.sha256()
    for name in sorted(tables):
        h.update(f"{name}:{table_hash(tables[name])}\n".encode())
    return h.hexdigest()


def read_manifest(path: Path | str) -> dict[str, Any]:
    p = Path(path) / "manifest.json"
    manifest: dict[str, Any] = json.loads(p.read_text()) if p.exists() else {}
    return manifest


def is_synthetic(manifest: dict[str, Any]) -> bool:
    """Generated data: written by `friction synth` (profile and seed) or ingested through
    mappings that all declare `kind: synthetic`. Anything else is treated as real."""
    if manifest.get("kind") == "synthetic":
        return True
    return "profile" in manifest and "seed" in manifest and "kind" not in manifest
