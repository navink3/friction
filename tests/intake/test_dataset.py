"""The content hash ignores row order and storage format."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from pe_model.intake.dataset import is_synthetic, table_hash


def test_hash_ignores_row_order_and_parquet(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "a": ["x", None, "z"],
            "b": [1.0, float("nan"), 3.0],
            "t": pd.to_datetime(["2024-01-01", None, "2024-03-01"], utc=True),
        }
    )
    df.to_parquet(tmp_path / "t.parquet", index=False)
    back = pd.read_parquet(tmp_path / "t.parquet")
    assert table_hash(df) == table_hash(df.iloc[::-1]) == table_hash(back)
    assert table_hash(df) != table_hash(df.assign(b=[1.0, 2.0, 3.0]))


def test_what_counts_as_synthetic() -> None:
    assert is_synthetic({"profile": "small", "seed": 7})  # written by `pe-model synth`
    assert is_synthetic({"kind": "synthetic"})
    assert not is_synthetic({"kind": "real"})
    assert not is_synthetic({})
    assert not is_synthetic({"kind": "real", "profile": "x", "seed": 1})
