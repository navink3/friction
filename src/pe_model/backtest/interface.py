"""What every Layer 1 model offers the harness."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import pandas as pd

from pe_model.store import Snapshot

POINT = "point"
QUANTILES: dict[float, str] = {0.10: "p10", 0.25: "p25", 0.50: "p50", 0.75: "p75", 0.90: "p90"}


@runtime_checkable
class FundValuer(Protocol):
    """A fund-level fair-value model, scored by the harness and nothing else.

    `fit` sees only what was known at the fit time (and, for a rolling window, may ignore
    data before `window_start`). `value` returns one row per fund id, indexed by fund_id,
    with a `point` column (LP net value in fund currency) and optionally quantile columns
    named in QUANTILES. A fund the model cannot value gets NaN.
    """

    name: str

    def fit(self, snap: Snapshot, window_start: pd.Timestamp | None) -> None: ...

    def value(self, snap: Snapshot, fund_ids: Sequence[str]) -> pd.DataFrame: ...
