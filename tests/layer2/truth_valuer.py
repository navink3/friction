"""A test-only valuer that returns the planted true value, so Layer 2 can be judged on its
own, without Layer 1's errors."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from pe_model.backtest.interface import POINT
from pe_model.store import Snapshot


class TruthValuer:
    name = "truth"

    def __init__(self, fund_daily: pd.DataFrame) -> None:
        self.daily = {f: g.set_index("date")["lp_net"] for f, g in fund_daily.groupby("fund_id")}

    def fit(self, snap: Snapshot, window_start: pd.Timestamp | None) -> None:
        pass

    def value(self, snap: Snapshot, fund_ids: Sequence[str]) -> pd.DataFrame:
        day = snap.at.tz_convert(None).normalize()
        out = {}
        for f in fund_ids:
            s = self.daily.get(f)
            v = float(s.asof(day)) if s is not None and len(s) and day >= s.index[0] else np.nan
            out[f] = {POINT: v, "p10": v * 0.95, "p90": v * 1.05}
        return pd.DataFrame.from_dict(out, orient="index").rename_axis("fund_id")
