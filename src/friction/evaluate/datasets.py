"""The time windows and the training tables the evaluation scores models on.

The windows come from the fund NAV events, exactly as the walk-forward splits them
(`backtest.splits.segments`): training, then validation, then the test window, with one
embargo quarter after each boundary. A row of any other table (a company-period, a trade,
an exit) takes the window its date falls in, so every model is judged on the same
calendar. Nothing here reads a row known after the lock.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from friction import config
from friction.backtest.splits import segments
from friction.layer1.holdings.independent import re_design, re_training_table
from friction.layer1.multiples import design, training_table
from friction.run.truths import nav_truth_events
from friction.store import PointInTimeStore, Snapshot

QUARTER = pd.DateOffset(months=3)


@dataclass(frozen=True)
class Windows:
    validation_start: pd.Timestamp  # first quarter after training (its embargo quarter)
    test_start: pd.Timestamp  # first quarter after validation (its embargo quarter)
    lock: pd.Timestamp  # first quarter of the test window proper; nothing later is seen

    def label(self, times: pd.Series) -> pd.Series:
        """train, embargo, validation or test, for any dates."""
        t = pd.to_datetime(times, utc=True)
        embargo = int(config.load("backtest")["splits"]["embargo_quarters"])
        val_from = self.validation_start + embargo * QUARTER
        out = np.select(
            [t < self.validation_start, t < val_from, t < self.test_start, t < self.lock],
            ["train", "embargo", "validation", "embargo"],
            default="test",
        )
        return pd.Series(out, index=times.index, name="segment")


def windows(store: PointInTimeStore) -> Windows:
    events = nav_truth_events(store)
    seg = segments(events["as_of"])
    q = pd.PeriodIndex(pd.DatetimeIndex(events["as_of"]).tz_convert(None), freq="Q")
    labels = pd.DataFrame({"q": q, "seg": seg.to_numpy()}).drop_duplicates().sort_values("q")
    after_train = labels.loc[labels["seg"] != "train", "q"]
    validation = labels.loc[labels["seg"] == "validation", "q"]
    test = labels.loc[labels["seg"] == "test", "q"]
    if after_train.empty or validation.empty or test.empty:
        raise ValueError("too little history for validation and test windows")
    # The test block starts with its own embargo quarter, right after the last validation one.
    test_block = labels.loc[labels["q"] > validation.max(), "q"]

    def start(p: pd.Period) -> pd.Timestamp:
        return pd.Timestamp(p.start_time).tz_localize("UTC")

    return Windows(start(after_train.min()), start(test_block.min()), start(test.min()))


@dataclass
class LadderData:
    """One cross-sectional training table, ready for the model ladder."""

    name: str
    x: pd.DataFrame  # numeric columns plus the median rule's keys
    y: np.ndarray
    groups: pd.Series  # the entity no fold may split (company)
    numeric: list[str]
    median_keys: list[str]
    monotone: list[int]
    as_of: pd.Series

    def subset(self, mask: np.ndarray | pd.Series) -> LadderData:
        m = np.asarray(mask, dtype=bool)
        return LadderData(
            self.name,
            self.x[m].reset_index(drop=True),
            self.y[m],
            self.groups[m].reset_index(drop=True),
            self.numeric,
            self.median_keys,
            self.monotone,
            self.as_of[m].reset_index(drop=True),
        )


def ladder_datasets(snap: Snapshot) -> dict[str, LadderData]:
    """The multiples and cap-rate tables the frozen ladders fit on, as known at `snap`,
    each only if it has the rows the frozen cut-off requires."""
    min_rows = int(config.load("layer1")["independent"]["min_rows"])
    out: dict[str, LadderData] = {}
    t = training_table(snap)
    if len(t) >= min_rows:
        x, numeric, mono = design(t, sorted(t["sector"].dropna().unique()))
        out["multiples"] = LadderData(
            "multiples",
            x,
            t["target"].to_numpy(dtype=float),
            t["group"].astype(str),
            numeric,
            ["sector", "period"],
            mono,
            t["as_of"],
        )
    r = re_training_table(snap)
    if len(r) >= min_rows:
        x, numeric, mono = re_design(r, sorted(r["sector"].dropna().unique()))
        out["cap_rate"] = LadderData(
            "cap_rate",
            x,
            r["target"].to_numpy(dtype=float),
            r["group"].astype(str),
            numeric,
            ["sector", "period"],
            mono,
            r["as_of"],
        )
    return out
