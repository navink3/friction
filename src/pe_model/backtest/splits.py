"""Time segments and entity-grouped folds (docs/spec/splits.md)."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from pe_model import config


def segments(as_of: pd.Series) -> pd.Series:
    """Label each time train, validation, test or embargo, by calendar quarter.

    The last `test_quarters` are the test set, the `validation_quarters` before them the
    validation set; the first `embargo_quarters` after each boundary are dropped.
    """
    cfg = config.load("backtest")["splits"]
    quarters = pd.PeriodIndex(pd.DatetimeIndex(as_of).tz_convert(None), freq="Q")
    distinct = np.sort(quarters.unique())
    n = len(distinct)
    n_test, n_val, embargo = (
        cfg["test_quarters"],
        cfg["validation_quarters"],
        cfg["embargo_quarters"],
    )
    label = {}
    for i, q in enumerate(distinct):
        if i >= n - n_test:
            label[q] = "embargo" if i < n - n_test + embargo else "test"
        elif i >= n - n_test - n_val:
            label[q] = "embargo" if i < n - n_test - n_val + embargo else "validation"
        else:
            label[q] = "train"
    return pd.Series([label[q] for q in quarters], index=as_of.index, name="segment")


def grouped_folds(
    groups: pd.Series, k: int = 5, seed: int = 0
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """K folds in which no group (company, or manager) sits on both sides."""
    splitter = GroupKFold(n_splits=k, shuffle=True, random_state=seed)
    yield from splitter.split(np.zeros(len(groups)), groups=groups.to_numpy())
