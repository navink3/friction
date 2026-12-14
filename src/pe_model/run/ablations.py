"""Ablations (remove each signal in turn and report the loss in accuracy; a component that
does not earn its place is cut) and the rolling window.

Each variant is the frozen Kalman filter with one signal switched off after (or during) its
own fit; nothing in the frozen code changes:

- `no-holdings`: the top-down filter only (`IndexFilter(use_bottom_up=False)`).
- `no-unsmoothing`: reported returns taken as true returns, both where the factor model is
  estimated and where the filter reads a NAV (smoothing weights 1, 0, 0).
- `no-pooling`: a fund without enough history for its own betas gets none, instead of its
  strategy's pooled betas.
- `rolling`: the filter refitted on the last `backtest.splits.rolling_window_quarters` only.

Secondary trades are not a Layer 1 signal (D-25); their ablation is Layer 2's fallback
against its learned model, reported from the Layer 2 selection log.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal
from unittest import mock

import numpy as np
import pandas as pd

from pe_model.backtest import walk_forward
from pe_model.layer1 import model as M
from pe_model.layer1 import unsmooth as U
from pe_model.layer1.model import IndexFilter
from pe_model.store import PointInTimeStore, Snapshot


class NoUnsmoothing(IndexFilter):
    def __init__(self) -> None:
        super().__init__()
        self.name = "no-unsmoothing"

    def fit(self, snap: Snapshot, window_start: pd.Timestamp | None) -> None:
        def identity(
            panel: pd.DataFrame, strategy: pd.Series, kind: Any = "glm", min_obs: int = 40
        ) -> dict[str, U.Smoothing]:
            p = panel.assign(strategy=panel["fund_id"].map(strategy))
            return {str(s): U.IDENTITY for s in p["strategy"].dropna().unique()}

        def flat(snap: Snapshot, window_start: pd.Timestamp | None) -> dict[str, np.ndarray]:
            funds = snap.latest("funds")
            return {str(s): np.array([1.0, 0.0, 0.0]) for s in funds["strategy"].unique()}

        # Both patched for the whole fit: the filter calibrates its noise with these weights.
        with (
            mock.patch.object(U, "fit_by_strategy", identity),
            mock.patch.object(M, "factor_lag_weights", flat),
        ):
            super().fit(snap, window_start)


class NoPooling(IndexFilter):
    def __init__(self) -> None:
        super().__init__()
        self.name = "no-pooling"

    def fit(self, snap: Snapshot, window_start: pd.Timestamp | None) -> None:
        super().fit(snap, window_start)
        if self.top.betas is not None:
            self.top.betas.strategy_coef = {}
            self.top.betas.strategy_alpha = {}
            self.top.betas.strategy_sigma = {}


def variants() -> dict[str, tuple[Any, Literal["expanding", "rolling"]]]:
    """name -> (model, window)."""
    no_holdings = IndexFilter(use_bottom_up=False)
    no_holdings.name = "no-holdings"
    rolling = IndexFilter()
    rolling.name = "rolling"
    return {
        "no-holdings": (no_holdings, "expanding"),
        "no-unsmoothing": (NoUnsmoothing(), "expanding"),
        "no-pooling": (NoPooling(), "expanding"),
        "rolling": (rolling, "rolling"),
    }


def run_variants(
    store: PointInTimeStore,
    events: pd.DataFrame,
    allow_test: bool,
    names: Sequence[str] | None = None,
) -> dict[str, pd.DataFrame]:
    out = {}
    for name, (model, window) in variants().items():
        if names is not None and name not in names:
            continue
        out[name] = walk_forward(model, store, events, window=window, allow_test=allow_test)
    return out


def loss_table(
    base: pd.DataFrame, others: dict[str, pd.DataFrame], segment: str | None = None
) -> pd.DataFrame:
    """MAE of each variant against the full filter on the events both valued (scored frames
    with fund_id, as_of, abs_err, segment): positive `loss` means the signal earns its place."""
    keys = ["fund_id", "as_of"]
    b = base if segment is None else base[base["segment"] == segment]
    rows = []
    for name, df in others.items():
        d = df if segment is None else df[df["segment"] == segment]
        m = b[[*keys, "abs_err"]].merge(d[[*keys, "abs_err"]], on=keys, suffixes=("", "_v"))
        if m.empty:
            continue
        rows.append(
            {
                "variant": name,
                "n": len(m),
                "mae_full": float(m["abs_err"].mean()),
                "mae_variant": float(m["abs_err_v"].mean()),
                "loss": float(m["abs_err_v"].mean() - m["abs_err"].mean()),
            }
        )
    return pd.DataFrame(rows)
