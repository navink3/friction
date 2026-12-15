"""MIDAS benchmark for the filter.

Each quarter's reported log return is regressed on the strategy index's last six monthly
log returns with exponential Almon weights: r_q = a + b · Σ_j w_j(θ1, θ2) m_{q,j}.
Fitted per strategy by least squares. The nowcast applies the fitted relation to the months
since the last NAV date. A benchmark: the filter is expected to beat it.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from friction.backtest.baselines import rollforward, strategy_index_series
from friction.backtest.interface import POINT
from friction.layer1.returns import reported_returns
from friction.store import Snapshot

MONTHS = 6


def almon(theta: Sequence[float] | np.ndarray, n: int = MONTHS) -> np.ndarray:
    j = np.arange(n, dtype=float)
    raw = np.exp(theta[0] * j + theta[1] * j * j)
    return raw / raw.sum()


def monthly_returns(index: pd.Series, end: pd.Timestamp, n: int = MONTHS) -> np.ndarray:
    """Log returns over the n months ending at `end` (most recent first)."""
    edges = [end - pd.DateOffset(months=k) for k in range(n + 1)]
    levels = np.array([index.asof(t) for t in edges], dtype=float)
    return np.log(levels[:-1] / levels[1:])


class MidasNowcast:
    name = "midas"

    def __init__(self) -> None:
        self.params: dict[str, np.ndarray] = {}

    def fit(self, snap: Snapshot, window_start: pd.Timestamp | None) -> None:
        rr = reported_returns(snap)
        if window_start is not None:
            rr = rr[rr["as_of"] >= window_start]
        funds = snap.latest("funds").set_index("fund_id")["strategy"]
        rr = rr.assign(strategy=rr["fund_id"].map(funds))
        self.params = {}
        for strategy, g in rr.groupby("strategy"):
            index = strategy_index_series(snap, str(strategy))
            if len(index) < 300 or len(g) < 20:
                continue
            x = np.array([monthly_returns(index, pd.Timestamp(t)) for t in g["as_of"]])
            y = np.log1p(g["ret"].clip(lower=-0.99).to_numpy())
            ok = np.isfinite(x).all(axis=1)
            if ok.sum() < 20:
                continue
            x, y = x[ok], y[ok]

            def resid(p: np.ndarray, x: np.ndarray = x, y: np.ndarray = y) -> np.ndarray:
                return y - (p[0] + p[1] * MONTHS * (x @ almon(p[2:])))

            sol = least_squares(
                resid, np.array([0.0, 0.5, -0.1, 0.0]), bounds=([-1, -5, -3, -1], [1, 5, 3, 1])
            )
            self.params[str(strategy)] = sol.x

    def value(self, snap: Snapshot, fund_ids: Sequence[str]) -> pd.DataFrame:
        rf = rollforward(snap, fund_ids)
        out = pd.DataFrame(index=rf.index)
        out[POINT] = np.nan
        for fid, row in rf.to_dict("index").items():
            p = self.params.get(str(row["strategy"]))
            if p is None or pd.isna(row["nav"]):
                continue
            index = strategy_index_series(snap, str(row["strategy"]))
            months = (snap.at - pd.Timestamp(row["nav_as_of"])).days / 30.4375
            k = int(min(max(round(months), 0), MONTHS))
            m = monthly_returns(index, snap.at)
            w = almon(p[2:])
            move = p[0] * months / 3.0 + p[1] * MONTHS * float(np.nansum(w[:k] * m[:k]))
            out.at[fid, POINT] = (
                row["nav"] * np.exp(move)
                + row["calls"]
                - row["distributions"]
                - row["fees_accrued"]
            )
        return out
