"""Every candidate model the selection rules choose between, run in one walk-forward.

`ComponentSet` is a `FundValuer` whose output carries each candidate's estimate side by side:
the return-index filter with and without the correction network, the particle filter for the
strategies configured for it, and baselines B1 and B2. One walk-forward then scores them all
on the same events, and the assembled model is composed from the same numbers (`assembled`),
so the model that is scored is the model that is emitted.

The particle filter shares the Kalman filter's fit: it is the same model with Student-t
shocks (`ParticleIndexFilter` adds nothing to `IndexFilter.fit`), so fitting it again would
repeat the slowest step for nothing. It values only the funds of its strategies.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from pe_model import config
from pe_model.backtest.baselines import B1, B2
from pe_model.backtest.interface import POINT, QUANTILES
from pe_model.layer1.corrected import CorrectedLayer1
from pe_model.layer1.model import IndexFilter, ParticleIndexFilter
from pe_model.store import Snapshot

BANDS = list(QUANTILES.values())
VALUES = [POINT, *BANDS]
# Candidate keys, as the selection rules and reports name them.
KALMAN, CORRECTED, PARTICLE = "layer1", "layer1-corrected", "layer1-particle"
CANDIDATES = [KALMAN, CORRECTED, PARTICLE, "B2", "B1"]
SHARED = ["tier", "look_through_share", "correction"]


def col(model: str, value: str) -> str:
    return f"{model}.{value}"


class _Uncorrected:
    """The Kalman filter shaped like `CorrectedLayer1`'s output, with no network: for a
    model whose rules dropped the correction, so no network is trained for nothing."""

    def __init__(self) -> None:
        self.base = IndexFilter()

    @property
    def components(self) -> dict[str, dict[str, float]]:
        return self.base.components

    def fit(self, snap: Snapshot, window_start: pd.Timestamp | None) -> None:
        self.base.fit(snap, window_start)

    def value(self, snap: Snapshot, fund_ids: Sequence[str]) -> pd.DataFrame:
        est = self.base.value(snap, fund_ids)
        for v in VALUES:
            if v in est.columns:
                est[f"{v}_base"] = est[v]
        est["correction"] = 0.0
        return est


class ComponentSet:
    """All candidates in one pass (a `FundValuer`). With `correction=False` the network
    is not trained and the corrected columns repeat the filter's."""

    name = "components"

    def __init__(
        self, particle_strategies: Sequence[str] | None = None, correction: bool = True
    ) -> None:
        pf = config.load("layer1")["filter"]["particle"]
        self.particle_strategies = set(
            particle_strategies if particle_strategies is not None else pf["strategies"]
        )
        self.corrected: CorrectedLayer1 | _Uncorrected = (
            CorrectedLayer1() if correction else _Uncorrected()
        )
        self.particle = ParticleIndexFilter(strategies=sorted(self.particle_strategies))
        self.b2, self.b1 = B2(), B1()
        self.extra_columns = [
            *(col(m, v) for m in (KALMAN, CORRECTED, PARTICLE) for v in VALUES),
            col("B2", POINT),
            col("B1", POINT),
            *SHARED,
        ]

    @property
    def kalman(self) -> IndexFilter:
        return self.corrected.base

    def fit(self, snap: Snapshot, window_start: pd.Timestamp | None) -> None:
        self.corrected.fit(snap, window_start)
        self._share_fit()

    def _share_fit(self) -> None:
        """Give the particle filter the Kalman filter's fitted state (same model, same fit)."""
        p = self.particle
        state = dict(self.kalman.__dict__)
        state.update(
            name=p.name,
            particle_strategies=p.particle_strategies,
            components={},
            innovations=[],
        )
        p.__dict__.update(state)

    def value(self, snap: Snapshot, fund_ids: Sequence[str]) -> pd.DataFrame:
        ids = list(fund_ids)
        est = self.corrected.value(snap, ids)
        out = pd.DataFrame(index=pd.Index(ids, name="fund_id"))
        for v in VALUES:
            out[col(KALMAN, v)] = est.get(f"{v}_base", pd.Series(dtype=float))
            out[col(CORRECTED, v)] = est.get(v, pd.Series(dtype=float))
        for c in SHARED:
            out[c] = est.get(c, pd.Series(dtype=float))
        strategy = snap.latest("funds").set_index("fund_id")["strategy"]
        mine = [f for f in ids if str(strategy.get(f)) in self.particle_strategies]
        if mine:
            pe = self.particle.value(snap, mine)
            for v in VALUES:
                out[col(PARTICLE, v)] = pe.get(v, pd.Series(dtype=float))
        else:
            for v in VALUES:
                out[col(PARTICLE, v)] = np.nan
        out[col("B2", POINT)] = self.b2.value(snap, ids)[POINT]
        out[col("B1", POINT)] = self.b1.value(snap, ids)[POINT]
        out[POINT] = out[col(KALMAN, POINT)]  # the harness needs a point; nothing reads it
        return out

    @property
    def components(self) -> dict[str, dict[str, float]]:
        return self.corrected.components

    def innovations_by_strategy(self, snap: Snapshot) -> dict[str, list[float]]:
        """The fitted Kalman filter's standardised innovations, per strategy, over every
        fund's reported history at `snap` (the particle rule's Gaussian check)."""
        funds = snap.latest("funds")
        out: dict[str, list[float]] = {}
        saved = list(self.kalman.innovations)
        for s, g in funds.groupby("strategy"):
            self.kalman.innovations = []
            self.kalman.value(snap, [str(f) for f in g["fund_id"]])
            out[str(s)] = [float(z) for z in self.kalman.innovations]
        self.kalman.innovations = saved
        return out


def model_frame(wide: pd.DataFrame, model: str) -> pd.DataFrame:
    """One candidate's estimates as a harness prediction frame (point, quantiles, model)."""
    keep = [c for c in wide.columns if "." not in c and c not in (POINT, *BANDS)]
    out = wide[keep].copy()
    for v in VALUES:
        name = col(model, v)
        out[v] = wide[name] if name in wide.columns else np.nan
    out["model"] = model
    return out


def candidate_frames(wide: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {m: model_frame(wide, m) for m in CANDIDATES}
