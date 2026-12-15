"""The assembled model: each strategy valued by the candidate the rules chose, with a
calibrated band. This is what the engine emits and what the harness scores.

- **Composition** (`compose`): per fund, the routed candidate's estimate (`selection`).
  Strategies routed to B1 or B2 take Layer 1's band re-centred on the baseline's point, the
  same log widths (D-27). A fund with no reported NAV is valued by Layer 1 from its cohort
  whatever its route (Tier 3).
- **Calibration** (`Calibrator`): the 80% band (p10, p90) is widened or narrowed by the
  frozen conformal method (`calibration.conformal.conformalize`), grouped by strategy and
  tier and scaled by market volatility, using only truths known at the valuation time.
  p25 and p75 stay as the model gave them. Until 30 truths are known the band is the
  model's own, and `band_calibrated` says so.
- **The engine** (`engine`) runs the frozen replay engine with this model in its Layer 1
  slot; records then carry the routed value and the calibrated band.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import pandas as pd

from friction.backtest.interface import POINT
from friction.calibration.conformal import conformalize
from friction.engine.replay import Engine
from friction.run.components import (
    BANDS,
    CORRECTED,
    KALMAN,
    PARTICLE,
    VALUES,
    ComponentSet,
    col,
)
from friction.run.scoring import vol_at
from friction.run.selection import Selection
from friction.store import PointInTimeStore, Snapshot

FAR = pd.Timestamp("2200-01-01", tz="UTC")  # a truth never known: calibrated, never counted
COHORT = "layer1 (cohort, tier 3)"


def compose(wide: pd.DataFrame, strategy: pd.Series, sel: Selection) -> pd.DataFrame:
    """Routed estimates. `wide`: ComponentSet output (any index); `strategy`: aligned."""
    out = pd.DataFrame(index=wide.index)
    route = strategy.astype(str).map(sel.route)
    kalman = CORRECTED if sel.correction else KALMAN
    tier = wide["tier"] if "tier" in wide.columns else pd.Series(np.nan, index=wide.index)
    cohort = tier.ge(3).fillna(False) | wide[col(KALMAN, POINT)].isna()
    used = pd.Series(kalman, index=wide.index, dtype=object)
    for v in VALUES:
        out[v] = wide[col(kalman, v)]
    part = (route == PARTICLE) & wide[col(PARTICLE, POINT)].notna() & ~cohort
    for v in VALUES:
        out.loc[part, v] = wide.loc[part, col(PARTICLE, v)]
    used[part] = PARTICLE
    ref = wide[col(KALMAN, POINT)]
    for base in ("B2", "B1"):
        point = wide[col(base, POINT)]
        # A baseline needs a positive value of its own and a positive Layer 1 band to
        # re-centre (D-27). Where Layer 1 has valued the fund at zero (paid out beyond its
        # last NAV), the baselines, which have no floor, can even go negative: the fund
        # keeps Layer 1's estimate (F-24).
        mine = (route == base) & point.gt(0) & ref.gt(0) & ~cohort
        ratio = (point / ref).where(ref > 0)
        out.loc[mine, POINT] = point[mine]
        for v in BANDS:
            out.loc[mine, v] = wide.loc[mine, col(KALMAN, v)] * ratio[mine]
        used[mine] = base
    used[cohort] = COHORT
    out["route"] = used
    for c in ("tier", "look_through_share"):
        out[c] = wide[c] if c in wide.columns else np.nan
    return out


class Calibrator:
    """Conformal calibration of the assembled model's band, at any valuation time.

    `history`: the assembled model's walk-forward estimates with their truths (as_of, truth,
    truth_known_at, p10, p90, strategy, tier). At time t only rows whose truth was known by
    t count, exactly as when the model was scored.
    """

    def __init__(self, history: pd.DataFrame, vol: pd.Series) -> None:
        self.vol = vol
        h = history.dropna(subset=["truth", "truth_known_at"])
        self.history = self._prepare(h, h["as_of"])

    def _prepare(self, df: pd.DataFrame, at: pd.Series) -> pd.DataFrame:
        out = df[["as_of", "truth", "truth_known_at", POINT, "p10", "p90"]].copy()
        tier = df["tier"].astype(float).round().astype("Int64").astype(str)
        out["group"] = df["strategy"].astype(str) + "|" + tier
        out["mkt_vol"] = vol_at(self.vol, at)
        return out

    def walk(self) -> pd.DataFrame:
        """The calibrated band each history row had when it was made (for scoring)."""
        return conformalize(self.history, group="group", scale="mkt_vol")

    def apply(self, rows: pd.DataFrame, at: pd.Timestamp) -> pd.DataFrame:
        """p10_c, p90_c for `rows` (point, p10, p90, strategy, tier) valued at `at`."""
        new = rows.assign(as_of=at, truth=rows[POINT], truth_known_at=FAR)
        new = self._prepare(new, pd.Series(at, index=new.index))
        new.index = pd.Index([f"new:{i}" for i in range(len(new))])
        both = pd.concat([self.history.set_axis([f"h:{i}" for i in range(len(self.history))]), new])
        cal = conformalize(both, group="group", scale="mkt_vol").loc[new.index]
        cal.index = rows.index
        return cal[["p10_c", "p90_c", "alpha_t"]]


def calibrate(out: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """Put the calibrated band in p10/p90; keep the model's own as p10_raw/p90_raw."""
    out = out.copy()
    out["p10_raw"], out["p90_raw"] = out["p10"], out["p90"]
    ok = cal["p10_c"].notna() & cal["p90_c"].notna()
    out.loc[ok, "p10"] = cal.loc[ok, "p10_c"]
    out.loc[ok, "p90"] = cal.loc[ok, "p90_c"]
    out["band_calibrated"] = ok
    return out


class AssembledValuer:
    """The emitted Layer 1 (a `FundValuer` with `components` for the engine's attribution)."""

    name = "assembled"

    def __init__(
        self,
        selection: Selection,
        calibrator: Calibrator | None = None,
        components: ComponentSet | None = None,
    ) -> None:
        self.selection = selection
        self.calibrator = calibrator
        self.extra_columns = [
            "route",
            "tier",
            "look_through_share",
            "p10_raw",
            "p90_raw",
            "band_calibrated",
        ]
        routed = sorted(s for s, r in selection.routes.items() if r == PARTICLE)
        self.parts = (
            components
            if components is not None
            else ComponentSet(routed, correction=selection.correction)
        )
        self._components: dict[str, dict[str, float]] = {}

    def fit(self, snap: Snapshot, window_start: pd.Timestamp | None) -> None:
        self.parts.fit(snap, window_start)

    def value(self, snap: Snapshot, fund_ids: Sequence[str]) -> pd.DataFrame:
        wide = self.parts.value(snap, fund_ids)
        strategy = snap.latest("funds").set_index("fund_id")["strategy"].reindex(wide.index)
        out = compose(wide, strategy, self.selection)
        if self.calibrator is not None:
            rows = out.assign(strategy=strategy)
            live = rows[rows[POINT].gt(0) & rows["p10"].gt(0) & rows["p90"].gt(0)]
            cal = self.calibrator.apply(live, snap.at).reindex(out.index)
            out = calibrate(out, cal)
        else:
            out = calibrate(out, pd.DataFrame({"p10_c": np.nan, "p90_c": np.nan}, index=out.index))
        self._attribution(wide, out)
        return out

    def _attribution(self, wide: pd.DataFrame, out: pd.DataFrame) -> None:
        """Log components against the last NAV, per fund, from the routed model: the filter's
        own; for B2, the index move (B2 / B1); for B1, none (residual)."""
        comps: dict[str, dict[str, float]] = {}
        kalman = self.parts.components
        particle = self.parts.particle.components
        for fid, r in out.iterrows():
            key = str(fid)
            if r["route"] == PARTICLE:
                comps[key] = dict(particle.get(key, {}))
            elif r["route"] == "B2":
                b2 = float(cast(Any, wide.at[fid, col("B2", POINT)]))
                b1 = float(cast(Any, wide.at[fid, col("B1", POINT)]))
                market = float(np.log(b2 / b1)) if b2 > 0 and b1 > 0 else 0.0
                comps[key] = {"market": market, "catch_up": 0.0, "holdings": 0.0}
            elif r["route"] == "B1":
                comps[key] = {"market": 0.0, "catch_up": 0.0, "holdings": 0.0}
            else:
                comps[key] = dict(kalman.get(key, {}))
        self._components = comps

    @property
    def components(self) -> dict[str, dict[str, float]]:
        return self._components


def engine(
    store: PointInTimeStore,
    labels: pd.DataFrame,
    valuer: AssembledValuer,
    listed: pd.DataFrame | None = None,
    model_version: str = "phase2",
    spec_hash: str = "unfrozen",
) -> Engine:
    """The frozen replay engine with the assembled model in its Layer 1 slot. The engine
    only calls `fit`, `value` and `components` on it."""
    eng = Engine(store, labels, listed, model_version, spec_hash)
    eng.layer1 = cast(Any, valuer)
    return eng
