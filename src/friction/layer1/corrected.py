"""Layer 1 with the bounded correction network on top of the filter (D-07).

The wrapper values with the return-index filter, then adds a learned log correction within
±`correction.bound`. What it learns from, and when:

- Training pairs are the wrapper's own estimates, logged when they were made, so every pair
  is out of sample by construction: the estimate at a NAV date was made before that NAV was
  known.
- The target for an estimate at quarter end q is the NAV for q once it is known, unsmoothed
  (the gap between the true and the reported level, from the fitted smoothing model) and
  adjusted by the manager's marking effect, which is estimated from realised exits. Raw
  reported NAV is never the target, so the network cannot learn the manager's smoothing;
  exits come first because they set the level the target is measured at.
- The network is trained only once pairs and exits pass the frozen cut-offs
  (`cutoffs.model_selection`), and retrained every `correction.refit_every_fits` fits.
  Whether it stays is decided on validation data by `backtest.ml_rules.network_kept`.

The uncorrected filter's point and quantiles are returned alongside as `*_base` columns, so
one walk-forward scores the filter with and without the network on the same events.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import pandas as pd

from friction import config
from friction.backtest.baselines import rollforward, strategy_index_series
from friction.contract.enums import Strategy
from friction.layer1 import unsmooth as U
from friction.layer1.model import IndexFilter
from friction.layer1.returns import reported_returns
from friction.ml.correction import BoundedCorrection
from friction.store import Snapshot

POINT = "point"
QUANTILE_COLUMNS = ["p10", "p25", "p50", "p75", "p90"]
STRATEGIES = [s.value for s in Strategy]
FEATURES = [
    *(f"is_{s}" for s in STRATEGIES),
    "tier",  # 1 with look-through holdings, 2 without
    "log_sd",  # the filter's own uncertainty
    "staleness_quarters",  # since the last NAV
    "market",  # log components of the filter's value against the last NAV
    "catch_up",
    "holdings",
    "look_through_share",
    "age_years",
    "log_fund_size",
    "strategy_index_1q",  # public: log return of the strategy's listed index, 63 days
    "hy_change_1q",  # public: change in the high-yield spread, 63 days
]


def _move(series: pd.Series, at: pd.Timestamp, days: int, kind: str) -> float:
    if len(series) < 2:
        return 0.0
    now = cast(Any, series.asof(at))
    then = cast(Any, series.asof(at - pd.Timedelta(days=round(days * 365.25 / 252))))
    if pd.isna(now) or pd.isna(then):
        return 0.0
    if kind == "return":
        return float(np.log(float(now) / float(then))) if float(then) > 0 else 0.0
    return float(now) - float(then)


def _num(v: Any) -> float:
    return float(v) if v is not None and pd.notna(v) else float("nan")


def _years(since: Any, at: pd.Timestamp, unit_days: float) -> float:
    return (at - pd.Timestamp(since)).days / unit_days if pd.notna(since) else float("nan")


def features(
    snap: Snapshot, est: pd.DataFrame, base: IndexFilter, rf: pd.DataFrame
) -> pd.DataFrame:
    """One row of FEATURES per fund in `est`, from information known at `snap.at`."""
    funds: dict[Any, dict[Any, Any]] = snap.latest("funds").set_index("fund_id").to_dict("index")
    navs_at: dict[Any, Any] = rf["nav_as_of"].to_dict() if "nav_as_of" in rf.columns else {}
    hy = _move(snap.series("SPRD-HY", "level"), snap.at, 63, "change")
    index_move: dict[str, float] = {}
    rows: dict[str, dict[str, float]] = {}
    for key, e in est.to_dict("index").items():
        fid = str(key)
        f = funds.get(fid)
        if f is None:
            continue
        strategy = str(f["strategy"])
        if strategy not in index_move:
            index_move[strategy] = _move(
                strategy_index_series(snap, strategy), snap.at, 63, "return"
            )
        comps = base.components.get(fid, {})
        size = _num(f.get("fund_size"))
        tier = _num(e.get("tier"))
        row = {f"is_{s}": float(s == strategy) for s in STRATEGIES}
        row |= {
            "tier": tier if np.isfinite(tier) else 2.0,
            "log_sd": _num(e.get("log_sd")),
            "staleness_quarters": _years(navs_at.get(fid), snap.at, 91.3125),
            "market": comps.get("market", np.nan),
            "catch_up": comps.get("catch_up", np.nan),
            "holdings": comps.get("holdings", np.nan),
            "look_through_share": np.nan_to_num(_num(e.get("look_through_share"))),
            "age_years": _years(f.get("first_close"), snap.at, 365.25),
            "log_fund_size": float(np.log(size)) if size > 0 else np.nan,
            "strategy_index_1q": index_move[strategy],
            "hy_change_1q": hy,
        }
        rows[fid] = row
    return pd.DataFrame.from_dict(rows, orient="index", columns=FEATURES).astype(float)


def level_gaps(snap: Snapshot, smoothing: dict[str, U.Smoothing], strategy: pd.Series) -> pd.Series:
    """Log gap between the true and the reported level at every reported NAV with a return.

    The same reading of the smoothing model as `FactorNowcast.catch_up`, at each quarter:
    GLM: u_q - O_q = θ1 r_q + θ2 (r_q + r_{q-1}); Geltner: φ / (1 - φ) · reported return.
    Indexed by (fund_id, as_of).
    """
    rr = reported_returns(snap)
    if rr.empty or not smoothing:
        return pd.Series(dtype=float)
    panel = U.unsmooth_panel(rr, smoothing, strategy)
    out: dict[tuple[str, pd.Timestamp], float] = {}
    for key, g in panel.groupby("fund_id"):
        model = smoothing.get(str(strategy.get(key)))
        if model is None:
            continue
        g = g.sort_values("as_of")
        if model.kind == "glm":
            r = np.log1p(g["ret_unsmoothed"].clip(lower=-0.99).to_numpy())
            prev = np.r_[0.0, r[:-1]]
            gap = model.theta[1] * r + model.theta[2] * (r + prev)
        else:
            gap = model.phi / (1 - model.phi) * np.log1p(g["ret"].clip(lower=-0.99).to_numpy())
        for at, v in zip(g["as_of"], gap, strict=True):
            if np.isfinite(v):
                out[(str(key), pd.Timestamp(at))] = float(v)
    s = pd.Series(out, dtype=float)
    s.index = s.index.set_names(["fund_id", "as_of"])
    return s


class CorrectedLayer1:
    """The return-index filter plus the bounded correction network (a `FundValuer`)."""

    extra_columns = [f"{c}_base" for c in [POINT, *QUANTILE_COLUMNS]] + ["correction"]

    def __init__(self, base: IndexFilter | None = None, seeds: int | None = None) -> None:
        self.base = base if base is not None else IndexFilter()
        self.name = "layer1-corrected"
        self.cfg: dict[str, Any] = config.load("layer1")["correction"]
        self.seeds = seeds
        self.log: list[dict[str, Any]] = []  # estimates as made: fund_id, at, point, x
        self.net: BoundedCorrection | None = None
        self.fits = 0
        self.history: list[dict[str, Any]] = []  # per fit: pairs, exits, trained

    @property
    def components(self) -> dict[str, dict[str, float]]:
        return self.base.components

    def training_pairs(self, snap: Snapshot) -> tuple[np.ndarray, np.ndarray]:
        """(x, log target / estimate) for logged estimates whose NAV is known at `snap.at`."""
        if not self.log:
            return np.empty((0, len(FEATURES))), np.empty(0)
        funds = snap.latest("funds").set_index("fund_id")
        navs = snap.latest("fund_nav").set_index(["fund_id", "as_of"])["nav"]
        gaps = level_gaps(snap, self.base.top.smoothing, funds["strategy"])
        xs, ys = [], []
        latest = {(e["fund_id"], e["at"]): e for e in self.log}  # one pair per fund and time
        for key, e in latest.items():
            if e["at"] >= snap.at or key not in navs.index or key not in gaps.index:
                continue
            nav = float(navs.loc[key])
            if not nav > 0 or not e["point"] > 0:
                continue
            strategy = str(funds.at[e["fund_id"], "strategy"])
            manager = str(funds.at[e["fund_id"], "manager_id"])
            effect = self.base.bottom.effect(manager, strategy) if self.base.use_bottom_up else 0.0
            target = np.log(nav) + float(gaps.loc[key]) + effect
            xs.append(e["x"])
            ys.append(target - np.log(e["point"]))
        if not xs:
            return np.empty((0, len(FEATURES))), np.empty(0)
        return np.vstack(xs), np.asarray(ys, dtype=float)

    def fit(self, snap: Snapshot, window_start: pd.Timestamp | None) -> None:
        self.base.fit(snap, window_start)
        self.fits += 1
        if (self.fits - 1) % int(self.cfg["refit_every_fits"]) != 0:
            return
        x, y = self.training_pairs(snap)
        exits = snap.table("realisations")
        n_exits = int((exits["as_of"] <= snap.at).sum()) if len(exits) else 0
        trained = BoundedCorrection.eligible(len(y), n_exits)
        self.net = BoundedCorrection(seeds=self.seeds).fit(np.nan_to_num(x), y) if trained else None
        self.history.append({"at": snap.at, "pairs": len(y), "exits": n_exits, "trained": trained})

    def value(self, snap: Snapshot, fund_ids: Sequence[str]) -> pd.DataFrame:
        est = self.base.value(snap, fund_ids)
        for c in [POINT, *QUANTILE_COLUMNS]:
            if c in est.columns:
                est[f"{c}_base"] = est[c]
        est["correction"] = 0.0
        if est.empty or POINT not in est.columns:
            return est
        ok = np.isfinite(est[POINT]) & (est[POINT] > 0)
        if "tier" in est.columns:
            ok &= est["tier"] <= 2  # Tier 3 has no filter to correct
        live = est.index[ok]
        if len(live) == 0:
            return est
        rf = rollforward(snap, [str(f) for f in live])
        x = features(snap, est.loc[live], self.base, rf)
        points: dict[Any, float] = est.loc[x.index, POINT].astype(float).to_dict()
        for fid, row in zip(x.index, x.to_numpy(dtype=float), strict=True):
            self.log.append({"fund_id": str(fid), "at": snap.at, "point": points[fid], "x": row})
        if self.net is None:
            return est
        corr = np.asarray(self.net.predict(np.nan_to_num(x.to_numpy())), dtype=float)
        factor = np.exp(corr)
        for col in [POINT, *QUANTILE_COLUMNS]:
            if col in est.columns:
                est.loc[x.index, col] = est.loc[x.index, col].to_numpy(dtype=float) * factor
        est.loc[x.index, "correction"] = corr
        for fid, v in zip(x.index, corr, strict=True):
            self.base.components.setdefault(str(fid), {})["correction"] = float(v)
        return est
