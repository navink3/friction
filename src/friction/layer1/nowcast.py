"""Top-down nowcast: a Tier 2 fair value from fund reports
and public markets alone.

value = (reported NAV) x exp(smoothing catch-up + alpha x quarters + Σ beta x factor move)
        + calls - distributions - fees since the NAV date.

The catch-up corrects the reported level for smoothing: under GLM the reported log level
trails the true one by θ1·r_q + θ2·(r_q + r_{q-1}); under Geltner by φ/(1-φ)·r_obs_q.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from friction import config
from friction.backtest.baselines import rollforward
from friction.backtest.interface import POINT
from friction.layer1 import unsmooth as U
from friction.layer1.factor_model import Betas, Estimator, fit_dimson, fit_hierarchical, fit_panel
from friction.layer1.factors import design, move
from friction.layer1.returns import reported_returns
from friction.store import Snapshot

QUARTER_DAYS = 365.25 / 4
Z80 = 1.2815515655446004  # standard normal 90th percentile


class FactorNowcast:
    def __init__(self, estimator: Estimator = "dimson") -> None:
        self.estimator = estimator
        self.name = f"nowcast-{estimator}"
        self.smoothing: dict[str, U.Smoothing] = {}
        self.betas: Betas | None = None

    # ------------------------------------------------------------------ fit

    def fit(self, snap: Snapshot, window_start: pd.Timestamp | None) -> None:
        cfg = config.load("layer1")
        rr = reported_returns(snap)
        if window_start is not None:
            rr = rr[rr["as_of"] >= window_start]
        funds = snap.latest("funds").set_index("fund_id")
        strategy = funds["strategy"]
        if rr.empty:
            self.betas = None
            return
        self.smoothing = U.fit_by_strategy(
            rr, strategy, cfg["unsmoothing"]["kind"], cfg["unsmoothing"]["min_obs_per_strategy"]
        )
        panel = U.unsmooth_panel(rr, self.smoothing, strategy)
        quarters = pd.DatetimeIndex(sorted(panel["as_of"].unique()))
        designs = {s: design(snap, s, quarters) for s in strategy.dropna().unique()}
        if self.estimator == "dimson":
            self.betas = fit_dimson(panel, designs, strategy)
        elif self.estimator == "panel":
            self.betas = fit_panel(panel, designs, strategy)
        else:
            self.betas = fit_hierarchical(panel, designs, strategy, funds["vintage_year"])

    # ---------------------------------------------------------------- value

    def catch_up(self, snap: Snapshot, rf: pd.DataFrame) -> pd.Series:
        """Log gap between the true and the reported level at each fund's last NAV date."""
        out = pd.Series(0.0, index=rf.index)
        rr = reported_returns(snap)
        rr = rr[rr["fund_id"].isin(rf.index)]
        if rr.empty or not self.smoothing:
            return out
        panel = U.unsmooth_panel(rr, self.smoothing, rf["strategy"])
        for key, g in panel.groupby("fund_id"):
            fid = str(key)
            g = g.sort_values("as_of")
            if g["as_of"].iloc[-1] != rf.at[fid, "nav_as_of"]:
                continue  # the last reported NAV has no return yet (e.g. the first one)
            model = self.smoothing.get(str(rf.at[fid, "strategy"]))
            if model is None:
                continue
            if model.kind == "glm":
                r = np.log1p(g["ret_unsmoothed"].clip(lower=-0.99).to_numpy())
                r_q = r[-1]
                r_q1 = r[-2] if len(r) > 1 else 0.0
                out[fid] = model.theta[1] * r_q + model.theta[2] * (r_q + r_q1)
            else:
                out[fid] = model.phi / (1 - model.phi) * float(np.log1p(g["ret"].iloc[-1]))
        return out

    def value(self, snap: Snapshot, fund_ids: Sequence[str]) -> pd.DataFrame:
        rf = rollforward(snap, fund_ids)
        out = pd.DataFrame(index=rf.index)
        if self.betas is None:
            out[POINT] = np.nan
            return out
        catch = self.catch_up(snap, rf)
        quarters = (snap.at - rf["nav_as_of"]).dt.total_seconds() / 86400 / QUARTER_DAYS
        drift = pd.Series(0.0, index=rf.index)
        sigma = pd.Series(np.nan, index=rf.index)
        moves: dict[str, np.ndarray] = {}
        for fid in rf.index:
            strategy = str(rf.at[fid, "strategy"])
            alpha, sens, sig = self.betas.total(fid, strategy)
            m = alpha * float(quarters[fid]) if pd.notna(quarters[fid]) else 0.0
            for factor, b in sens.items():
                if factor not in moves:
                    moves[factor] = move(snap, factor, rf["nav_as_of"], snap.at)
                f_move = moves[factor][rf.index.get_loc(fid)]
                m += b * (0.0 if np.isnan(f_move) else float(f_move))
            drift[fid] = m
            sigma[fid] = sig * np.sqrt(max(float(quarters[fid]), 0.25)) if pd.notna(sig) else np.nan
        log_move = catch + drift
        flows = rf["calls"] - rf["distributions"] - rf["fees_accrued"]
        out[POINT] = rf["nav"] * np.exp(log_move) + flows
        out["p10"] = rf["nav"] * np.exp(log_move - Z80 * sigma) + flows
        out["p50"] = out[POINT]
        out["p90"] = rf["nav"] * np.exp(log_move + Z80 * sigma) + flows
        return out
