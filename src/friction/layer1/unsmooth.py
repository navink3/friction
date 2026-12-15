"""Unsmoothing reported returns.

Managers mark slowly, so reported returns are serially correlated and understate volatility
and market sensitivity. Two smoothing models are fitted per strategy, on the pooled panel
of that strategy's funds, and inverted to recover estimates of true returns:

- GLM (Getmansky, Lo and Makarov): r_obs_t = θ0 r_t + θ1 r_{t-1} + θ2 r_{t-2}, Σθ = 1.
  θ is found from the pooled autocorrelations of reported returns.
- Geltner: r_obs_t = (1 - φ) r_t + φ r_obs_{t-1}, with φ the pooled AR(1) coefficient.

Returns are demeaned within each fund before pooling, so differences in average return
between funds do not masquerade as serial correlation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.optimize import minimize

Kind = Literal["glm", "geltner"]


@dataclass(frozen=True)
class Smoothing:
    kind: Kind
    theta: tuple[float, ...]  # GLM weights (θ0, θ1, θ2); for Geltner (1 - φ, φ)
    n_obs: int

    @property
    def phi(self) -> float:
        return self.theta[1] if self.kind == "geltner" else float("nan")

    def invertible(self) -> bool:
        if self.kind == "geltner":
            return 0.0 <= self.theta[1] < 1.0
        roots = np.roots(self.theta[::-1])  # θ2 z² + θ1 z + θ0
        return bool(self.theta[0] > 0 and np.all(np.abs(roots) > 1.0 + 1e-9))


IDENTITY = Smoothing("glm", (1.0, 0.0, 0.0), 0)


def _demeaned(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel.sort_values(["fund_id", "as_of"]).copy()
    p["x"] = p["ret"] - p.groupby("fund_id")["ret"].transform("mean")
    for k in (1, 2):
        p[f"lag{k}"] = p.groupby("fund_id")["x"].shift(k)
    return p


def pooled_autocorrelation(panel: pd.DataFrame, lags: int = 2) -> np.ndarray:
    p = _demeaned(panel)
    var = float((p["x"] ** 2).mean()) if len(p) else 0.0
    if not var > 0:
        return np.zeros(lags)
    return np.array(
        [float((p["x"] * p[f"lag{k}"]).mean(skipna=True)) / var for k in range(1, lags + 1)]
    )


def fit_geltner(panel: pd.DataFrame) -> Smoothing:
    p = _demeaned(panel).dropna(subset=["lag1"])
    phi = float((p["x"] * p["lag1"]).sum() / (p["lag1"] ** 2).sum()) if len(p) else 0.0
    phi = float(np.clip(phi, 0.0, 0.95))
    return Smoothing("geltner", (1.0 - phi, phi), len(p))


def fit_glm(panel: pd.DataFrame) -> Smoothing:
    """θ on the simplex whose MA(2) autocorrelations best match the pooled ones."""
    rho = pooled_autocorrelation(panel)

    def implied(theta: np.ndarray) -> np.ndarray:
        s = float(np.sum(theta**2))
        return np.array([(theta[0] * theta[1] + theta[1] * theta[2]) / s, theta[0] * theta[2] / s])

    def loss(z: np.ndarray) -> float:
        theta = np.exp(z) / np.exp(z).sum()
        return float(np.sum((implied(theta) - rho) ** 2))

    best = min(
        (
            minimize(
                loss,
                np.log(start),
                method="Nelder-Mead",
                options={"xatol": 1e-8, "fatol": 1e-12, "maxiter": 4000},
            )
            for start in ([0.6, 0.3, 0.1], [0.4, 0.4, 0.2], [0.8, 0.15, 0.05], [0.34, 0.33, 0.33])
        ),
        key=lambda r: r.fun,
    )
    theta = np.exp(best.x) / np.exp(best.x).sum()
    return Smoothing("glm", tuple(float(t) for t in theta), len(panel))


def fit(panel: pd.DataFrame, kind: Kind = "glm") -> Smoothing:
    """Fit the requested model; a GLM fit that cannot be inverted falls back to Geltner."""
    if kind == "glm":
        model = fit_glm(panel)
        if model.invertible():
            return model
    return fit_geltner(panel)


def unsmooth_series(ret: np.ndarray, model: Smoothing) -> np.ndarray:
    """Invert the smoothing model on one fund's reported returns (oldest first)."""
    r = np.asarray(ret, dtype=float)
    if len(r) == 0:
        return r
    out = np.empty_like(r)
    mean = float(np.mean(r))
    if model.kind == "geltner":
        phi = model.phi
        prev = np.concatenate([[mean], r[:-1]])
        return (r - phi * prev) / (1.0 - phi)
    t0, t1, t2 = model.theta
    lag1 = lag2 = mean
    for i, x in enumerate(r):
        out[i] = (x - t1 * lag1 - t2 * lag2) / t0
        lag2, lag1 = lag1, out[i]
    return out


def unsmooth_panel(
    panel: pd.DataFrame, models: dict[str, Smoothing], strategy: pd.Series
) -> pd.DataFrame:
    """Add `ret_unsmoothed` to a panel of reported returns, by each fund's strategy model."""
    p = panel.sort_values(["fund_id", "as_of"]).copy()
    p["ret_unsmoothed"] = np.nan
    for fid, g in p.groupby("fund_id"):
        model = models.get(str(strategy.get(fid)))
        if model is not None:
            p.loc[g.index, "ret_unsmoothed"] = unsmooth_series(g["ret"].to_numpy(), model)
    return p


def fit_by_strategy(
    panel: pd.DataFrame, strategy: pd.Series, kind: Kind = "glm", min_obs: int = 40
) -> dict[str, Smoothing]:
    """One smoothing model per strategy; strategies with too few returns use all funds."""
    p = panel.assign(strategy=panel["fund_id"].map(strategy))
    if len(p) < min_obs:  # too little history: no unsmoothing yet
        return {str(s): IDENTITY for s in p["strategy"].dropna().unique()}
    pooled = fit(p, kind)
    return {
        str(s): (fit(g, kind) if len(g) >= min_obs else pooled) for s, g in p.groupby("strategy")
    }
