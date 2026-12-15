"""Particle filter for when the Gaussian assumption fails (likely
for venture). Same return-index model as the Kalman filter, but quarterly shocks are
Student-t, so large jumps are not ruled out. Bootstrap filter, systematic resampling."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import stats


def gaussian_check(innovations: Sequence[float]) -> tuple[float, float]:
    """(Jarque-Bera p-value, excess kurtosis) of standardised Kalman innovations."""
    z = np.asarray([x for x in innovations if np.isfinite(x)], dtype=float)
    if len(z) < 20:
        return float("nan"), float("nan")
    return float(stats.jarque_bera(z).pvalue), float(stats.kurtosis(z, fisher=True))


def needs_particles(innovations: Sequence[float], jb_p_below: float, kurt_above: float) -> bool:
    p, k = gaussian_check(innovations)
    return bool((np.isfinite(p) and p < jb_p_below) or (np.isfinite(k) and k > kurt_above))


def _weighted_quantiles(x: np.ndarray, w: np.ndarray, qs: Sequence[float]) -> np.ndarray:
    order = np.argsort(x)
    cw = np.cumsum(w[order])
    cw /= cw[-1]
    return np.interp(qs, cw, x[order])


def _resample(rng: np.random.Generator, w: np.ndarray) -> np.ndarray:
    n = len(w)
    positions = (rng.random() + np.arange(n)) / n
    return np.minimum(np.searchsorted(np.cumsum(w), positions), n - 1)


def particle_index(
    steps: Sequence[tuple[float, float]],
    w: np.ndarray,
    q_var: float,
    r_var: float,
    roll_drift: float,
    roll_q: float,
    bu: tuple[float, float] | None,
    qs: Sequence[float],
    n: int,
    nu: float,
    init_sd: float,
    seed: int,
) -> np.ndarray:
    """Quantiles of today's log true index given the reported index path."""
    rng = np.random.default_rng(seed)
    scale_t = np.sqrt((nu - 2) / nu)  # unit-variance Student-t
    x = np.repeat(rng.normal(0.0, init_sd, n)[:, None], 3, axis=1)
    logw = np.zeros(n)
    sd_r = np.sqrt(r_var)
    for drift, o in steps:
        shock = np.sqrt(q_var) * scale_t * rng.standard_t(nu, n)
        x = np.column_stack([x[:, 0] + drift + shock, x[:, 0], x[:, 1]])
        logw += stats.norm.logpdf(o, x @ w, sd_r)
        wt = np.exp(logw - logw.max())
        wt /= wt.sum()
        if 1.0 / np.sum(wt**2) < n / 2:
            idx = _resample(rng, wt)
            x, logw = x[idx], np.zeros(n)
    x[:, 0] = x[:, 0] + roll_drift + np.sqrt(roll_q) * scale_t * rng.standard_t(nu, n)
    if bu is not None:
        logw += stats.norm.logpdf(bu[0], x[:, 0], np.sqrt(bu[1]))
    wt = np.exp(logw - logw.max())
    return _weighted_quantiles(x[:, 0], wt / wt.sum(), qs)
