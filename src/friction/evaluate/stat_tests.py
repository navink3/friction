"""Statistical tests on every fitted model (F-26).

- Stationarity: ADF (null: a unit root) and KPSS (null: stationary), read together.
- Residuals: Jarque-Bera (normality), Ljung-Box (autocorrelation), Breusch-Pagan
  (variance that changes with the inputs).
- Inputs: variance inflation factors (inputs that move together make OLS unstable).
- Bands: Kupiec (do misses happen as often as the band says) and Christoffersen (are they
  clustered).
- Comparison: Diebold-Mariano on two models' losses, the frozen `cutoffs.beaten` test.
- Holm's adjustment across a family of p-values: many tests at 5% will reject by luck.

Each test returns a dict with its statistic, p-value and a plain verdict at
`ml.evaluation.test_alpha`; too few observations give NaN and the verdict "too short".
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy import stats
from scipy.special import xlogy

from friction import config

NAN = float("nan")


def _alpha() -> float:
    return float(config.load("ml")["evaluation"]["test_alpha"])


def _finite(x: ArrayLike) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    return a[np.isfinite(a)]


# ---------------------------------------------------------------- stationarity


def adf(x: ArrayLike) -> dict[str, Any]:
    from statsmodels.tsa.stattools import adfuller

    a = _finite(x)
    if len(a) < int(config.load("ml")["evaluation"]["stationarity_min_obs"]) or np.ptp(a) == 0:
        return {"n": len(a), "stat": NAN, "p": NAN, "stationary": None}
    stat, p, lags, nobs, *_ = adfuller(a, autolag="AIC", result_object=False)
    return {
        "n": int(nobs),
        "stat": float(stat),
        "p": float(p),
        "lags": int(lags),
        "stationary": bool(p < _alpha()),
    }


def kpss(x: ArrayLike) -> dict[str, Any]:
    from statsmodels.tools.sm_exceptions import InterpolationWarning
    from statsmodels.tsa.stattools import kpss as _kpss

    a = _finite(x)
    if len(a) < int(config.load("ml")["evaluation"]["stationarity_min_obs"]) or np.ptp(a) == 0:
        return {"n": len(a), "stat": NAN, "p": NAN, "stationary": None}
    with warnings.catch_warnings():
        # KPSS p-values come from a table bounded at 0.01 and 0.10; outside it statsmodels
        # warns and returns the bound, which still decides the test correctly.
        warnings.simplefilter("ignore", InterpolationWarning)
        stat, p, lags, _ = _kpss(a, regression="c", nlags="auto", result_object=False)
    return {
        "n": len(a),
        "stat": float(stat),
        "p": float(p),
        "lags": int(lags),
        "stationary": bool(p >= _alpha()),
    }


def stationarity(x: ArrayLike) -> dict[str, Any]:
    """ADF and KPSS read together: stationary only if ADF rejects a unit root and KPSS does
    not reject stationarity; a unit root if the reverse; otherwise inconclusive."""
    a, k = adf(x), kpss(x)
    if a["stationary"] is None or k["stationary"] is None:
        verdict = "too short"
    elif a["stationary"] and k["stationary"]:
        verdict = "stationary"
    elif not a["stationary"] and not k["stationary"]:
        verdict = "unit root"
    else:
        verdict = "inconclusive"
    return {"adf": a, "kpss": k, "verdict": verdict}


# ------------------------------------------------------------------- residuals


def jarque_bera(resid: ArrayLike) -> dict[str, Any]:
    r = _finite(resid)
    if len(r) < 8:
        return {"n": len(r), "stat": NAN, "p": NAN, "normal": None}
    res = stats.jarque_bera(r)
    return {
        "n": len(r),
        "stat": float(res.statistic),
        "p": float(res.pvalue),
        "skew": float(stats.skew(r)),
        "excess_kurtosis": float(stats.kurtosis(r)),
        "normal": bool(res.pvalue >= _alpha()),
    }


def ljung_box(resid: ArrayLike, lags: int | None = None) -> dict[str, Any]:
    from statsmodels.stats.diagnostic import acorr_ljungbox

    r = _finite(resid)
    k = lags or min(10, len(r) // 5)
    if k < 1 or len(r) < 10 or np.ptp(r) == 0:
        return {"n": len(r), "lags": k, "stat": NAN, "p": NAN, "independent": None}
    out = acorr_ljungbox(r, lags=[k], return_df=True)
    p = float(out["lb_pvalue"].iloc[0])
    return {
        "n": len(r),
        "lags": int(k),
        "stat": float(out["lb_stat"].iloc[0]),
        "p": p,
        "independent": bool(p >= _alpha()),
    }


def breusch_pagan(resid: ArrayLike, x: pd.DataFrame | np.ndarray) -> dict[str, Any]:
    import statsmodels.api as sm
    from statsmodels.stats.diagnostic import het_breuschpagan

    r = np.asarray(resid, dtype=float)
    xa = np.asarray(x, dtype=float)
    if xa.ndim == 1:
        xa = xa[:, None]
    ok = np.isfinite(r) & np.isfinite(xa).all(axis=1)
    r, xa = r[ok], xa[ok]
    xa = xa[:, np.ptp(xa, axis=0) > 0] if len(xa) else xa
    if len(r) < xa.shape[1] + 10 or xa.shape[1] == 0:
        return {"n": len(r), "stat": NAN, "p": NAN, "constant_variance": None}
    lm, p, _, _ = het_breuschpagan(r, sm.add_constant(xa, has_constant="add"))
    return {"n": len(r), "stat": float(lm), "p": float(p), "constant_variance": bool(p >= _alpha())}


def vif(x: pd.DataFrame) -> dict[str, float]:
    """Variance inflation factor of each input: 1 / (1 - R²) of that input on the others.
    Above `ml.evaluation.vif_high` the input is largely a mix of the others."""
    d = x.astype(float).dropna()
    d = d.loc[:, d.std() > 0]
    if d.shape[1] < 2 or len(d) <= d.shape[1]:
        return dict.fromkeys(d.columns, NAN)
    out = {}
    for c in d.columns:
        others = d.drop(columns=c).to_numpy()
        design = np.column_stack([np.ones(len(d)), others])
        y = d[c].to_numpy()
        beta, *_ = np.linalg.lstsq(design, y, rcond=None)
        sse = float(np.sum((y - design @ beta) ** 2))
        sst = float(np.sum((y - y.mean()) ** 2))
        r2 = 1 - sse / sst if sst > 0 else 0.0
        out[str(c)] = float(1 / (1 - r2)) if r2 < 1 else float("inf")
    return out


# ----------------------------------------------------------------------- bands


def kupiec(misses: ArrayLike, expected_rate: float) -> dict[str, Any]:
    """Proportion-of-failures test: do misses (truth outside the band) occur at the rate the
    band promises (0.20 for an 80% band)?"""
    h = _finite(misses)
    n, x = len(h), float(h.sum())
    if n == 0:
        return {
            "n": 0,
            "misses": 0,
            "rate": NAN,
            "expected": expected_rate,
            "stat": NAN,
            "p": NAN,
            "correct_rate": None,
        }
    pi = x / n
    ll0 = xlogy(n - x, 1 - expected_rate) + xlogy(x, expected_rate)
    ll1 = xlogy(n - x, 1 - pi) + xlogy(x, pi)
    lr = float(max(-2 * (ll0 - ll1), 0.0))
    p = float(stats.chi2.sf(lr, 1))
    return {
        "n": n,
        "misses": int(x),
        "rate": pi,
        "expected": expected_rate,
        "stat": lr,
        "p": p,
        "correct_rate": bool(p >= _alpha()),
    }


def christoffersen(
    misses: ArrayLike, expected_rate: float, groups: ArrayLike | None = None
) -> dict[str, Any]:
    """Independence of misses: is a miss more likely right after a miss? Transitions are
    counted within each group (a fund's own sequence, in time order), then pooled. Also the
    conditional-coverage test, Kupiec plus independence, on two degrees of freedom."""
    h = np.asarray(misses, dtype=float)
    g = np.zeros(len(h)) if groups is None else pd.factorize(np.asarray(groups))[0]
    n = np.zeros((2, 2))
    for k in np.unique(g):
        seq = h[g == k]
        seq = seq[np.isfinite(seq)].astype(int)
        for a, b in itertools.pairwise(seq):
            n[a, b] += 1
    total = n.sum()
    if total == 0 or n[:, 1].sum() == 0 or n[:, 0].sum() == 0:
        return {
            "transitions": int(total),
            "stat": NAN,
            "p": NAN,
            "independent": None,
            "cc_stat": NAN,
            "cc_p": NAN,
        }
    p01 = n[0, 1] / max(n[0].sum(), 1)
    p11 = n[1, 1] / max(n[1].sum(), 1)
    p1 = n[:, 1].sum() / total
    ll0 = xlogy(n[0, 0] + n[1, 0], 1 - p1) + xlogy(n[0, 1] + n[1, 1], p1)
    ll1 = (
        xlogy(n[0, 0], 1 - p01)
        + xlogy(n[0, 1], p01)
        + xlogy(n[1, 0], 1 - p11)
        + xlogy(n[1, 1], p11)
    )
    lr_ind = float(max(-2 * (ll0 - ll1), 0.0))
    p = float(stats.chi2.sf(lr_ind, 1))
    uc = kupiec(h[np.isfinite(h)], expected_rate)
    cc = lr_ind + (uc["stat"] if np.isfinite(uc["stat"]) else 0.0)
    return {
        "transitions": int(total),
        "p_miss_after_hit": float(p01),
        "p_miss_after_miss": float(p11),
        "stat": lr_ind,
        "p": p,
        "independent": bool(p >= _alpha()),
        "cc_stat": float(cc),
        "cc_p": float(stats.chi2.sf(cc, 2)),
    }


# ------------------------------------------------------------------ comparison


def diebold_mariano(loss_challenger: ArrayLike, loss_incumbent: ArrayLike) -> dict[str, Any]:
    """One-sided test that the challenger's loss is lower, with the Newey-West variance of
    `ml.ladder.beats` (the frozen rule; that function decides, this one reports)."""
    from friction.ml.ladder import beats

    c, i = np.asarray(loss_challenger, dtype=float), np.asarray(loss_incumbent, dtype=float)
    ok = np.isfinite(c) & np.isfinite(i)
    c, i = np.abs(c[ok]), np.abs(i[ok])
    d = i - c
    n = len(d)
    if n < 10 or np.std(d) == 0:
        return {"n": n, "stat": NAN, "p": NAN, "relative_gain": NAN, "beats": False}
    lag = max(1, int(n ** (1 / 3)))
    dc = d - d.mean()
    gamma = [float(dc[k:] @ dc[: n - k]) / n for k in range(lag + 1)]
    var = gamma[0] + 2 * sum((1 - k / (lag + 1)) * gamma[k] for k in range(1, lag + 1))
    t = float(d.mean() / np.sqrt(max(var, 1e-18) / n))
    return {
        "n": n,
        "stat": t,
        "p": float(stats.norm.sf(t)),
        "relative_gain": float(d.mean() / i.mean()) if i.mean() > 0 else NAN,
        "beats": beats(c, i),
    }


def holm(pvalues: Mapping[str, float]) -> dict[str, float]:
    """Holm's step-down adjustment; NaN p-values stay NaN and do not count."""
    items = [(k, float(p)) for k, p in pvalues.items() if np.isfinite(p)]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    out = {k: NAN for k in pvalues}
    running = 0.0
    for rank, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - rank) * p))
        out[k] = running
    return out
