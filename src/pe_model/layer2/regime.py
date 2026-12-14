"""Two-state Markov regime model: calm and stressed markets.

Fitted on month-end high-yield spreads known at the snapshot (mean and variance switch).
The *filtered* probability of the stressed state at the last month is the feature: the
smoothed probability would use later months and leak.
"""

from __future__ import annotations

import warnings
from functools import lru_cache

import numpy as np

from pe_model.store import Snapshot


@lru_cache(maxsize=4096)
def _fit(values: tuple[float, ...]) -> float:
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

    y = 100.0 * np.asarray(values)  # percent: better conditioned for the optimiser
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            res = MarkovRegression(y, k_regimes=2, switching_variance=True).fit(disp=False)
        except Exception:
            return float("nan")  # no fit: the feature is imputed with its missing flag
    probs = np.asarray(res.filtered_marginal_probabilities)
    means = np.asarray(res.params[2:4]) if len(res.params) >= 4 else np.array([0.0, 1.0])
    stressed = int(np.argmax(means))
    return float(probs[-1, stressed])


def stress_probability(snap: Snapshot, min_months: int = 60) -> float:
    hy = snap.series("SPRD-HY", "level")
    if hy.empty:
        return float("nan")
    monthly = hy.resample("ME").last().dropna()
    if len(monthly) < min_months:
        return float("nan")
    return _fit(tuple(np.round(monthly.to_numpy(), 6)))
