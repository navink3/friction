"""The model ladder for cross-sectional prediction.

Rungs are fitted in order on entity-grouped folds; a rung replaces the current choice only
if it beats it by the frozen rule (config/cutoffs.yaml, `beaten`): a one-sided
Diebold-Mariano test on absolute errors with p below the cut-off *and* a minimum relative
loss reduction. Otherwise the simpler rung stays.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import BaggingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from pe_model import config
from pe_model.backtest.splits import grouped_folds
from pe_model.ml.boosting import MonotoneQuantileBoost


class MedianRule:
    """Rung 1: the median target in the same group (e.g. sector and period), falling back
    to coarser groups and then the overall median. What practitioners actually use."""

    def __init__(self, keys: Sequence[str]) -> None:
        self.keys = list(keys)

    def fit(self, x: pd.DataFrame, y: np.ndarray) -> MedianRule:
        d = x[self.keys].assign(_y=y)
        self.tables = [d.groupby(self.keys[: i + 1])["_y"].median() for i in range(len(self.keys))]
        self.overall = float(np.median(y))
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        out = np.full(len(x), np.nan)
        for i in range(len(self.keys) - 1, -1, -1):
            keys = self.keys[: i + 1]
            idx = pd.MultiIndex.from_frame(x[keys]) if len(keys) > 1 else pd.Index(x[keys[0]])
            vals = self.tables[i].reindex(idx).to_numpy()
            out = np.where(np.isnan(out), vals, out)
        return np.where(np.isnan(out), self.overall, out)


@dataclass
class Rung:
    name: str
    make: Callable[[], Any]
    uses_numeric_only: bool = True
    min_rows: int = 0


@dataclass
class LadderResult:
    chosen: str
    scores: dict[str, float]  # mean absolute error out of sample, by rung
    beaten_by: dict[str, str] = field(default_factory=dict)  # rung -> rung it beat
    oos: pd.DataFrame = field(default_factory=pd.DataFrame)  # out-of-sample predictions


def settings() -> dict[str, Any]:
    """The ladder's settings (config/ml.yaml, `ladder`; D-32)."""
    s: dict[str, Any] = config.load("ml")["ladder"]
    return s


def build(name: str, s: Mapping[str, Any], monotone: Sequence[int]) -> Any:
    """The tree, bagging, forest, boosting or network rung with settings `s`; the search
    (`evaluate/search.py`) builds its candidates here too, so both fit the same models."""
    rs = int(settings()["random_state"])
    if name == "tree":
        return DecisionTreeRegressor(
            min_samples_leaf=s["min_samples_leaf"], max_depth=s.get("max_depth"), random_state=rs
        )
    if name == "bagging":
        return BaggingRegressor(
            DecisionTreeRegressor(min_samples_leaf=s["min_samples_leaf"]),
            n_estimators=s["n_estimators"],
            max_samples=s.get("max_samples", 1.0),
            random_state=rs,
        )
    if name == "forest":
        return RandomForestRegressor(
            n_estimators=s["n_estimators"],
            min_samples_leaf=s["min_samples_leaf"],
            max_features=s.get("max_features", 1.0),
            random_state=rs,
            n_jobs=1,
        )
    if name == "boosting":
        return MonotoneQuantileBoost(
            alpha=0.5, monotone_constraints=monotone, random_state=rs, **dict(s)
        )
    if name == "network":
        from pe_model.ml.network import FeedForwardEnsemble

        return FeedForwardEnsemble(**{**dict(s), "hidden": tuple(s["hidden"])})
    raise ValueError(name)


def rungs(monotone: Sequence[int], n_rows: int) -> list[Rung]:
    cut = config.load("cutoffs")["model_selection"]
    m = settings()
    ra, en, it = m["ridge_alphas"], m["elastic_net"], int(m["linear_max_iter"])
    alphas = np.logspace(ra["log10_from"], ra["log10_to"], int(ra["n"]))
    out = [
        Rung("ols", lambda: LinearRegression()),
        Rung("ridge", lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))),
        Rung(
            "lasso",
            lambda: make_pipeline(
                StandardScaler(), LassoCV(alphas=int(m["lasso_n_alphas"]), max_iter=it)
            ),
        ),
        Rung(
            "elastic_net",
            lambda: make_pipeline(
                StandardScaler(),
                ElasticNetCV(
                    l1_ratio=list(en["l1_ratio"]), alphas=int(en["n_alphas"]), max_iter=it
                ),
            ),
        ),
    ]
    out += [
        Rung(n, partial(build, n, m[n], monotone))
        for n in ("tree", "bagging", "forest", "boosting")
    ]
    if n_rows >= cut["multiples_network_min_company_periods"]:
        out.append(Rung("network", partial(build, "network", m["network"], monotone)))
    return out


def beats(challenger: np.ndarray, incumbent: np.ndarray) -> bool:
    """One-sided Diebold-Mariano on absolute errors, plus the minimum improvement."""
    rule = config.load("cutoffs")["beaten"]
    d = np.abs(incumbent) - np.abs(challenger)
    n = len(d)
    if n < 10 or np.std(d) == 0:
        return False
    # Newey-West variance with a small lag window for overlapping folds.
    lag = max(1, int(n ** (1 / 3)))
    dc = d - d.mean()
    gamma = [float(dc[k:] @ dc[: n - k]) / n for k in range(lag + 1)]
    var = gamma[0] + 2 * sum((1 - k / (lag + 1)) * gamma[k] for k in range(1, lag + 1))
    t = d.mean() / np.sqrt(max(var, 1e-18) / n)
    p = 1 - stats.norm.cdf(t)
    gain = d.mean() / np.abs(incumbent).mean()
    return bool(p < rule["diebold_mariano_p_below"] and gain >= rule["min_relative_loss_reduction"])


def climb(
    x: pd.DataFrame,
    y: np.ndarray,
    groups: pd.Series,
    numeric: Sequence[str],
    median_keys: Sequence[str],
    monotone: Sequence[int],
    k: int | None = None,
    seed: int | None = None,
    make_rungs: Callable[[Sequence[int], int], list[Rung]] | None = None,
) -> LadderResult:
    """Fit every rung on grouped folds and choose by the beaten rule, simplest first.
    `make_rungs` replaces the frozen rungs (`rungs`) for a challenger design (D-37)."""
    k = int(settings()["folds"]) if k is None else k
    seed = int(settings()["random_state"]) if seed is None else seed
    folds = list(grouped_folds(groups, k=k, seed=seed))
    preds: dict[str, np.ndarray] = {}
    preds["median_rule"] = _oos(lambda: MedianRule(median_keys), x, y, folds, numeric=None)
    for r in (make_rungs or rungs)(monotone, len(x)):
        preds[r.name] = _oos(r.make, x, y, folds, numeric=numeric)
    stack_corr = config.load("cutoffs")["model_selection"]["stack_max_error_correlation"]
    if "boosting" in preds and "network" in preds:
        e_b, e_n = preds["boosting"] - y, preds["network"] - y
        if float(np.corrcoef(e_b, e_n)[0, 1]) < stack_corr:  # rung 8, only if weakly correlated
            preds["stack"] = 0.5 * (preds["boosting"] + preds["network"])
    errors = {name: p - y for name, p in preds.items()}
    scores = {name: float(np.mean(np.abs(e))) for name, e in errors.items()}
    chosen = "median_rule"
    beaten: dict[str, str] = {}
    for name in preds:
        if name == "median_rule":
            continue
        if beats(errors[name], errors[chosen]):
            beaten[name] = chosen
            chosen = name
    oos = pd.DataFrame(preds, index=x.index).assign(y=y)
    return LadderResult(chosen, scores, beaten, oos)


def _oos(
    make: Callable[[], Any],
    x: pd.DataFrame,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    numeric: Sequence[str] | None,
) -> np.ndarray:
    out = np.full(len(y), np.nan)
    for train, test in folds:
        model = make()
        xt = x.iloc[train] if numeric is None else x.iloc[train][list(numeric)].to_numpy()
        xs = x.iloc[test] if numeric is None else x.iloc[test][list(numeric)].to_numpy()
        model.fit(xt, y[train])
        out[test] = np.asarray(model.predict(xs), dtype=float).ravel()
    return out
