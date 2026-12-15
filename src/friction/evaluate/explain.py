"""SHAP values: per prediction, for the tree and network rungs.

For one fitted rung and the rows it predicts, `explain` returns each feature's SHAP value
and the base value; for every row, the base value plus the row's SHAP values equals the
model's prediction (`additivity_error` measures the gap, and the evaluation reports it).

| Rung | Explainer | Exact |
|---|---|---|
| tree, forest | `shap.TreeExplainer` on the fitted model | yes |
| bagging | TreeExplainer on each member, averaged (the bag's prediction is their mean) | yes |
| boosting | TreeExplainer on the LightGBM booster, the starting quantile added to the base | yes |
| network, stack | `shap.KernelExplainer` on `predict`, over sampled training rows | by design |

OLS, ridge, lasso, the elastic net and the median rule are not explained this way: a
linear model's coefficients and the median rule's table are their own explanation.

`explain_ladder` refits each ladder table's chosen rung on its training window at the lock
and explains its validation rows. The output record's `shap` field is filled only when
the valuation engine passes these values on, which needs an amendment to frozen code
(`output/records.py`, `engine/replay.py`): a separate decision, not made here (D-36).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from friction import config
from friction.evaluate.datasets import LadderData, Windows
from friction.ml.ladder import climb, rungs

EXPLAINED = {"tree", "forest", "bagging", "boosting", "network", "stack"}


def _cfg() -> dict[str, Any]:
    cfg: dict[str, Any] = config.load("ml")["evaluation"]
    return cfg


def _tree(model: Any, x: np.ndarray) -> tuple[np.ndarray, float]:
    import shap

    ex = shap.TreeExplainer(model)
    values = np.asarray(ex.shap_values(x, check_additivity=False), dtype=float)
    return values.reshape(len(x), -1), float(np.ravel(ex.expected_value)[0])


def _bagging(model: Any, x: np.ndarray) -> tuple[np.ndarray, float]:
    total, base = np.zeros(x.shape), 0.0
    for est, feats in zip(model.estimators_, model.estimators_features_, strict=True):
        v, b = _tree(est, x[:, feats])
        total[:, feats] += v
        base += b
    n = len(model.estimators_)
    return total / n, base / n


def _boosting(model: Any, x: np.ndarray) -> tuple[np.ndarray, float]:
    if model.fallback_:
        return np.zeros(x.shape), float(model.init_)
    v, b = _tree(model.booster_.booster_, x)
    return v, b + float(model.init_)


def _kernel(model: Any, x: np.ndarray, background: np.ndarray) -> tuple[np.ndarray, float]:
    import shap

    n_bg = int(_cfg()["shap_kernel_background"])
    bg = shap.sample(background, min(n_bg, len(background)), random_state=0)
    ex = shap.KernelExplainer(lambda a: np.asarray(model.predict(a), dtype=float).ravel(), bg)
    values = np.asarray(ex.shap_values(x, silent=True), dtype=float).reshape(len(x), -1)
    return values, float(np.ravel(ex.expected_value)[0])


def explain(
    rung: str, model: Any, x: np.ndarray, background: np.ndarray, features: list[str]
) -> tuple[pd.DataFrame, np.ndarray]:
    """SHAP values (one column per feature) and the base value of each row."""
    x = np.asarray(x, dtype=float)
    if rung in ("tree", "forest"):
        v, b = _tree(model, x)
    elif rung == "bagging":
        v, b = _bagging(model, x)
    elif rung == "boosting":
        v, b = _boosting(model, x)
    elif rung in ("network", "stack"):
        v, b = _kernel(model, x, np.asarray(background, dtype=float))
    else:
        raise ValueError(f"{rung} is not a tree or network rung")
    return pd.DataFrame(v, columns=features), np.full(len(x), b)


def additivity_error(values: pd.DataFrame, base: np.ndarray, prediction: np.ndarray) -> float:
    """Largest gap between base + SHAP values and the prediction, over the rows."""
    if not len(values):
        return 0.0
    gap = base + values.to_numpy().sum(axis=1) - np.asarray(prediction, dtype=float)
    return float(np.max(np.abs(gap)))


class _Stack:
    def __init__(self, members: list[Any]) -> None:
        self.members = members

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.mean([np.asarray(m.predict(x), dtype=float).ravel() for m in self.members], 0)


def explain_ladder(data: LadderData, w: Windows) -> dict[str, Any]:
    """The chosen rung of one ladder table, fitted on its training window and explained on
    its validation window (the latest `shap_max_rows` rows)."""
    seg = w.label(data.as_of).to_numpy()
    tr, va = data.subset(seg == "train"), data.subset(seg == "validation")
    if len(tr.y) < 20 or not len(va.y):
        return {"not_testable": f"{len(tr.y)} training and {len(va.y)} validation rows"}
    chosen = climb(tr.x, tr.y, tr.groups, data.numeric, data.median_keys, data.monotone).chosen
    if chosen not in EXPLAINED:
        return {"chosen": chosen, "explained": False, "reason": "not a tree or network rung"}
    made = {r.name: r.make for r in rungs(data.monotone, len(tr.y))}
    xt = tr.x[data.numeric].to_numpy(dtype=float)
    names = ["boosting", "network"] if chosen == "stack" else [chosen]
    members = [made[n]().fit(xt, tr.y) for n in names]
    model = members[0] if len(members) == 1 else _Stack(members)
    keep = va.as_of.sort_values().index[-int(_cfg()["shap_max_rows"]) :]
    xv = va.x.loc[keep, data.numeric].to_numpy(dtype=float)
    values, base = explain(chosen, model, xv, xt, list(data.numeric))
    pred = np.asarray(model.predict(xv), dtype=float).ravel()
    rows = pd.DataFrame(
        {"group": va.groups.loc[keep].to_numpy(), "as_of": va.as_of.loc[keep].to_numpy()}
    )
    table = pd.concat([rows, values.add_prefix("shap.")], axis=1)
    table["base"], table["prediction"] = base, pred
    importance = values.abs().mean().sort_values(ascending=False)
    return {
        "chosen": chosen,
        "explained": True,
        "rows": len(values),
        "additivity_error": additivity_error(values, base, pred),
        "mean_abs_shap": {str(k): float(v) for k, v in importance.items()},
        "values": table,
    }
