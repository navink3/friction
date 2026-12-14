"""Accuracy measures for every learned model.

Regression errors are `prediction - truth`, or `prediction / truth - 1` with `relative`
(the convention of `backtest.metrics.with_errors`). Classification takes a 0/1 outcome and
a predicted probability; a probability becomes a call at a threshold, which may differ row
by row (each fold's own training base rate, in `evaluate.classifiers`). A measure that
cannot be computed (no rows, one class only) is NaN, never an exception, so a thin dataset
still gives a report, and the report says what was missing.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn import metrics as skm

from pe_model import config

NAN = float("nan")


def _cfg() -> dict[str, Any]:
    cfg: dict[str, Any] = config.load("ml")["evaluation"]
    return cfg


def _div(a: float, b: float) -> float:
    return float(a) / float(b) if b else NAN


# ------------------------------------------------------------------ regression


def errors(y: ArrayLike, pred: ArrayLike, relative: bool = False) -> np.ndarray:
    y_a, p_a = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    if relative:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(y_a != 0, p_a / y_a - 1.0, np.nan)
    return p_a - y_a


def regression(
    y: ArrayLike,
    pred: ArrayLike,
    relative: bool = False,
    benchmark: ArrayLike | None = None,
) -> dict[str, float]:
    """Point accuracy of `pred` against `y`; with `benchmark`, also R² against it.

    `r2` is the usual 1 - SSE / SST (SST around the mean of the scored truths). With a
    benchmark, `r2_vs_benchmark` = 1 - SSE(model) / SSE(benchmark): positive means the
    model beats it (the out-of-sample R² against the median rule).
    """
    y_a, p_a = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    ok = np.isfinite(y_a) & np.isfinite(p_a)
    if relative:
        ok &= y_a != 0
    e = errors(y_a[ok], p_a[ok], relative)
    n = int(ok.sum())
    out: dict[str, float] = {"n": n}
    if n == 0:
        return out | {k: NAN for k in ("mae", "rmse", "median_abs", "mean_signed", "r2")}
    out["mae"] = float(np.mean(np.abs(e)))
    out["rmse"] = float(np.sqrt(np.mean(e**2)))
    out["median_abs"] = float(np.median(np.abs(e)))
    out["mean_signed"] = float(np.mean(e))
    resid = p_a[ok] - y_a[ok]
    sst = float(np.sum((y_a[ok] - y_a[ok].mean()) ** 2))
    out["r2"] = 1.0 - float(np.sum(resid**2)) / sst if sst > 0 else NAN
    for w in _cfg()["within"]:
        # A hair of tolerance: 105 / 100 - 1 is 0.050000000000000044 in floating point.
        out[f"within_{round(100 * w)}"] = float(np.mean(np.abs(e) <= w + 1e-12))
    if benchmark is not None:
        b_a = np.asarray(benchmark, dtype=float)
        both = ok & np.isfinite(b_a)
        sse_b = float(np.sum((b_a[both] - y_a[both]) ** 2))
        sse_m = float(np.sum((p_a[both] - y_a[both]) ** 2))
        out["r2_vs_benchmark"] = 1.0 - sse_m / sse_b if sse_b > 0 else NAN
    return out


# ------------------------------------------------------------- classification


def confusion(
    actual: ArrayLike, predicted: ArrayLike, labels: Sequence[Any] | None = None
) -> pd.DataFrame:
    """Counts with actual classes as rows and predicted classes as columns; every label in
    `labels` appears, with zeros where nothing fell."""
    a = pd.Series(np.asarray(actual), name="actual")
    p = pd.Series(np.asarray(predicted), name="predicted")
    keep = a.notna() & p.notna()
    a, p = a[keep], p[keep]
    if labels is None:
        labels = sorted(set(a) | set(p), key=str)
    table = pd.crosstab(a, p).reindex(index=list(labels), columns=list(labels), fill_value=0)
    return table.fillna(0).astype(int).rename_axis(index="actual", columns="predicted")


def binary(y: ArrayLike, prob: ArrayLike, threshold: ArrayLike = 0.5) -> dict[str, Any]:
    """Every measure of a probability classifier on a 0/1 outcome.

    The call is positive when the probability is above `threshold` (one value, or one per
    row), so a forecast of exactly the threshold, such as the base rate itself, calls
    nothing positive. Brier skill is against always forecasting the base rate of the
    scored rows.
    """
    y_a = np.asarray(y, dtype=float)
    p_a = np.asarray(prob, dtype=float)
    thr = np.broadcast_to(np.asarray(threshold, dtype=float), y_a.shape)
    ok = np.isfinite(y_a) & np.isfinite(p_a) & np.isfinite(thr)
    y_i, p_a, thr = y_a[ok].astype(int), np.clip(p_a[ok], 0.0, 1.0), thr[ok]
    n, pos = len(y_i), int(y_i.sum())
    call = (p_a > thr).astype(int)
    tp = int(((call == 1) & (y_i == 1)).sum())
    tn = int(((call == 0) & (y_i == 0)).sum())
    fp = int(((call == 1) & (y_i == 0)).sum())
    fn = int(((call == 0) & (y_i == 1)).sum())
    recall, specificity = _div(tp, tp + fn), _div(tn, tn + fp)
    precision = _div(tp, tp + fp)
    both = 0 < pos < n
    base = _div(pos, n)
    brier = float(np.mean((p_a - y_i) ** 2)) if n else NAN
    brier_base = base * (1 - base) if n else NAN
    return {
        "n": n,
        "positives": pos,
        "base_rate": base,
        "threshold": float(np.mean(thr)) if n else NAN,
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "accuracy": _div(tp + tn, n),
        "balanced_accuracy": (recall + specificity) / 2 if both else NAN,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": _div(2 * precision * recall, precision + recall)
        if np.isfinite(precision) and np.isfinite(recall)
        else NAN,
        "roc_auc": float(skm.roc_auc_score(y_i, p_a)) if both else NAN,
        "pr_auc": float(skm.average_precision_score(y_i, p_a)) if both else NAN,
        "brier": brier,
        "brier_skill": 1.0 - brier / brier_base if both else NAN,
        "log_loss": float(skm.log_loss(y_i, np.clip(p_a, 1e-12, 1 - 1e-12), labels=[0, 1]))
        if n
        else NAN,
    }


def multiclass(actual: ArrayLike, predicted: ArrayLike, labels: Sequence[Any]) -> dict[str, Any]:
    """Confusion matrix and per-class precision, recall and F1 for labelled calls."""
    cm = confusion(actual, predicted, labels)
    m = cm.to_numpy()
    n = int(m.sum())
    per: dict[str, dict[str, float]] = {}
    recalls = []
    for i, lab in enumerate(labels):
        tp, actual_n, called_n = m[i, i], m[i, :].sum(), m[:, i].sum()
        p, r = _div(tp, called_n), _div(tp, actual_n)
        per[str(lab)] = {
            "n": float(actual_n),
            "precision": p,
            "recall": r,
            "f1": _div(2 * p * r, p + r) if np.isfinite(p) and np.isfinite(r) else NAN,
        }
        if actual_n:
            recalls.append(r)
    f1s = [v["f1"] for v in per.values() if v["n"] and np.isfinite(v["f1"])]
    a = pd.Series(np.asarray(actual)).astype(str)
    p_s = pd.Series(np.asarray(predicted)).astype(str)
    return {
        "n": n,
        "labels": [str(x) for x in labels],
        "matrix": m.tolist(),
        "accuracy": _div(np.trace(m), n),
        "balanced_accuracy": float(np.mean(recalls)) if recalls else NAN,
        "macro_f1": float(np.mean(f1s)) if f1s else NAN,
        "kappa": float(skm.cohen_kappa_score(a, p_s)) if n and len(set(a)) > 1 else NAN,
        "per_class": per,
    }


def calibration_table(y: ArrayLike, prob: ArrayLike, bins: int | None = None) -> dict[str, Any]:
    """Predicted probability against the observed rate, in bins of equal count (rare
    events crowd the bottom bins of an equal-width grid). `ece` is the expected
    calibration error: the count-weighted mean gap between the two."""
    y_a, p_a = np.asarray(y, dtype=float), np.asarray(prob, dtype=float)
    ok = np.isfinite(y_a) & np.isfinite(p_a)
    y_a, p_a = y_a[ok], p_a[ok]
    k = int(bins or _cfg()["calibration_bins"])
    if len(y_a) < k:
        return {"bins": [], "ece": NAN}
    edges = np.unique(np.quantile(p_a, np.linspace(0, 1, k + 1)))
    which = np.clip(np.searchsorted(edges, p_a, side="right") - 1, 0, max(len(edges) - 2, 0))
    rows, ece = [], 0.0
    for b in range(max(len(edges) - 1, 1)):
        sel = which == b
        if not sel.any():
            continue
        mp, ob = float(p_a[sel].mean()), float(y_a[sel].mean())
        rows.append(
            {
                "lo": float(edges[b]),
                "hi": float(edges[min(b + 1, len(edges) - 1)]),
                "n": int(sel.sum()),
                "mean_prob": mp,
                "observed": ob,
            }
        )
        ece += sel.sum() / len(y_a) * abs(mp - ob)
    return {"bins": rows, "ece": float(ece)}
