"""Classifiers (D-33): exits, write-offs, non-accrual, down rounds and
fund trades, each scored with a confusion matrix against its benchmark.

Each task climbs the same ladder as the regression models, simplest first:

    base rate, logit, penalised logit, tree, bagging, forest, boosting, network

(the network only above `ml.classifiers.network_min_rows`). A rung replaces the current
one only if it beats it on Brier loss by the frozen `cutoffs.beaten` rule, on grouped
out-of-fold predictions over the training window. The chosen rung is then compared with
the task's benchmark on the validation window; beating it there makes the classifier
eligible for adoption, which is a separate, logged decision (D-35). No classifier probability
enters a valuation.

Every learned rung: median imputation with missing flags; standardised and
winsorised inputs for the linear models and the network only; class weights for rare
outcomes, or SMOTE inside each training fold when `ml.classifiers.imbalance` is `smote`;
probabilities calibrated on inner grouped folds of the training rows (isotonic once the
rarer class is large enough, Platt below). A probability above the training base rate is
called positive.

A task is "not testable" with too few training rows, positive cases, or companies (or
managers) among the positives: a default reported over several quarters is one event.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from pe_model import config
from pe_model.backtest.splits import grouped_folds
from pe_model.evaluate.datasets import Windows
from pe_model.evaluate.insample import overfit
from pe_model.evaluate.metrics import binary, calibration_table
from pe_model.evaluate.stat_tests import diebold_mariano
from pe_model.evaluate.tasks import Task, all_tasks
from pe_model.ml.ladder import beats
from pe_model.store import Snapshot

RUNGS = ["base_rate", "logit", "penalised_logit", "tree", "bagging", "forest", "boosting"]
LINEAR = {"logit", "penalised_logit", "network"}


def _cfg() -> dict[str, Any]:
    cfg: dict[str, Any] = config.load("ml")["classifiers"]
    return cfg


# --------------------------------------------------------------- benchmarks


class BaseRate:
    def fit(self, x: pd.DataFrame, y: np.ndarray, groups: pd.Series | None = None) -> BaseRate:
        self.p = float(np.mean(y)) if len(y) else float("nan")
        return self

    def proba(self, x: pd.DataFrame) -> np.ndarray:
        return np.full(len(x), self.p)


class GroupRate:
    """The training rate within each group (a loan grade), shrunk toward the base rate by
    `prior_rows` rows of it; an unseen group gets the base rate."""

    def __init__(self, key: str, prior_rows: float) -> None:
        self.key, self.prior = key, prior_rows

    def fit(self, x: pd.DataFrame, y: np.ndarray, groups: pd.Series | None = None) -> GroupRate:
        self.base = float(np.mean(y))
        d = pd.DataFrame({"k": x[self.key].astype(str).to_numpy(), "y": y})
        g = d.groupby("k")["y"].agg(["sum", "count"])
        self.rates = (g["sum"] + self.prior * self.base) / (g["count"] + self.prior)
        return self

    def proba(self, x: pd.DataFrame) -> np.ndarray:
        r = x[self.key].astype(str).map(self.rates).astype(float)
        return np.asarray(r.fillna(self.base), dtype=float)


class ColumnProbability:
    """A probability already computed from structure (the Merton default probability);
    the base rate where it is missing."""

    def __init__(self, column: str) -> None:
        self.column = column

    def fit(
        self, x: pd.DataFrame, y: np.ndarray, groups: pd.Series | None = None
    ) -> ColumnProbability:
        self.base = float(np.mean(y))
        return self

    def proba(self, x: pd.DataFrame) -> np.ndarray:
        p = x[self.column].astype(float).fillna(self.base).clip(0.0, 1.0)
        return np.asarray(p, dtype=float)


class SelectionLogit:
    """The frozen Heckman first step (`layer2.required_return.selection_model`): a logit
    of trading on age, log size and the high-yield spread."""

    COLS = ("age", "log_size", "hy")

    def fit(
        self, x: pd.DataFrame, y: np.ndarray, groups: pd.Series | None = None
    ) -> SelectionLogit:
        from pe_model.layer2.required_return import selection_model

        self.base = float(np.mean(y))
        self.medians = x[list(self.COLS)].median()
        self.model = selection_model(x[list(self.COLS)].assign(traded=y.astype(int)))
        return self

    def proba(self, x: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            return np.full(len(x), self.base)
        return np.asarray(self.model.predict_proba(x[list(self.COLS)].fillna(self.medians))[:, 1])


def benchmark_model(task: Task) -> Callable[[], Any]:
    kind = task.benchmark
    if kind == "structural":
        return lambda: ColumnProbability("structural_pd")
    if kind == "grade":
        return lambda: GroupRate("grade", float(_cfg()["group_rate_prior_rows"]))
    if kind == "selection_logit":
        return SelectionLogit
    return BaseRate


# -------------------------------------------------------------- learned rungs


def _winsorise(x: np.ndarray, z: float) -> np.ndarray:
    return np.clip(x, -z, z)


def estimator(name: str, cfg: dict[str, Any]) -> Any:
    rs = int(cfg["random_state"])
    weight = None if cfg["imbalance"] == "smote" else "balanced"
    if name == "logit":
        return LogisticRegression(C=float(cfg["logit_c"]), class_weight=weight, max_iter=5000)
    if name == "penalised_logit":
        # The penalty is chosen on stratified inner folds of the training fold.
        return LogisticRegressionCV(
            Cs=int(cfg["penalised_logit_cs"]),
            cv=3,
            l1_ratios=(0.0,),
            class_weight=weight,
            scoring="neg_brier_score",
            max_iter=5000,
            use_legacy_attributes=False,
        )
    if name == "tree":
        return DecisionTreeClassifier(
            min_samples_leaf=cfg["tree"]["min_samples_leaf"], class_weight=weight, random_state=rs
        )
    if name == "bagging":
        return BaggingClassifier(
            DecisionTreeClassifier(
                min_samples_leaf=cfg["bagging"]["min_samples_leaf"], class_weight=weight
            ),
            n_estimators=cfg["bagging"]["n_estimators"],
            random_state=rs,
        )
    if name == "forest":
        return RandomForestClassifier(
            n_estimators=cfg["forest"]["n_estimators"],
            min_samples_leaf=cfg["forest"]["min_samples_leaf"],
            class_weight=weight,
            random_state=rs,
            n_jobs=1,
        )
    if name == "boosting":
        import lightgbm

        b = cfg["boosting"]
        return lightgbm.LGBMClassifier(
            n_estimators=b["n_estimators"],
            learning_rate=b["learning_rate"],
            num_leaves=b["num_leaves"],
            min_child_samples=b["min_child_samples"],
            class_weight=weight,
            random_state=rs,
            deterministic=True,
            force_row_wise=True,
            verbose=-1,
        )
    if name == "network":
        from pe_model.evaluate.nets import ClassifierEnsemble

        n = dict(cfg["network"])
        n["hidden"] = tuple(n["hidden"])
        return ClassifierEnsemble(**n, balanced=weight is not None)
    raise ValueError(name)


def pipeline(name: str, cfg: dict[str, Any], n_positive: int) -> Any:
    """Imputation with missing flags, scaling and winsorising for linear models and the
    network, SMOTE inside the fit when configured, then the estimator."""
    steps: list[tuple[str, Any]] = [
        ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True))
    ]
    if name in LINEAR:
        z = float(config.load("layer2")["winsorise_z"])
        steps += [
            ("scale", StandardScaler()),
            ("winsorise", FunctionTransformer(_winsorise, kw_args={"z": z})),
        ]
    if cfg["imbalance"] == "smote" and n_positive >= 2:
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ResamplingPipeline

        k = min(int(cfg["smote_k_neighbors"]), n_positive - 1)
        steps.append(("smote", SMOTE(k_neighbors=k, random_state=int(cfg["random_state"]))))
        steps.append(("model", estimator(name, cfg)))
        return ResamplingPipeline(steps)
    steps.append(("model", estimator(name, cfg)))
    return Pipeline(steps)


class Learned:
    """One learned rung with its probability calibration, fitted on grouped inner folds of
    the rows it is given (so calibration never sees a row its model was trained on)."""

    def __init__(self, name: str, numeric: list[str]) -> None:
        self.name, self.numeric = name, numeric

    def _fit_one(self, x: np.ndarray, y: np.ndarray) -> Any:
        cfg = _cfg()
        return pipeline(self.name, cfg, int(y.sum())).fit(x, y)

    def fit(self, x: pd.DataFrame, y: np.ndarray, groups: pd.Series) -> Learned:
        cfg = _cfg()
        xa = x[self.numeric].to_numpy(dtype=float)
        y = np.asarray(y, dtype=int)
        self.const: float | None = None
        self.cal: Any = None
        if len(np.unique(y)) < 2:
            self.const = float(np.mean(y)) if len(y) else float("nan")
            return self
        cal = cfg["calibration"]
        raw = np.full(len(y), np.nan)
        k = min(int(cal["inner_folds"]), int(groups.nunique()))
        if k >= 2:
            for tr, te in grouped_folds(groups.reset_index(drop=True), k=k, seed=0):
                if len(np.unique(y[tr])) < 2:
                    raw[te] = float(np.mean(y[tr]))
                    continue
                raw[te] = self._fit_one(xa[tr], y[tr]).predict_proba(xa[te])[:, 1]
        self.model = self._fit_one(xa, y)
        ok = np.isfinite(raw)
        if ok.sum() >= 10 and len(np.unique(y[ok])) == 2:
            minority = int(min(y[ok].sum(), (1 - y[ok]).sum()))
            if minority >= int(cal["isotonic_min_minority"]):
                self.method = "isotonic"
                self.cal = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
                self.cal.fit(raw[ok], y[ok])
            else:
                self.method = "platt"
                self.cal = LogisticRegression(C=1e6, max_iter=1000)
                self.cal.fit(_logit(raw[ok])[:, None], y[ok])
        return self

    def proba(self, x: pd.DataFrame) -> np.ndarray:
        if self.const is not None:
            return np.full(len(x), self.const)
        raw = self.model.predict_proba(x[self.numeric].to_numpy(dtype=float))[:, 1]
        if self.cal is None:
            return np.asarray(raw, dtype=float)
        if isinstance(self.cal, IsotonicRegression):
            return np.asarray(self.cal.predict(raw), dtype=float)
        return np.asarray(self.cal.predict_proba(_logit(raw)[:, None])[:, 1], dtype=float)


def _logit(p: np.ndarray) -> np.ndarray:
    q = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.asarray(np.log(q / (1 - q)))


def rungs(task: Task, n_train: int) -> list[tuple[str, Callable[[], Any]]]:
    names = list(RUNGS)
    if n_train >= int(_cfg()["network_min_rows"]):
        names.append("network")
    out: list[tuple[str, Callable[[], Any]]] = [("base_rate", BaseRate)]
    for name in names[1:]:
        out.append((name, partial(Learned, name, task.numeric)))
    return out


# ------------------------------------------------------------------ scoring


def _score(
    make: Callable[[], Any],
    x: pd.DataFrame,
    y: np.ndarray,
    g: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
    x_va: pd.DataFrame,
    y_va: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    oof, thr = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for tr, te in folds:
        m = make().fit(x.iloc[tr], y[tr], g.iloc[tr])
        oof[te] = m.proba(x.iloc[te])
        thr[te] = float(np.mean(y[tr]))
    model = make().fit(x, y, g)
    base = float(np.mean(y))
    p_in = model.proba(x)
    p_va = model.proba(x_va) if len(x_va) else np.array([])
    report: dict[str, Any] = {
        "in_sample": binary(y, p_in, base),
        "cross_validated": binary(y, oof, thr),
        "validation": binary(y_va, p_va, base) if len(y_va) else None,
    }
    report["calibration"] = (
        calibration_table(y_va, p_va) if len(y_va) else calibration_table(y, oof)
    )
    report["overfit"] = overfit(report["in_sample"]["brier"], report["cross_validated"]["brier"])
    return report, oof, p_va


def evaluate_task(task: Task, w: Windows) -> dict[str, Any]:
    cfg = _cfg()
    seg = w.label(task.as_of).to_numpy()
    tr, va = seg == "train", seg == "validation"
    y_tr, y_va = task.y[tr], task.y[va]
    pos_groups = int(task.groups[tr][y_tr == 1].nunique())
    out: dict[str, Any] = {
        "description": task.description,
        "benchmark": task.benchmark,
        "note": task.note,
        "counts": {
            "rows": len(task.y),
            "train": int(tr.sum()),
            "train_positive": int(y_tr.sum()),
            "train_positive_groups": pos_groups,
            "validation": int(va.sum()),
            "validation_positive": int(y_va.sum()),
        },
    }
    need_pos, need_rows = int(cfg["min_positives"]), int(cfg["min_rows"])
    need_groups = int(cfg["min_positive_groups"])
    if y_tr.sum() < need_pos or len(y_tr) < need_rows or pos_groups < need_groups:
        out["not_testable"] = (
            f"{int(y_tr.sum())} positive cases from {pos_groups} groups in {len(y_tr)}"
            f" training rows; needs {need_pos} cases from {need_groups} groups and"
            f" {need_rows} rows"
        )
        return out
    x_tr = task.x[tr].reset_index(drop=True)
    x_va = task.x[va].reset_index(drop=True)
    g_tr = task.groups[tr].reset_index(drop=True)
    k = min(int(cfg["folds"]), int(g_tr.nunique()))
    folds = list(grouped_folds(g_tr, k=k, seed=int(cfg["random_state"])))
    models: dict[str, Any] = {}
    oof: dict[str, np.ndarray] = {}
    val: dict[str, np.ndarray] = {}
    for name, make in [("benchmark", benchmark_model(task)), *rungs(task, len(y_tr))]:
        models[name], oof[name], val[name] = _score(make, x_tr, y_tr, g_tr, folds, x_va, y_va)
    chosen, climb = "base_rate", []
    for name in [n for n in models if n not in ("benchmark", "base_rate")]:
        won = beats((oof[name] - y_tr) ** 2, (oof[chosen] - y_tr) ** 2)
        climb.append({"rung": name, "against": chosen, "beats": won})
        if won:
            chosen = name
    out.update(models=models, chosen=chosen, climb=climb)
    out["against_benchmark"] = {
        "cross_validated": diebold_mariano(
            (oof[chosen] - y_tr) ** 2, (oof["benchmark"] - y_tr) ** 2
        ),
        "validation": diebold_mariano((val[chosen] - y_va) ** 2, (val["benchmark"] - y_va) ** 2)
        if len(y_va)
        else None,
    }
    v = out["against_benchmark"]["validation"]
    out["eligible"] = bool(v is not None and v["beats"] and chosen != "base_rate")
    return out


def evaluate_all(snap: Snapshot, w: Windows) -> dict[str, Any]:
    """Every task built from what is known at `snap`, scored on the windows `w`."""
    out: dict[str, Any] = {}
    for name, task in all_tasks(snap).items():
        out[name] = {"not_testable": task} if isinstance(task, str) else evaluate_task(task, w)
    return out
