"""Challengers to the frozen company and required-return designs (F-28; D-38 to D-41).

Each takes a frozen design and one alternative from the original design, fits both the same way
on the training window, and compares their errors row for row.

- `full_features` (D-38): the multiples ladder on the full company
  feature list of `evaluate.features`, against the frozen five features.
- `ev_ebitda` (D-39): for profitable company-periods, a ladder predicting log
  EV/EBITDA, against the frozen log EV/revenue ladder on the same rows.
- `quantile_levels` (D-40): the ridge, lasso, elastic-net and network rungs
  with level features quantile-transformed to a normal and the rest standardised, against
  the same rungs standardised throughout.
- `layer2_features` (D-41): the required-return ridge baseline (and the boosted
  model above its trade gate) with `STAKE_EXTRA` added, against the same model on the
  frozen features.

Both EV/revenue and EV/EBITDA imply an enterprise value, and an error in either log
multiple is the same error in log enterprise value, so the two are compared directly. The
frozen sign on margin (a higher margin raises EV/revenue) does not hold for EV/EBITDA and
is dropped there.

Two comparisons are reported. **Cross-validated:** out-of-fold errors on grouped folds of
the training window, each design with the rung its own ladder climb chose. **Validation:**
each chosen rung fitted on every training row and scored on the validation window. A
challenger is **eligible** only if it beats the frozen design on validation by
`cutoffs.beaten`; adopting one is a logged change, a re-freeze and a fresh fit (D-35).
Nothing here feeds a valuation.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler

from pe_model import config
from pe_model.evaluate.datasets import LadderData, Windows
from pe_model.evaluate.features import (
    STAKE_EXTRA,
    Imputed,
    company_design,
    company_table,
    stake_extras,
)
from pe_model.ml.ladder import LadderResult, MedianRule, Rung, beats, climb, rungs
from pe_model.store import Snapshot

MakeRungs = Callable[[Sequence[int], int], list[Rung]]
SCALED = ("ridge", "lasso", "elastic_net", "network")


def _cfg() -> dict[str, Any]:
    cfg: dict[str, Any] = config.load("ml")["challengers"]
    return cfg


def imputed_rungs(monotone: Sequence[int], n_rows: int) -> list[Rung]:
    """The frozen rungs, each filling missing inputs with its training rows' medians."""
    return [Rung(r.name, partial(Imputed, r.make)) for r in rungs(monotone, n_rows)]


def quantile_rungs(levels: Sequence[int], monotone: Sequence[int], n_rows: int) -> list[Rung]:
    """The scaled rungs with the columns at `levels` quantile-transformed to a normal and
    the others standardised (the network standardises its own inputs, so there the others
    pass through)."""
    seed = int(config.load("ml")["ladder"]["random_state"])
    n_quantiles = max(10, min(int(_cfg()["quantile_max_quantiles"]), n_rows // 2))

    def make(frozen: Callable[[], Any], name: str) -> Any:
        model = frozen()
        quantile = QuantileTransformer(
            n_quantiles=n_quantiles, output_distribution="normal", random_state=seed
        )
        rest: Any = "passthrough" if name == "network" else StandardScaler()
        scale = ColumnTransformer([("levels", quantile, list(levels))], remainder=rest)
        return Pipeline([("scale", scale), ("model", model if name == "network" else model[-1])])

    return [
        Rung(r.name, partial(make, r.make, r.name))
        for r in rungs(monotone, n_rows)
        if r.name in SCALED
    ]


# ------------------------------------------------------------------ fitting


def _fitted(chosen: str, data: LadderData, make_rungs: MakeRungs) -> Callable[[pd.DataFrame], Any]:
    """The rung `chosen`, fitted on every row of `data`; returns its predictor."""
    if chosen == "median_rule":
        rule = MedianRule(data.median_keys).fit(data.x, data.y)
        return lambda x: np.asarray(rule.predict(x), dtype=float)
    made = {r.name: r.make for r in make_rungs(data.monotone, len(data.y))}
    names = ["boosting", "network"] if chosen == "stack" else [chosen]
    a = data.x[data.numeric].to_numpy(dtype=float)
    models = [made[n]().fit(a, data.y) for n in names]

    def predict(x: pd.DataFrame) -> np.ndarray:
        b = x[data.numeric].to_numpy(dtype=float)
        return np.asarray(
            np.mean([np.asarray(m.predict(b), dtype=float).ravel() for m in models], axis=0)
        )

    return predict


def _climb(data: LadderData, make_rungs: MakeRungs) -> LadderResult:
    return climb(
        data.x,
        data.y,
        data.groups,
        data.numeric,
        data.median_keys,
        data.monotone,
        make_rungs=make_rungs,
    )


def verdict(challenger: np.ndarray, frozen: np.ndarray) -> dict[str, Any]:
    """Errors of both on the same rows, and whether the challenger beats the frozen one."""
    return {
        "n": len(frozen),
        "mae_frozen": float(np.mean(np.abs(frozen))) if len(frozen) else float("nan"),
        "mae_challenger": float(np.mean(np.abs(challenger))) if len(challenger) else float("nan"),
        "challenger_beats_frozen": bool(len(frozen) and beats(challenger, frozen)),
    }


@dataclass
class FrozenFit:
    """The frozen design climbed on the training window and scored on validation."""

    data: LadderData
    train_mask: np.ndarray  # over the rows of `data`
    validation_mask: np.ndarray
    train: LadderData
    validation: LadderData
    result: LadderResult
    validation_pred: np.ndarray  # the chosen rung's predictions on the validation rows

    @property
    def cv_errors(self) -> np.ndarray:
        oos = self.result.oos
        return np.asarray(oos[self.result.chosen] - oos["y"], dtype=float)

    def summary(self) -> dict[str, Any]:
        return {"chosen": self.result.chosen, "cv_mae": dict(self.result.scores)}


def frozen_fit(data: LadderData, w: Windows) -> FrozenFit:
    seg = w.label(data.as_of).to_numpy()
    tr_mask, va_mask = seg == "train", seg == "validation"
    tr, va = data.subset(tr_mask), data.subset(va_mask)
    k = int(config.load("ml")["ladder"]["folds"])
    if len(tr.y) < 20 or tr.groups.nunique() < k:
        raise ValueError(f"{len(tr.y)} training rows in {tr.groups.nunique()} groups")
    result = _climb(tr, rungs)
    pred = _fitted(result.chosen, tr, rungs)(va.x) if len(va.y) else np.array([])
    return FrozenFit(data, tr_mask, va_mask, tr, va, result, np.asarray(pred, dtype=float))


def compare(
    base: FrozenFit,
    alt: LadderData,
    make_rungs: MakeRungs,
    rows: np.ndarray | None = None,
) -> dict[str, Any]:
    """The frozen design against `alt`, which holds the frozen table's rows in the same
    order, or only those at positions `rows`."""
    rows = np.arange(len(base.data.y)) if rows is None else np.asarray(rows, dtype=int)
    tr, va = alt.subset(base.train_mask[rows]), alt.subset(base.validation_mask[rows])
    k = int(config.load("ml")["ladder"]["folds"])
    if len(tr.y) < 20 or tr.groups.nunique() < k:
        return {"not_testable": f"{len(tr.y)} training rows in {tr.groups.nunique()} groups"}
    result = _climb(tr, make_rungs)
    # Position of each of the challenger's rows among the frozen design's rows of its window.
    in_train = (np.cumsum(base.train_mask) - 1)[rows[base.train_mask[rows]]]
    in_validation = (np.cumsum(base.validation_mask) - 1)[rows[base.validation_mask[rows]]]
    cv_alt = np.asarray(result.oos[result.chosen] - result.oos["y"], dtype=float)
    out: dict[str, Any] = {
        "n_train": len(tr.y),
        "n_validation": len(va.y),
        "features": len(alt.numeric),
        "chosen": result.chosen,
        "cv_mae": dict(result.scores),
        "cross_validated": verdict(cv_alt, base.cv_errors[in_train]),
        "validation": None,
        "eligible": False,
    }
    if len(va.y):
        e_alt = np.asarray(_fitted(result.chosen, tr, make_rungs)(va.x), dtype=float) - va.y
        e_base = (base.validation_pred - base.validation.y)[in_validation]
        out["validation"] = verdict(e_alt, e_base)
        out["eligible"] = out["validation"]["challenger_beats_frozen"]
    return out


# ------------------------------------------------------------------ company tables


def full_features(snap: Snapshot, base: FrozenFit, table: pd.DataFrame) -> dict[str, Any]:
    """D-38: the ladder on the full company feature list."""
    t = company_table(snap, table)
    regions = sorted(t["region"].dropna().astype(str).unique())
    x, numeric, monotone = company_design(
        t, sorted(t["sector"].dropna().unique()), regions if len(regions) > 1 else ()
    )
    d = base.data
    alt = LadderData("multiples_full", x, d.y, d.groups, numeric, d.median_keys, monotone, d.as_of)
    out = compare(base, alt, imputed_rungs)
    train = t[base.train_mask]
    out["share_present"] = {
        c: float(train[c].notna().mean()) for c in numeric if c in train and train[c].isna().any()
    }
    return out


def ev_ebitda(base: FrozenFit, table: pd.DataFrame) -> dict[str, Any]:
    """D-39: log EV/EBITDA for profitable company-periods, on the frozen features."""
    profitable = (table["ebitda"].astype(float) > 0).to_numpy()
    rows = np.flatnonzero(profitable)
    least = int(_cfg()["ebitda_min_rows"])
    if len(rows) < least:
        return {"not_testable": f"{len(rows)} profitable company-periods; needs {least}"}
    d = base.data.subset(profitable)
    ev, ebitda = table["ev"].to_numpy(dtype=float), table["ebitda"].to_numpy(dtype=float)
    target = np.log(ev[rows] / ebitda[rows])
    monotone = [0 if c == "margin" else m for c, m in zip(d.numeric, d.monotone, strict=True)]
    alt = LadderData(
        "ev_ebitda", d.x, target, d.groups, d.numeric, d.median_keys, monotone, d.as_of
    )
    return compare(base, alt, rungs, rows)


def quantile_levels(name: str, base: FrozenFit) -> dict[str, Any]:
    """D-40: each scaled rung with quantile-transformed levels against the frozen rung."""
    levels = [c for c in _cfg()["levels"].get(name, []) if c in base.data.numeric]
    if not levels:
        return {"not_testable": f"no level features configured for {name}"}
    tr, va = base.train, base.validation
    idx = [tr.numeric.index(c) for c in levels]
    make = partial(quantile_rungs, idx)
    result = _climb(tr, make)
    frozen_made = {r.name: r.make for r in rungs(tr.monotone, len(tr.y))}
    alt_made = {r.name: r.make for r in make(tr.monotone, len(tr.y))}
    a, y = tr.x[tr.numeric].to_numpy(dtype=float), tr.y
    out: dict[str, Any] = {"levels": levels, "rungs": {}}
    for rung in alt_made:
        r: dict[str, Any] = {
            "cross_validated": verdict(
                np.asarray(result.oos[rung] - result.oos["y"], dtype=float),
                np.asarray(base.result.oos[rung] - base.result.oos["y"], dtype=float),
            ),
            "validation": None,
            "eligible": False,
        }
        if len(va.y):
            b = va.x[tr.numeric].to_numpy(dtype=float)
            e_alt = np.asarray(alt_made[rung]().fit(a, y).predict(b), dtype=float).ravel() - va.y
            e_frozen = (
                np.asarray(frozen_made[rung]().fit(a, y).predict(b), dtype=float).ravel() - va.y
            )
            r["validation"] = verdict(e_alt, e_frozen)
            r["eligible"] = r["validation"]["challenger_beats_frozen"]
        out["rungs"][rung] = r
    return out


def company_challengers(snap: Snapshot, name: str, data: LadderData, w: Windows) -> dict[str, Any]:
    """Every challenger of one company table (`multiples` or `cap_rate`)."""
    from pe_model.layer1.multiples import training_table

    base = frozen_fit(data, w)
    out: dict[str, Any] = {"frozen": base.summary()}
    out["quantile_levels"] = quantile_levels(name, base)
    if name == "multiples":
        table = training_table(snap)
        if len(table) != len(data.y):
            raise ValueError("the multiples table changed between the ladder and its challengers")
        out["full_features"] = full_features(snap, base, table)
        out["ev_ebitda"] = ev_ebitda(base, table)
    return out


# ------------------------------------------------------------------ required return


def stake_design(
    rows: pd.DataFrame, columns: Sequence[str], medians: dict[str, float] | None = None
) -> tuple[pd.DataFrame, dict[str, float]]:
    """`layer2.features.design` for any column list: a missing flag and the training
    median for each feature, plus the strategy dummies."""
    from pe_model.layer2.features import STRATEGIES

    x = pd.DataFrame(index=rows.index)
    meds = dict(medians or {})
    for c in columns:
        v = pd.to_numeric(rows[c], errors="coerce") if c in rows else pd.Series(np.nan, rows.index)
        if c not in meds:
            meds[c] = float(np.nanmedian(v.to_numpy(dtype=float))) if v.notna().any() else 0.0
        x[f"{c}_missing"] = v.isna().astype(float)
        x[c] = v.fillna(meds[c])
    for s in STRATEGIES:
        x[f"is_{s}"] = (rows["strategy"] == s).astype(float)
    return x, meds


def _ridge(tr: pd.DataFrame, va: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    """The frozen ridge baseline (`layer2.required_return.Ridge`) on `columns`."""
    from pe_model.layer2.required_return import _clip

    x, meds = stake_design(tr, columns)
    scaler = StandardScaler().fit(x)
    model = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(
        _clip(scaler.transform(x)), tr["implied_return"].to_numpy(dtype=float)
    )
    xv, _ = stake_design(va, columns, meds)
    return np.asarray(model.predict(_clip(scaler.transform(xv[list(x.columns)]))), dtype=float)


def _boosted(tr: pd.DataFrame, va: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    """The frozen boosted median (`layer2.required_return.Boosted`) on `columns`."""
    from pe_model.layer2.features import monotone
    from pe_model.ml.boosting import MonotoneQuantileBoost

    x, meds = stake_design(tr, columns)
    model = MonotoneQuantileBoost(alpha=0.5, monotone_constraints=monotone(list(x.columns)))
    model.fit(x.to_numpy(), tr["implied_return"].to_numpy(dtype=float))
    xv, _ = stake_design(va, columns, meds)
    return np.asarray(model.predict(xv[list(x.columns)].to_numpy()), dtype=float)


def layer2_features(snap: Snapshot, labels: pd.DataFrame) -> dict[str, Any]:
    """D-41: the required-return models with the further features, on the frozen
    time split of the trades known at `snap`."""
    from pe_model.layer2.features import NUMERIC

    if not len(labels):
        return {"not_testable": "no labelled trades"}
    known = labels[pd.to_datetime(labels["known_at"], utc=True) <= snap.at].sort_values("as_of")
    known = known.reset_index(drop=True)
    share = float(config.load("layer2")["selection"]["validation_share"])
    cut = round(len(known) * (1.0 - share))
    least = int(_cfg()["layer2_min_trades"])
    if len(known) < least or min(cut, len(known) - cut) < 10:
        return {"not_testable": f"{len(known)} labelled trades; needs {least}"}
    rows = pd.concat([known, stake_extras(snap, known)], axis=1)
    tr, va = rows.iloc[:cut], rows.iloc[cut:]
    y = va["implied_return"].to_numpy(dtype=float)
    fits: dict[str, Callable[[pd.DataFrame, pd.DataFrame, Sequence[str]], np.ndarray]] = {
        "ridge": _ridge
    }
    if len(known) >= int(config.load("cutoffs")["model_selection"]["layer2_boosted_min_trades"]):
        fits["boosted"] = _boosted
    out: dict[str, Any] = {
        "n_train": len(tr),
        "n_validation": len(va),
        "extra_features": list(STAKE_EXTRA),
        "share_present": {c: float(tr[c].notna().mean()) for c in STAKE_EXTRA},
        "models": {},
    }
    for name, fit in fits.items():
        v = verdict(fit(tr, va, [*NUMERIC, *STAKE_EXTRA]) - y, fit(tr, va, NUMERIC) - y)
        out["models"][name] = {"validation": v, "eligible": v["challenger_beats_frozen"]}
    out["eligible"] = any(m["eligible"] for m in out["models"].values())
    return out
