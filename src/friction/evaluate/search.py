"""Hyperparameter search (D-32): run once, at the lock, on the
training window, and reported beside the frozen settings, which stay in use unless the
tuned setting is adopted under D-35.

For each searched rung (tree, bagging, forest, boosting, and the network when the ladder
would fit one) and the ranges in `config/ml.yaml` (`search.space`):

1. **Settings.** Every combination when there are at most `grid_max`; otherwise
   `random_draws` combinations drawn without replacement with `seed`.
2. **Choice (one-standard-error rule).** Each setting is scored by mean absolute error on
   `inner_folds` grouped folds. Of the settings whose error is within one standard error
   of the best, the simplest wins: the lowest total position in the range lists, which run
   from simplest to most complex. Ties go to the lower error, then to the earlier setting.
3. **Honest estimate (nested cross-validation).** Steps 1 and 2 run inside each of
   `outer_folds` grouped folds, and the setting chosen there is scored on that outer fold,
   which the choice never saw. The frozen setting is scored on the same folds.
4. **Eligibility (D-35).** The setting chosen on all training rows and the frozen setting
   are each fitted on all training rows and scored on the validation window. The tuned
   setting is eligible only if it beats the frozen one there by `cutoffs.beaten`.

The network's range includes its loss: MAE, as frozen, or Huber (D-40; `nets.HuberEnsemble`).

Every fold split, draw and model is seeded, so two runs give identical output.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any

import numpy as np
import pandas as pd

from friction import config
from friction.backtest.splits import grouped_folds
from friction.evaluate.datasets import LadderData, Windows
from friction.ml import ladder
from friction.ml.ladder import beats

SEARCHED = ("tree", "bagging", "forest", "boosting", "network")

Builder = Callable[[str, Mapping[str, Any], Sequence[int]], Any]


def _cfg() -> dict[str, Any]:
    cfg: dict[str, Any] = config.load("ml")
    return cfg


def build(name: str, s: Mapping[str, Any], monotone: Sequence[int]) -> Any:
    """The ladder's own model for these settings (`ml.ladder.build`). One setting is the
    search's alone: the network's `loss`, `mae` as frozen or `huber` (D-40)."""
    if name != "network":
        return ladder.build(name, s, monotone)
    settings = dict(s)
    loss = settings.pop("loss", "mae")
    if loss == "mae":
        return ladder.build(name, settings, monotone)
    if loss != "huber":
        raise ValueError(f"unknown network loss {loss!r}")
    from friction.evaluate.nets import HuberEnsemble

    settings["hidden"] = tuple(settings["hidden"])
    return HuberEnsemble(delta=float(_cfg()["search"]["huber_delta"]), **settings)


# ------------------------------------------------------------------- settings


def frozen(name: str) -> dict[str, Any]:
    """The rung's settings as frozen (`ml.ladder`), with every searched key filled by the
    value the frozen model uses implicitly (an estimator default)."""
    implicit: dict[str, dict[str, Any]] = {
        "tree": {"max_depth": None},
        "bagging": {"max_samples": 1.0},
        "forest": {"max_features": 1.0},
        "boosting": {
            "num_leaves": 15,
            "min_child_samples": 20,
            "subsample": 1.0,
            "reg_lambda": 0.0,
        },
        "network": {"loss": "mae"},
    }
    s = dict(implicit[name])
    s.update(_cfg()["ladder"][name])
    if "hidden" in s:
        s["hidden"] = tuple(s["hidden"])
    return s


def grid_size(space: Mapping[str, Sequence[Any]]) -> int:
    return math.prod(len(v) for v in space.values())


def _decode(i: int, space: Mapping[str, Sequence[Any]]) -> dict[str, Any]:
    """The i-th combination of the grid (mixed radix, last key fastest)."""
    out: dict[str, Any] = {}
    for key in reversed(list(space)):
        values = space[key]
        i, j = divmod(i, len(values))
        out[key] = values[j]
    return {k: out[k] for k in space}


def candidates(
    space: Mapping[str, Sequence[Any]], grid_max: int, draws: int, seed: int
) -> tuple[str, list[dict[str, Any]]]:
    """("grid", every setting) or ("random", `draws` distinct settings, seeded)."""
    n = grid_size(space)
    if n <= grid_max:
        return "grid", [_decode(i, space) for i in range(n)]
    picks = np.random.default_rng(seed).choice(n, size=min(draws, n), replace=False)
    return "random", [_decode(int(i), space) for i in sorted(picks)]


def complexity(setting: Mapping[str, Any], space: Mapping[str, Sequence[Any]]) -> int:
    """Total position of the setting's values in the range lists (0 is simplest)."""
    return sum(_position(space[k], setting[k]) for k in space)


def _position(values: Sequence[Any], v: Any) -> int:
    for i, w in enumerate(values):
        if w == v or (isinstance(w, list | tuple) and tuple(w) == tuple(v)):
            return i
    raise ValueError(f"{v!r} is not in {values!r}")


def one_se_choice(table: pd.DataFrame) -> int:
    """Row of `table` (columns `mae`, `se`, `complexity`) chosen by the one-SE rule."""
    best = int(table["mae"].to_numpy().argmin())
    limit = float(table["mae"].iloc[best] + table["se"].iloc[best])
    ok = table[table["mae"] <= limit + 1e-12]
    order = ok.assign(_pos=np.arange(len(ok))).sort_values(
        ["complexity", "mae", "_pos"], kind="mergesort"
    )
    return int(order.index[0])


# --------------------------------------------------------------------- scoring


def _fit_predict(
    make: Callable[[], Any], x: np.ndarray, y: np.ndarray, tr: np.ndarray, te: np.ndarray
) -> np.ndarray:
    m = make()
    m.fit(x[tr], y[tr])
    return np.asarray(m.predict(x[te]), dtype=float).ravel()


def score_settings(
    name: str,
    settings: list[dict[str, Any]],
    space: Mapping[str, Sequence[Any]],
    x: np.ndarray,
    y: np.ndarray,
    groups: pd.Series,
    monotone: Sequence[int],
    k: int,
    seed: int,
    builder: Builder = build,
) -> pd.DataFrame:
    """Mean absolute error of every setting on `k` grouped folds, with its standard error
    and complexity, one row per setting in the order given."""
    folds = list(grouped_folds(groups.reset_index(drop=True), k=k, seed=seed))
    base = frozen(name) if name in SEARCHED else {}
    rows = []
    for s in settings:
        full = {**base, **s}
        make = partial(builder, name, full, monotone)
        maes = [
            float(np.mean(np.abs(_fit_predict(make, x, y, tr, te) - y[te]))) for tr, te in folds
        ]
        rows.append(
            {
                "setting": s,
                "mae": float(np.mean(maes)),
                "se": float(np.std(maes, ddof=1) / np.sqrt(len(maes))) if len(maes) > 1 else 0.0,
                "complexity": complexity(s, space),
            }
        )
    return pd.DataFrame(rows)


def search_rung(
    name: str,
    train: LadderData,
    validation: LadderData | None = None,
    space: Mapping[str, Sequence[Any]] | None = None,
    builder: Builder = build,
) -> dict[str, Any]:
    """Nested search for one rung; see the module docstring."""
    sc = _cfg()["search"]
    space = space if space is not None else sc["space"][name]
    method, settings = candidates(
        space, int(sc["grid_max"]), int(sc["random_draws"]), int(sc["seed"])
    )
    x = train.x[train.numeric].to_numpy(dtype=float)
    y = np.asarray(train.y, dtype=float)
    g = train.groups.reset_index(drop=True)
    seed, inner = int(sc["seed"]), int(sc["inner_folds"])
    base = frozen(name) if name in SEARCHED else {}
    fixed = {k: base[k] for k in space if k in base}

    tuned_oof, frozen_oof = np.full(len(y), np.nan), np.full(len(y), np.nan)
    outer = []
    k_out = min(int(sc["outer_folds"]), int(g.nunique()))
    for i, (tr, te) in enumerate(grouped_folds(g, k=k_out, seed=seed)):
        k_in = min(inner, int(g.iloc[tr].nunique()))
        table = score_settings(
            name, settings, space, x[tr], y[tr], g.iloc[tr], train.monotone, k_in, seed, builder
        )
        pick = table["setting"].iloc[one_se_choice(table)]
        tuned = partial(builder, name, {**base, **pick}, train.monotone)
        tuned_oof[te] = _fit_predict(tuned, x, y, tr, te)
        frozen_oof[te] = _fit_predict(partial(builder, name, base, train.monotone), x, y, tr, te)
        outer.append(
            {
                "fold": i,
                "chosen": pick,
                "mae_tuned": float(np.mean(np.abs(tuned_oof[te] - y[te]))),
                "mae_frozen": float(np.mean(np.abs(frozen_oof[te] - y[te]))),
            }
        )

    k_all = min(inner, int(g.nunique()))
    table = score_settings(name, settings, space, x, y, g, train.monotone, k_all, seed, builder)
    final = table["setting"].iloc[one_se_choice(table)]
    out: dict[str, Any] = {
        "rung": name,
        "method": method,
        "grid_size": grid_size(space),
        "settings_scored": len(settings),
        "frozen": fixed,
        "tuned": final,
        "same_as_frozen": _same(final, fixed),
        "nested": {
            "folds": outer,
            "mae_tuned": float(np.mean(np.abs(tuned_oof - y))),
            "mae_frozen": float(np.mean(np.abs(frozen_oof - y))),
            "tuned_beats_frozen": beats(tuned_oof - y, frozen_oof - y),
        },
        "table": [
            {**r["setting"], "mae": r["mae"], "se": r["se"], "complexity": r["complexity"]}
            for r in table.to_dict("records")
        ],
        "validation": None,
        "eligible": False,
    }
    if validation is not None and len(validation.y):
        xv = validation.x[train.numeric].to_numpy(dtype=float)
        yv = np.asarray(validation.y, dtype=float)
        p_t = builder(name, {**base, **final}, train.monotone).fit(x, y).predict(xv)
        p_f = builder(name, base, train.monotone).fit(x, y).predict(xv)
        e_t, e_f = np.asarray(p_t, float).ravel() - yv, np.asarray(p_f, float).ravel() - yv
        won = beats(e_t, e_f)
        out["validation"] = {
            "n": len(yv),
            "mae_tuned": float(np.mean(np.abs(e_t))),
            "mae_frozen": float(np.mean(np.abs(e_f))),
            "tuned_beats_frozen": won,
        }
        out["eligible"] = bool(won and not out["same_as_frozen"])
    return out


def _same(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    def norm(v: Any) -> Any:
        return tuple(v) if isinstance(v, list | tuple) else v

    return all(norm(a.get(k)) == norm(b.get(k)) for k in set(a) | set(b))


def searched_rungs(n_rows: int) -> list[str]:
    """The rungs the frozen ladder would fit on this many rows that have a search range."""
    from friction.ml.ladder import rungs

    fitted = {r.name for r in rungs([0], n_rows)}
    return [n for n in SEARCHED if n in fitted]


def search_ladder(data: LadderData, w: Windows) -> dict[str, Any]:
    """Every searched rung of one ladder table, on its training window, scored on its
    validation window."""
    seg = w.label(data.as_of).to_numpy()
    tr, va = data.subset(seg == "train"), data.subset(seg == "validation")
    min_rows = 2 * int(_cfg()["search"]["outer_folds"]) * int(_cfg()["search"]["inner_folds"])
    if len(tr.y) < max(min_rows, 20) or tr.groups.nunique() < int(_cfg()["search"]["outer_folds"]):
        return {"not_testable": f"{len(tr.y)} training rows in {tr.groups.nunique()} groups"}
    return {
        "n_train": len(tr.y),
        "n_validation": len(va.y),
        "rungs": {n: search_rung(n, tr, va) for n in searched_rungs(len(tr.y))},
    }


def search_all(datasets: Mapping[str, LadderData], w: Windows) -> dict[str, Any]:
    return {name: search_ladder(d, w) for name, d in datasets.items()}
