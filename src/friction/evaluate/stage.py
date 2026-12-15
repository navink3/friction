"""The model evaluation: every measure of `friction.evaluate` run on one fit and
written as `model-evaluation.json`, rendered by `evaluate.render`.

`friction fit` runs it at the lock, scoring the validation window (`at_lock`); the final
report runs it again after the test window is opened, scoring the test window with models
refitted on everything before it (`on_test_window`). Each section stands alone: one that
the data cannot support is reported as "not testable", with the reason, and the others
still run. Every split, draw and model is seeded, so a second run writes identical output.

Sections:

1. `fund_model`: the emitted model against the truths, in sample (the filter refitted at
   the lock) and out of sample (the walk-forward); its direction, band, flag and regime
   confusion matrices (`evaluate.decisions`); and its error curves against B1 and B2.
2. `fund_benchmark`: the fund-level ladder (D-34) scored beside the emitted model and B2.
   `replication`: the replicating portfolio of listed cash-flow strips (D-42), likewise.
3. `factor_model`: Dimson regressions in and out of sample, with ADF, KPSS, Jarque-Bera,
   Ljung-Box, Breusch-Pagan and variance inflation factors.
4. `company_models`: each ladder table's rungs in and out of sample, the hyperparameter
   search (D-32), the chosen rung's SHAP values (D-36) and the challengers to the frozen
   design: the full feature list, EV/EBITDA and quantile-transformed levels (D-38 to D-40).
5. `layer2`: the required-return models in and out of sample. `layer2_features`: the same
   models with further features (D-41).
6. `classifiers`: write-offs, exits, non-accrual, down rounds and fund trades (D-33).
7. `multiple_testing`: every diagnostic p-value above, Holm-adjusted together.
8. `sensitivity`: price against required return and exit timing, per strategy (D-43).
9. `eligible`: the challengers that beat the frozen choice on the scored window (D-35).

`write` also draws the plots (`evaluate.plots`, D-43) from the finished evaluation.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from friction import config
from friction.backtest.harness import END_OF_TIME, walk_forward
from friction.backtest.interface import POINT
from friction.backtest.metrics import with_errors
from friction.evaluate import decisions as D
from friction.evaluate import stat_tests as T
from friction.evaluate.datasets import Windows, ladder_datasets, windows
from friction.evaluate.metrics import regression
from friction.run.truths import TRUTHS, nav_truth_events, with_truth
from friction.store import PointInTimeStore

QUARTER = pd.DateOffset(months=3)
DIAGNOSTICS = {
    "adf",
    "kpss",
    "jarque_bera",
    "ljung_box",
    "breusch_pagan",
    "kupiec",
    "christoffersen",
}


def _guard(name: str, fn: Callable[[], Any], log: Callable[[str], None]) -> Any:
    """Run one section; data it cannot use makes it "not testable", never a crash."""
    log(f"  evaluation: {name}")
    try:
        return fn()
    except (ValueError, KeyError, IndexError, ZeroDivisionError, np.linalg.LinAlgError) as e:
        return {"not_testable": f"{type(e).__name__}: {e}"}


# ------------------------------------------------------------------ fund level


def _frame(walk: pd.DataFrame, assembled: pd.DataFrame, truth: str) -> pd.DataFrame:
    """One row per scored event: the emitted model's point and band, the baselines'
    points, strategy, tier and the truth."""
    keys = ["fund_id", "as_of"]
    base_cols = [c for c in ("B1.point", "B2.point", "layer1.point", "tier") if c in walk]
    a = assembled.drop(columns=[c for c in base_cols if c in assembled], errors="ignore")
    f = a.merge(walk[[*keys, *base_cols]], on=keys, how="left")
    if "tier" not in f:
        f["tier"] = np.nan
    return with_truth(f, truth)


def _direction_models(frame: pd.DataFrame) -> dict[str, str]:
    m = {"emitted model": POINT, "B2": "B2.point", "B1": "B1.point"}
    return {k: v for k, v in m.items() if v in frame.columns}


def fund_decisions(
    store: PointInTimeStore, frame: pd.DataFrame, segment: str, at: pd.Timestamp
) -> dict[str, Any]:
    f = frame[frame["segment"] == segment].reset_index(drop=True)
    if f.empty:
        return {"not_testable": f"no {segment} events"}
    dates = sorted(pd.to_datetime(f["as_of"], utc=True).unique())
    return {
        "n": len(f),
        "direction": D.direction(f, _direction_models(f)),
        "band": D.band(f),
        "flags": D.flags(store, f, at),
        "regime": D.regime(store, dates),
    }


def _errors(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    s = frame.drop(columns=[POINT], errors="ignore").assign(**{POINT: frame[column]})
    s = s[np.isfinite(s[POINT].astype(float)) & np.isfinite(s["truth"].astype(float))]
    return with_errors(s)


CURVE_THRESHOLDS = [round(0.01 * i, 2) for i in range(51)]  # 0% to 50% of the truth


def fund_curves(frame: pd.DataFrame, segment: str) -> dict[str, Any]:
    """Two error curves on the events every model valued. `within`: the share of estimates
    within each absolute error of the truth, per model. `saved_against_B2`: by event date,
    the running sum of B2's absolute error less the emitted model's (in NAVs: 1.0 is one
    whole NAV of error saved), which rises while the model is the more accurate."""
    f = frame[frame["segment"] == segment]
    models = _direction_models(f)
    cols = list(models.values())
    ok = np.isfinite(f[[*cols, "truth"]].astype(float)).all(axis=1) & (f["truth"] > 0)
    f = f[ok]
    if f.empty:
        return {"not_testable": f"no {segment} event valued by every model"}
    truth = f["truth"].to_numpy(dtype=float)
    err = {m: np.abs(f[c].to_numpy(dtype=float) / truth - 1.0) for m, c in models.items()}
    out: dict[str, Any] = {
        "n": len(f),
        "thresholds": CURVE_THRESHOLDS,
        "within": {m: [float((e <= t).mean()) for t in CURVE_THRESHOLDS] for m, e in err.items()},
    }
    if "B2" in err:
        saved = pd.Series(err["B2"] - err["emitted model"]).groupby(
            pd.to_datetime(f["as_of"], utc=True).dt.strftime("%Y-%m-%d").to_numpy()
        )
        total = saved.sum().sort_index().cumsum()
        out["saved_against_B2"] = {"dates": list(total.index), "cumulative": total.to_list()}
    return out


def fund_benchmark(
    store: PointInTimeStore,
    frame: pd.DataFrame,
    segment: str,
    walk_fn: Callable[[Any], pd.DataFrame],
    model: Any = None,
    label: str = "fund ladder",
) -> dict[str, Any]:
    """A fund-level benchmark (default: the fund ladder, D-34) walked forward over the
    same events as the emitted model and scored on `segment` against it and against B2."""
    if model is None:
        from friction.evaluate.benchmark import FundLadder

        model = FundLadder()
    column = f"{label}.point"
    bench = walk_fn(model)
    f = frame.merge(
        bench[["fund_id", "as_of", POINT]].rename(columns={POINT: column}),
        on=["fund_id", "as_of"],
        how="left",
    )
    f = f[f["segment"] == segment]
    cols = {label: column, "emitted model": POINT, "B2": "B2.point"}
    both = f[np.isfinite(f[list(c for c in cols.values() if c in f)].astype(float)).all(axis=1)]
    out: dict[str, Any] = {"n": len(both), "events": len(f), "models": {}}
    if both.empty:
        out["not_testable"] = f"no {segment} event valued by every model"
        return out
    err = {}
    for name, col in cols.items():
        if col not in both:
            continue
        e = _errors(both, col)
        err[name] = e["rel_err"].to_numpy(dtype=float)
        out["models"][name] = regression(e["truth"], e[POINT], relative=True)
    for other in ("emitted model", "B2"):
        if other in err:
            out[f"against {other}"] = T.diebold_mariano(np.abs(err[label]), np.abs(err[other]))
    out["eligible"] = False  # D-34, D-42: a benchmark, never adopted
    return out


def replication(
    store: PointInTimeStore,
    frame: pd.DataFrame,
    segment: str,
    walk_fn: Callable[[Any], pd.DataFrame],
    at: pd.Timestamp,
) -> dict[str, Any]:
    """The replicating portfolio of listed strips (D-42): scored like the fund ladder,
    with the strip exposures as estimated at `at`."""
    from friction.evaluate.replicate import Replication, fit_exposures

    out = fund_benchmark(store, frame, segment, walk_fn, Replication(), "replication")
    out["exposures"] = {
        s: {
            "horizon_years": len(e),
            "own_years": int((e["source"] == "strategy").sum()),
            "bond_total": float(e["bond"].sum()),
            "gain_total": float(e["gain"].sum()),
            "calls_total": float(e["calls"].sum()),
            "by_year": e.reset_index().to_dict("records"),
        }
        for s, e in fit_exposures(store.as_known(at)).items()
    }
    return out


# ------------------------------------------------------------------ the whole


def _walk_harness(store: PointInTimeStore) -> Callable[[Any], pd.DataFrame]:
    """The harness over every NAV event: its segments are set on all of them, so the test
    window is recognised and skipped."""
    events = nav_truth_events(store)
    return lambda model: walk_forward(model, store, events, allow_test=False)


def data_end(store: PointInTimeStore) -> pd.Timestamp:
    """The last moment anything in the dataset became known."""
    from friction.contract.tables import TABLES

    everything = store.as_known(END_OF_TIME)
    ends = [everything.table(t)["known_at"].max() for t in TABLES]
    return pd.Timestamp(max(e for e in ends if pd.notna(e)))


def evaluate(
    store: PointInTimeStore,
    w: Windows,
    at: pd.Timestamp,
    walk: pd.DataFrame,
    assembled: pd.DataFrame,
    labels: pd.DataFrame,
    listed: pd.DataFrame | None,
    truth: str,
    segment: str,
    walk_fn: Callable[[Any], pd.DataFrame],
    out_dir: Path,
    lock_only: bool,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Every section, as known at `at`, scoring `segment` events (validation or test).
    `lock_only` adds what is done once, at the lock: the in-sample replay of the filter,
    the hyperparameter search, the SHAP values and the challengers to the frozen designs."""
    from friction.evaluate.challengers import company_challengers, layer2_features
    from friction.evaluate.classifiers import evaluate_all
    from friction.evaluate.explain import explain_ladder
    from friction.evaluate.insample import (
        factor_in_out,
        fund_in_out,
        ladder_in_out,
        layer2_in_out,
    )
    from friction.evaluate.search import search_ladder
    from friction.evaluate.sensitivity import surfaces

    snap = store.as_known(at)
    frame = _frame(walk, assembled, truth)
    out: dict[str, Any] = {
        "scored_window": segment,
        "known_at": str(at),
        "windows": {
            "validation_start": str(w.validation_start),
            "test_start": str(w.test_start),
            "lock": str(w.lock),
        },
        "truth": truth,
    }
    fund: dict[str, Any] = {}
    if lock_only:
        fund["in_out"] = _guard(
            "fund model in and out of sample",
            lambda: fund_in_out(store, walk, w.lock, TRUTHS),
            log,
        )
    fund["decisions"] = _guard(
        "confusion matrices", lambda: fund_decisions(store, frame, segment, at), log
    )
    fund["curves"] = _guard("error curves", lambda: fund_curves(frame, segment), log)
    out["fund_model"] = fund
    out["fund_benchmark"] = _guard(
        "fund-level benchmark", lambda: fund_benchmark(store, frame, segment, walk_fn), log
    )
    out["replication"] = _guard(
        "replicating portfolio", lambda: replication(store, frame, segment, walk_fn, at), log
    )
    out["factor_model"] = _guard("factor model", lambda: factor_in_out(snap, w), log)

    companies: dict[str, Any] = {}
    shap_dir = out_dir / "shap"
    tables = _guard("ladder tables", lambda: ladder_datasets(snap), log)
    if "not_testable" in tables:
        companies = tables
        tables = {}
    for name, data in tables.items():
        c: dict[str, Any] = {
            "in_out": _guard(f"{name} ladder", partial(ladder_in_out, data, w), log)
        }
        if lock_only:
            c["search"] = _guard(f"{name} search", partial(search_ladder, data, w), log)
            ex = _guard(f"{name} SHAP", partial(explain_ladder, data, w), log)
            if isinstance(ex.get("values"), pd.DataFrame):
                shap_dir.mkdir(parents=True, exist_ok=True)
                path = shap_dir / f"{name}.parquet"
                ex.pop("values").to_parquet(path, index=False)
                ex["values_file"] = str(path.relative_to(out_dir))
            c["shap"] = ex
            c["challengers"] = _guard(
                f"{name} challengers", partial(company_challengers, snap, name, data, w), log
            )
        companies[name] = c
    out["company_models"] = companies or {"not_testable": "no company or property table"}
    out["layer2"] = _guard("Layer 2", lambda: layer2_in_out(snap, labels, listed), log)
    if lock_only:
        out["layer2_features"] = _guard(
            "Layer 2 feature challenger", lambda: layer2_features(snap, labels), log
        )
    out["classifiers"] = _guard("classifiers", lambda: evaluate_all(snap, w), log)
    out["sensitivity"] = _guard("sensitivity surfaces", lambda: surfaces(snap), log)
    out["multiple_testing"] = multiple_testing(out)
    out["eligible"] = eligible(out)
    return _plain(out)


def _pvalues(node: Any, path: str = "") -> Iterator[tuple[str, float]]:
    if isinstance(node, dict):
        for k, v in node.items():
            p = f"{path}/{k}" if path else str(k)
            if (
                str(k) in DIAGNOSTICS
                and isinstance(v, dict)
                and isinstance(v.get("p"), float)
                and np.isfinite(v["p"])
            ):
                yield p, float(v["p"])
            else:
                yield from _pvalues(v, p)


def multiple_testing(ev: dict[str, Any]) -> dict[str, Any]:
    """Every diagnostic test's p-value, Holm-adjusted across the whole evaluation."""
    found = dict(_pvalues(ev))
    adjusted = T.holm(found)
    alpha = float(config.load("ml")["evaluation"]["test_alpha"])
    rows = [
        {"test": k, "p": found[k], "p_holm": adjusted[k], "rejected": adjusted[k] < alpha}
        for k in sorted(found)
    ]
    return {
        "alpha": alpha,
        "n": len(rows),
        "rejected": sum(r["rejected"] for r in rows),
        "tests": rows,
    }


def eligible(ev: dict[str, Any]) -> list[dict[str, str]]:
    """Every challenger that beat the frozen choice on the scored window (D-35)."""
    out = []
    for name, r in (ev.get("classifiers") or {}).items():
        if isinstance(r, dict) and r.get("eligible"):
            out.append({"kind": "classifier", "name": name, "what": str(r.get("chosen"))})
    for table, c in (ev.get("company_models") or {}).items():
        search = c.get("search", {}) if isinstance(c, dict) else {}
        for rung, r in (search.get("rungs") or {}).items():
            if r.get("eligible"):
                out.append(
                    {"kind": "tuned setting", "name": f"{table}.{rung}", "what": str(r["tuned"])}
                )
        ch = c.get("challengers", {}) if isinstance(c, dict) else {}
        full, ebitda = ch.get("full_features") or {}, ch.get("ev_ebitda") or {}
        if full.get("eligible"):
            what = f"the full company feature list ({full['chosen']} rung)"
            out.append({"kind": "feature list", "name": table, "what": what})
        if ebitda.get("eligible"):
            what = f"EV/EBITDA for profitable companies ({ebitda['chosen']} rung)"
            out.append({"kind": "target", "name": table, "what": what})
        for rung, r in ((ch.get("quantile_levels") or {}).get("rungs") or {}).items():
            if r.get("eligible"):
                what = "level features quantile-transformed"
                out.append({"kind": "scaling", "name": f"{table}.{rung}", "what": what})
    for model, r in ((ev.get("layer2_features") or {}).get("models") or {}).items():
        if r.get("eligible"):
            what = "further required-return features"
            out.append({"kind": "feature list", "name": f"layer2.{model}", "what": what})
    return out


def _plain(node: Any) -> Any:
    """JSON-ready: numpy and pandas scalars to Python, keys to text."""
    if isinstance(node, dict):
        return {str(k): _plain(v) for k, v in node.items()}
    if isinstance(node, (list, tuple)):
        return [_plain(v) for v in node]
    if isinstance(node, pd.DataFrame):
        return _plain(node.to_dict(orient="index"))
    if isinstance(node, pd.Series):
        return _plain(node.to_dict())
    if isinstance(node, np.generic):
        return node.item()
    if isinstance(node, (pd.Timestamp, np.datetime64)):
        return str(node)
    return node


# ------------------------------------------------------------- entry points


def at_lock(
    run_dir: Path, store: PointInTimeStore, meta: dict[str, Any], log: Callable[[str], None] = print
) -> dict[str, Any]:
    """The evaluation `friction fit` writes: as known at the lock, scoring validation."""
    lock = pd.Timestamp(meta["lock"])
    w = windows(store)
    if w.lock != lock:
        raise ValueError(f"the evaluation's lock {w.lock} differs from the fit's {lock}")
    listed = pd.read_parquet(run_dir / "listed-labels.parquet")
    return evaluate(
        store,
        w,
        lock,
        pd.read_parquet(run_dir / "walk-truths.parquet"),
        pd.read_parquet(run_dir / "assembled.parquet"),
        pd.read_parquet(run_dir / "labels.parquet"),
        listed if len(listed) else None,
        meta["selection_truth"],
        "validation",
        _walk_harness(store),
        run_dir,
        lock_only=True,
        log=log,
    )


def on_test_window(
    run_dir: Path,
    store: PointInTimeStore,
    meta: dict[str, Any],
    walk: pd.DataFrame,
    assembled: pd.DataFrame,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """The same measures on the test window, for the final report: every model refitted
    on what was known before the test window (its embargo quarter left out) and scored on
    the test events. `walk` and `assembled` hold train, validation and test rows."""
    from friction.run.final import continue_walk

    lock = pd.Timestamp(meta["lock"])
    w = Windows(lock - QUARTER, END_OF_TIME, END_OF_TIME)
    listed = pd.read_parquet(run_dir / "listed-labels.parquet")
    test = walk.loc[walk["segment"] == "test", ["fund_id", "as_of", "truth"]]

    def walk_fn(model: Any) -> pd.DataFrame:
        return continue_walk(model, store, test.drop_duplicates(["fund_id", "as_of"]))

    ev = evaluate(
        store,
        w,
        data_end(store),
        walk,
        assembled,
        pd.read_parquet(run_dir / "labels.parquet"),
        listed if len(listed) else None,
        meta["selection_truth"],
        "test",
        walk_fn,
        run_dir,
        lock_only=False,
        log=log,
    )
    ev["windows"] = {
        "validation_start": str(lock - 9 * QUARTER),
        "test_start": str(lock),
        "lock": str(lock),
        "models_refitted_on_data_before": str(w.validation_start),
    }
    ev["note"] = (
        "Company, factor, Layer 2 and classifier models are refitted on everything known"
        " before the test window and scored on it; the fund models are those fitted at the"
        " lock, as in the rest of the final report."
    )
    return ev


def write(ev: dict[str, Any], run_dir: Path, stem: str, title: str) -> Path:
    """The evaluation as JSON and Markdown, with its plots in `<stem>-plots/`."""
    from friction.evaluate.plots import draw
    from friction.evaluate.render import render

    ev["plots"] = draw(ev, run_dir / f"{stem}-plots")
    (run_dir / f"{stem}.json").write_text(json.dumps(ev, indent=2, default=str) + "\n")
    path = run_dir / f"{stem}.md"
    path.write_text(render(ev, title))
    return path
