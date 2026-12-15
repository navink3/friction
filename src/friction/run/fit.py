"""`friction fit`: one command from a dataset folder to a fitted model and its validation
report, on frozen code: fitting and tuning is one command run on unchanged code.

Stages, each saved to the run folder so an interrupted run resumes at the stage it stopped
in (a stage itself restarts):

1. `check`: the data check (`intake.checks`); any error stops the fit.
2. `walk`: every candidate walked forward one quarter at a time over train and validation
   (`ComponentSet`); the test window is never valued.
3. `select`: the truths fitted at the lock, every candidate scored, the selection rules
   applied on validation events against the selection truth (D-28).
4. `calibrate`: the assembled model composed and its band calibrated.
5. `labels`: Layer 2 labels implied from the emitted model (D-29), trades before the lock.
6. `layer2`: Layer 2 fitted at the lock by its frozen rule.
7. `state`: the emitted model's fitted state, for `friction value` and the final report.
8. `report`: `validation-report.md`.
9. `evaluate`: `model-evaluation.md` and `.json` (`evaluate/stage.py`): every
   model in and out of sample, confusion matrices, classifiers, the hyperparameter search,
   SHAP values and the diagnostic tests, as known at the lock, scoring validation.

The lock is the start of the test window: nothing the fit uses was known later, apart from
truths of validation events that arrive in the embargo quarter. Code that differs from the
frozen specification may only run on a dataset marked synthetic.
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from friction import config
from friction.backtest import walk_forward
from friction.backtest.harness import record_trial
from friction.backtest.splits import segments
from friction.freeze import FROZEN, digest, fingerprint, verify
from friction.intake.checks import check_tables, render
from friction.intake.dataset import data_hash, is_synthetic, read_manifest, read_tables
from friction.layer2.features import STRATEGIES
from friction.layer2.labels import listed_labels, trade_labels
from friction.layer2.model import Layer2
from friction.layer2.pacing import fit_pacing
from friction.run import persist
from friction.run.assembled import AssembledValuer, Calibrator, compose
from friction.run.components import (
    CANDIDATES,
    KALMAN,
    PARTICLE,
    ComponentSet,
    _Uncorrected,
    model_frame,
)
from friction.run.scoring import market_vol, score
from friction.run.selection import Selection, select
from friction.run.truths import (
    TRUTHS,
    add_unsmoothed,
    nav_truth_events,
    selection_truth,
    with_truth,
)
from friction.store import PointInTimeStore, Snapshot

STAGES = [
    "check",
    "walk",
    "select",
    "calibrate",
    "labels",
    "layer2",
    "state",
    "report",
    "evaluate",
]


class FitRefused(RuntimeError):
    """The fit cannot run: changed code on real data, failed data checks, or a run folder
    holding another dataset or specification."""


@dataclass
class Run:
    data: Path
    out: Path
    tables: dict[str, pd.DataFrame]
    store: PointInTimeStore
    meta: dict[str, Any]
    log: Callable[[str], None]

    @property
    def lock(self) -> pd.Timestamp:
        return pd.Timestamp(self.meta["lock"])

    def save_meta(self) -> None:
        (self.out / "run.json").write_text(json.dumps(self.meta, indent=2, default=str))

    def done(self, stage: str) -> bool:
        return bool(self.meta["stages"].get(stage, {}).get("done"))

    def mark(self, stage: str, started: float, **info: Any) -> None:
        self.meta["stages"][stage] = {"done": True, "seconds": round(time.time() - started), **info}
        self.save_meta()


def _spec() -> dict[str, Any]:
    ok, changed = verify()
    frozen_label = None
    if FROZEN.exists():
        import yaml

        frozen_label = yaml.safe_load(FROZEN.read_text()).get("label")
    return {
        "hash": digest(fingerprint()),
        "matches_frozen": ok,
        "frozen_label": frozen_label,
        "changed_since_freeze": changed,
    }


def _lock(events: pd.DataFrame) -> pd.Timestamp:
    seg = segments(events["as_of"])
    test = events.loc[seg == "test", "as_of"]
    if test.empty:
        raise FitRefused("no test window: too little history (see the data check)")
    first = pd.Timestamp(test.min())
    q = pd.Period(first.tz_convert(None), freq="Q")
    return pd.Timestamp(q.start_time).tz_localize("UTC")


def open_run(data: Path, out: Path, fresh: bool, log: Callable[[str], None]) -> Run:
    tables = read_tables(data)
    dmeta = read_manifest(data)
    spec = _spec()
    synthetic = is_synthetic(dmeta)
    if not spec["matches_frozen"] and not synthetic:
        raise FitRefused(
            "code or configuration differs from the frozen specification, and this dataset"
            " is not synthetic: " + ", ".join(spec["changed_since_freeze"][:10])
        )
    meta = {
        "data": str(data),
        "data_hash": data_hash(tables),
        "synthetic": synthetic,
        "spec": spec,
        "selection_truth": selection_truth(),
        "routing": config.load("run")["routing"],
        "stages": {},
    }
    if out.exists() and fresh:
        shutil.rmtree(out)
    previous = out / "run.json"
    if previous.exists():
        old = json.loads(previous.read_text())
        if old["data_hash"] != meta["data_hash"] or old["spec"]["hash"] != spec["hash"]:
            raise FitRefused(
                f"{out} holds a run on other data or another specification; use --fresh"
            )
        meta = old
        log(f"resuming: done {[s for s in STAGES if meta['stages'].get(s, {}).get('done')]}")
    out.mkdir(parents=True, exist_ok=True)
    meta.setdefault("started_at", datetime.now(UTC).isoformat(timespec="seconds"))
    return Run(data, out, tables, PointInTimeStore(tables), meta, log)


# ---------------------------------------------------------------------- stages


def _check(run: Run) -> None:
    started = time.time()
    result = check_tables(run.tables)
    audit = run.out / "audit"
    audit.mkdir(exist_ok=True)
    (audit / "check-data.md").write_text(render(result, f"Data check: {run.data.name}"))
    (audit / "check-data.json").write_text(json.dumps(result.as_dict(), indent=2, default=str))
    if result.errors:
        raise FitRefused(f"{len(result.errors)} data errors; see {audit / 'check-data.md'}")
    events = nav_truth_events(run.store)
    run.meta["lock"] = str(_lock(events))
    run.mark("check", started, warnings=sum(f.level == "warning" for f in result.findings))


def _walk(run: Run) -> None:
    started = time.time()
    events = nav_truth_events(run.store)
    cs = ComponentSet()
    wide = walk_forward(_SavedAfterEachFit(cs), run.store, events, allow_test=False)
    wide.to_parquet(run.out / "walk.parquet")
    persist.dump(cs, run.out / "components-walk.pkl")
    history = getattr(cs.corrected, "history", [])
    trained = sum(bool(h.get("trained")) for h in history)
    run.mark("walk", started, events=len(wide), network_trained_at_refits=trained)


class _SavedAfterEachFit:
    """The component set, test-saved after every quarterly fit: anything that cannot be
    saved fails within a quarter of the walk-forward, not at its end (F-23)."""

    def __init__(self, cs: ComponentSet) -> None:
        self.cs = cs
        self.name = cs.name
        self.extra_columns = cs.extra_columns

    def fit(self, snap: Snapshot, window_start: pd.Timestamp | None) -> None:
        self.cs.fit(snap, window_start)
        persist.dumps(self.cs)

    def value(self, snap: Snapshot, fund_ids: Sequence[str]) -> pd.DataFrame:
        return self.cs.value(snap, fund_ids)


def _truths(run: Run, wide: pd.DataFrame) -> pd.DataFrame:
    """The walk-forward rows with every truth, fitted at the lock."""
    events = add_unsmoothed(nav_truth_events(run.store), run.store.as_known(run.lock))
    cols = ["fund_id", "as_of", *TRUTHS]
    base = wide.drop(columns=["truth", *TRUTHS], errors="ignore")
    return base.merge(events[cols], on=["fund_id", "as_of"], how="left")


def _scores(run: Run, wide: pd.DataFrame, truth: str) -> dict[str, dict[str, Any]]:
    vol = market_vol(run.store, run.lock)
    w = with_truth(wide, truth)
    return {m: score(run.store, model_frame(w, m), vol) for m in CANDIDATES}


def _select(run: Run) -> None:
    started = time.time()
    wide = _truths(run, pd.read_parquet(run.out / "walk.parquet"))
    wide.to_parquet(run.out / "walk-truths.parquet")
    cs: ComponentSet = persist.load(run.out / "components-walk.pkl")
    val = wide.loc[wide["segment"] == "validation", "as_of"]
    if val.empty:
        raise FitRefused("no validation events")
    val_end = pd.Timestamp(val.max())
    innovations = cs.innovations_by_strategy(run.store.as_known(val_end))
    truth = run.meta["selection_truth"]
    scores = _scores(run, wide, truth)
    strategies = sorted(run.store.as_known(run.lock).latest("funds")["strategy"].unique())
    rules = select(scores, [str(s) for s in strategies], innovations)
    if run.meta.get("routing", "rules") == "layer1_everywhere":
        # D-30: on real data no truth can decide between Layer 1 and the baselines, or
        # train the correction network, without inheriting a proxy's bias (F-25). The
        # rules still run and are logged, for information only.
        sel = Selection(
            dict.fromkeys(rules.routes, KALMAN),
            False,
            [{"strategy": "all", "rule": "layer1 everywhere (D-30)", "why": "fixed design"}]
            + [{**e, "for_information": True} for e in rules.log],
        )
    else:
        sel = rules
    sel.save(run.out / "selection.json")
    trials = run.out / "spec_trials.jsonl"
    for m, sc in scores.items():
        v = sc["scored"]
        v = v[v["segment"] == "validation"]
        record_trial(
            m,
            {"truth": truth, "role": "candidate"},
            {"n": len(v), "mae": float(v["abs_err"].mean()) if len(v) else float("nan")},
            path=trials,
        )
    run.mark("select", started, routes=sel.routes, correction=sel.correction)


def _calibrate(run: Run) -> None:
    started = time.time()
    wide = pd.read_parquet(run.out / "walk-truths.parquet")
    sel = Selection.load(run.out / "selection.json")
    asm = compose(wide, wide["strategy"], sel)
    keep = ["fund_id", "as_of", "strategy", "segment", "commitments", "truth_known_at", *TRUTHS]
    asm = wide[keep].join(asm)
    hist = with_truth(asm, run.meta["selection_truth"])
    cal = Calibrator(hist, market_vol(run.store, run.lock))
    walked = cal.walk()
    asm["p10_raw"], asm["p90_raw"] = asm["p10"], asm["p90"]
    asm["p10"], asm["p90"] = walked["p10_c"].to_numpy(), walked["p90_c"].to_numpy()
    asm["alpha_t"] = walked["alpha_t"].to_numpy()
    asm.to_parquet(run.out / "assembled.parquet")
    hist.to_parquet(run.out / "calibration-history.parquet")
    run.mark("calibrate", started, rows=len(asm))


def _valuer(run: Run, components: ComponentSet | None = None) -> AssembledValuer:
    sel = Selection.load(run.out / "selection.json")
    hist = pd.read_parquet(run.out / "calibration-history.parquet")
    return AssembledValuer(sel, Calibrator(hist, market_vol(run.store, run.lock)), components)


def _locked_store(run: Run) -> PointInTimeStore:
    """The store as the fit may see it for Layer 2: no trade on or after the lock."""
    tables = dict(run.tables)
    trades = tables.get("secondary_trades")
    if trades is not None:
        tables["secondary_trades"] = trades[trades["as_of"] < run.lock]
    return PointInTimeStore(tables, validate_tables=False)


def _labels(run: Run) -> None:
    started = time.time()
    labels = trade_labels(_locked_store(run), _valuer(run))
    labels.to_parquet(run.out / "labels.parquet")
    run.mark("labels", started, trades=len(labels))


def _listed(run: Run) -> pd.DataFrame:
    snap = run.store.as_known(run.lock)
    defaults = config.load("layer2")["pacing"]["defaults"]
    growth = {s: float(fit_pacing(snap, s, defaults).growth) for s in STRATEGIES}
    duration = config.load("layer2")["listed"]["duration_years"]
    return listed_labels(run.store, growth, duration, until=run.lock)


def _layer2(run: Run) -> None:
    started = time.time()
    labels = pd.read_parquet(run.out / "labels.parquet")
    listed = _listed(run)
    listed.to_parquet(run.out / "listed-labels.parquet")
    l2 = Layer2().fit(run.store.as_known(run.lock), labels, listed if len(listed) else None)
    out = {
        "counts": l2.counts,
        "use_learned": sorted(l2.use_learned),
        "learned_model": l2.learned_name,
        "selection_log": l2.selection_log,
    }
    (run.out / "layer2.json").write_text(json.dumps(out, indent=2, default=str))
    for k, v in l2.selection_log.items():
        if k.endswith("_mae"):
            record_trial(
                f"layer2.{k.removesuffix('_mae')}",
                {"role": "required return"},
                {"mae": v},
                path=run.out / "spec_trials.jsonl",
            )
    run.mark("layer2", started, learned=sorted(l2.use_learned))


def emitted_components(run_dir: Path) -> ComponentSet:
    """The walk-forward's fitted components, reduced to what the selection uses."""
    cs: ComponentSet = persist.load(run_dir / "components-walk.pkl")
    sel = Selection.load(run_dir / "selection.json")
    routed = {s for s, r in sel.routes.items() if r == PARTICLE}
    cs.particle_strategies = routed
    cs.particle.particle_strategies = routed
    if not sel.correction:
        plain = _Uncorrected()
        plain.base = cs.kalman
        cs.corrected = plain
    return cs


def _state(run: Run) -> None:
    started = time.time()
    cs = emitted_components(run.out)
    persist.dump(cs, run.out / "state.pkl")
    run.mark("state", started)


def _report(run: Run) -> None:
    from friction.run.report import validation_report

    started = time.time()
    (run.out / "validation-report.md").write_text(validation_report(run))
    run.mark("report", started)


def _evaluate(run: Run) -> None:
    from friction.evaluate.stage import at_lock, write

    started = time.time()
    ev = at_lock(run.out, run.store, run.meta, log=run.log)
    write(ev, run.out, "model-evaluation", "Model evaluation (validation window)")
    run.mark(
        "evaluate",
        started,
        eligible=len(ev["eligible"]),
        diagnostics_rejected=ev["multiple_testing"]["rejected"],
    )


STAGE_FUNCTIONS: dict[str, Callable[[Run], None]] = {
    "check": _check,
    "walk": _walk,
    "select": _select,
    "calibrate": _calibrate,
    "labels": _labels,
    "layer2": _layer2,
    "state": _state,
    "report": _report,
    "evaluate": _evaluate,
}


def fit(
    data: Path,
    out: Path,
    fresh: bool = False,
    until: str | None = None,
    log: Callable[[str], None] = print,
) -> Run:
    """Run every stage not yet done (up to and including `until`)."""
    if until is not None and until not in STAGES:
        raise FitRefused(f"unknown stage {until!r}; stages: {STAGES}")
    run = open_run(data, out, fresh, log)
    run.save_meta()
    for stage in STAGES:
        if not run.done(stage):
            log(f"{time.strftime('%H:%M:%S')} {stage}")
            STAGE_FUNCTIONS[stage](run)
        if stage == until:
            break
    run.meta["finished_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    run.save_meta()
    return run
