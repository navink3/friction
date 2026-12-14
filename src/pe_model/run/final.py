"""`pe-model final-report`: open the held-out test window once and write the results report
(the most recent two years are held out, untouched, until this report).

- It needs `--open-test-window`, a finished fit, and the same data and code the fit used.
- The opening is recorded in the run (time, data hash, specification hash) before anything
  is computed. A run that stops while computing resumes the same opening, since nothing was
  reported; once results exist, later calls only re-render them.
- The test window is valued by continuing the fit's walk-forward from its saved state, one
  quarter at a time, with the selection the fit made; nothing is re-selected or re-tuned.
- The band is calibrated online: test-window truths enter the calibration only once known.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pe_model import config
from pe_model.backtest import B0
from pe_model.backtest.harness import trial_count
from pe_model.backtest.interface import POINT, QUANTILES, FundValuer
from pe_model.backtest.metrics import leakage_test, realised_leakage
from pe_model.backtest.splits import segments
from pe_model.calibration.conformal import coverage
from pe_model.freeze import digest, fingerprint
from pe_model.intake.dataset import data_hash, read_tables
from pe_model.layer2.labels import trade_labels
from pe_model.layer2.model import Layer2
from pe_model.layer2.pricer import quotes
from pe_model.run import persist
from pe_model.run.ablations import loss_table, run_variants
from pe_model.run.assembled import AssembledValuer, Calibrator, compose
from pe_model.run.components import CANDIDATES, ComponentSet, model_frame
from pe_model.run.holdings import (
    exit_events,
    exit_scores,
    exit_summary,
    multiples_tests,
    multiples_walk,
)
from pe_model.run.scoring import market_vol, score
from pe_model.run.selection import Selection
from pe_model.run.truths import TRUTHS, add_unsmoothed, nav_truth_events, with_truth
from pe_model.store import PointInTimeStore

QUARTER = pd.DateOffset(months=3)
END_OF_TIME = pd.Timestamp("2200-01-01", tz="UTC")
Z90 = 1.2815515655446004


class FinalRefused(RuntimeError):
    pass


def continue_walk(model: FundValuer, store: PointInTimeStore, events: pd.DataFrame) -> pd.DataFrame:
    """The harness's walk-forward (one fit per calendar quarter, a quarter before its first
    event), continuing from the model's current state, with no segment logic."""
    out = []
    fitted_q: pd.Period | None = None
    fit_time = pd.Timestamp(0, tz="UTC")
    for at, group in events.groupby("as_of", sort=True):
        at = pd.Timestamp(at)  # type: ignore[arg-type]
        q = pd.Period(at.tz_convert(None), freq="Q")
        if fitted_q != q:
            fit_time = at - QUARTER
            model.fit(store.as_known(fit_time), None)
            fitted_q = q
        est = model.value(store.as_known(at), list(group["fund_id"].unique()))
        wanted = [POINT, *QUANTILES.values(), *getattr(model, "extra_columns", [])]
        cols = [c for c in wanted if c in est.columns]
        merged = group.merge(est[cols], left_on="fund_id", right_index=True, how="left")
        merged["fit_time"] = fit_time
        out.append(merged)
    result = pd.concat(out, ignore_index=True) if out else events.assign(**{POINT: np.nan})
    result["model"] = model.name
    return result


# ---------------------------------------------------------------------- the opening


def _load(run_dir: Path) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    meta: dict[str, Any] = json.loads((run_dir / "run.json").read_text())
    missing = [s for s in ("report", "state") if not meta["stages"].get(s, {}).get("done")]
    if missing:
        raise FinalRefused(f"the fit has not finished (stages left: {missing})")
    tables = read_tables(Path(meta["data"]))
    if data_hash(tables) != meta["data_hash"]:
        raise FinalRefused("the dataset changed since the fit; the final report scores the fit")
    if digest(fingerprint()) != meta["spec"]["hash"]:
        raise FinalRefused("the code or configuration changed since the fit")
    return meta, tables


def final_report(
    run_dir: Path,
    open_test_window: bool,
    ablations: bool = True,
    log: Callable[[str], None] = print,
) -> Path:
    meta, tables = _load(run_dir)
    opened = meta.get("test_opened")
    results_path = run_dir / "final-results.json"
    if opened and opened.get("status") == "done":
        log(f"the test window was opened {opened['at']}; re-rendering the saved results")
    else:
        if not opened and not open_test_window:
            raise FinalRefused(
                "the test window is looked at once: pass --open-test-window to open it"
            )
        if opened:
            log(f"resuming the opening of {opened['at']} (no results were reported)")
        else:
            meta["test_opened"] = {
                "at": datetime.now(UTC).isoformat(timespec="seconds"),
                "data_hash": meta["data_hash"],
                "spec_hash": meta["spec"]["hash"],
                "status": "computing",
            }
            (run_dir / "run.json").write_text(json.dumps(meta, indent=2, default=str))
        results = _compute(run_dir, meta, tables, ablations, log)
        results_path.write_text(json.dumps(results, indent=2, default=str))
        meta["test_opened"]["status"] = "done"
        (run_dir / "run.json").write_text(json.dumps(meta, indent=2, default=str))
    from pe_model.run.results import render

    results = json.loads(results_path.read_text())
    if "evaluation" in results:
        from pe_model.evaluate.stage import write

        write(
            results["evaluation"],
            run_dir,
            "model-evaluation-test",
            "Model evaluation (test window)",
        )
    out = run_dir / "results-report.md"
    out.write_text(render(results))
    return out


# ---------------------------------------------------------------------- computing


def _metrics(store: PointInTimeStore, df: pd.DataFrame, vol: pd.Series) -> dict[str, Any]:
    sc = score(store, df, vol)
    s = sc["scored"]
    out: dict[str, Any] = {
        **{k: sc["summary"].get(k) for k in ("n", "mae", "mean_signed", "signed_p", "pinball")},
        "leakage_p": sc["leakage"].get("joint_p"),
        "leakage_coef": sc["leakage"].get("coef"),
        "horizons": {h: r.get("joint_p") for h, r in sc["horizons"].items()},
        "realised_bps": sc["realised"]["L_bps"],
        "realised": sc["realised"]["L"],
        "n_dates": int(s["as_of"].nunique()) if len(s) else 0,
    }
    if {"p10", "p90"} <= set(s.columns):
        out["coverage"] = coverage(s, "p10", "p90")
    if {"p10_raw", "p90_raw"} <= set(s.columns):
        out["coverage_raw"] = coverage(s, "p10_raw", "p90_raw")
    groups: dict[str, Any] = {}
    for col in ("strategy", "tier", "period"):
        if col not in s.columns:
            continue
        groups[col] = {}
        for k, g in s.groupby(col):
            row: dict[str, Any] = {"n": len(g), "mae": float(g["abs_err"].mean())}
            if {"p10", "p90"} <= set(g.columns):
                row["coverage"] = coverage(g, "p10", "p90")
            if col == "period":
                row["leakage_p"] = leakage_test(g).get("joint_p")
                row["realised_bps"] = realised_leakage(g)["L_bps"]
            groups[col][str(k)] = row
    out["groups"] = groups
    return out


def _layer2_test(
    run_dir: Path, store: PointInTimeStore, lock: pd.Timestamp, valuer: AssembledValuer
) -> dict[str, Any]:
    """Trades in the test window, priced by Layer 2 as fitted at the lock (selected model
    against the fallback alone: the trades ablation)."""
    tables = {k: store.as_known(END_OF_TIME).table(k) for k in ("secondary_trades",)}
    trades = tables["secondary_trades"]
    test_trades = trades[trades["as_of"] >= lock]
    if test_trades.empty:
        return {"n": 0}
    full = {name: store.as_known(END_OF_TIME).table(name) for name in _table_names(store)}
    full["secondary_trades"] = test_trades
    labels = trade_labels(PointInTimeStore(full, validate_tables=False), valuer)
    if labels.empty:
        return {"n": 0}
    pre = pd.read_parquet(run_dir / "labels.parquet")
    listed = pd.read_parquet(run_dir / "listed-labels.parquet")
    l2 = Layer2().fit(store.as_known(lock), pre, listed if len(listed) else None)
    sd = labels["fv_log_sd"].astype(float).clip(lower=0.01).fillna(0.1)
    rows = labels.assign(
        point=labels["fv"],
        p10=labels["fv"] * np.exp(-Z90 * sd),
        p90=labels["fv"] * np.exp(Z90 * sd),
    )
    out: dict[str, Any] = {"n": len(rows), "by_strategy": rows["strategy"].value_counts().to_dict()}
    for name, r in (("selected", l2.required_return(rows)), ("fallback only", _fallback(l2, rows))):
        q = quotes(l2.pacing, rows, r)
        paid = rows["price"].astype(float)
        ok = q["price_mid"].notna()
        d = pd.DataFrame(
            {
                "truth": paid[ok],
                "price_p10": q.loc[ok, "price_p10"],
                "price_p90": q.loc[ok, "price_p90"],
                "price_bid": q.loc[ok, "price_bid"],
                "price_ask": q.loc[ok, "price_ask"],
            }
        )
        out[name] = {
            "required_return_mae": float(np.abs(r["r_mean"] - rows["implied_return"]).mean()),
            "price_mid_mae": float((q.loc[ok, "price_mid"] / paid[ok] - 1).abs().mean()),
            "coverage_80": coverage(d, "price_p10", "price_p90"),
            "coverage_bid_ask": coverage(d, "price_bid", "price_ask"),
            "sources": r["source"].value_counts().to_dict(),
        }
    return out


def _fallback(l2: Layer2, rows: pd.DataFrame) -> pd.DataFrame:
    growth = rows["strategy"].map({s: p.growth for s, p in l2.pacing.items()}).astype(float)
    m, sd = l2.fallback.predict(rows, growth)
    return pd.DataFrame({"r_mean": m, "r_sd": sd, "source": "fallback"}, index=rows.index)


def _table_names(store: PointInTimeStore) -> Sequence[str]:
    from pe_model.contract.tables import TABLES

    return list(TABLES)


def _compute(
    run_dir: Path,
    meta: dict[str, Any],
    tables: dict[str, pd.DataFrame],
    ablations: bool,
    log: Callable[[str], None],
) -> dict[str, Any]:
    t0 = time.time()

    def step(msg: str) -> None:
        log(f"{time.strftime('%H:%M:%S')} {msg}")

    store = PointInTimeStore(tables)
    lock = pd.Timestamp(meta["lock"])
    truth = meta["selection_truth"]
    sel = Selection.load(run_dir / "selection.json")
    vol = market_vol(store)
    step("truths and test events")
    events = add_unsmoothed(nav_truth_events(store), store.as_known(END_OF_TIME))
    seg = segments(events["as_of"])
    test_ev = with_truth(events[seg == "test"], truth)
    cs: ComponentSet = persist.load(run_dir / "components-walk.pkl")
    step(f"walk-forward through the test window ({len(test_ev)} events)")
    wide = continue_walk(cs, store, test_ev).assign(segment="test")
    wide.to_parquet(run_dir / "final-walk.parquet")
    b0 = continue_walk(B0(), store, test_ev).assign(segment="test")
    step("compose and calibrate")
    asm = compose(wide, wide["strategy"], sel)
    keep = ["fund_id", "as_of", "strategy", "segment", "commitments", "truth_known_at", *TRUTHS]
    asm = wide[keep].join(asm)
    hist = pd.read_parquet(run_dir / "calibration-history.parquet")
    test_hist = with_truth(asm, truth)
    both = pd.concat([hist, test_hist], ignore_index=True)
    walked = Calibrator(both, vol).walk().iloc[len(hist) :]
    asm["p10_raw"], asm["p90_raw"] = asm["p10"], asm["p90"]
    asm["p10"], asm["p90"] = walked["p10_c"].to_numpy(), walked["p90_c"].to_numpy()
    asm.to_parquet(run_dir / "final-assembled.parquet")
    both.to_parquet(run_dir / "calibration-history-final.parquet")

    results: dict[str, Any] = {
        "run": str(run_dir),
        "data": meta["data"],
        "data_hash": meta["data_hash"],
        "synthetic": meta["synthetic"],
        "spec": meta["spec"],
        "opened": meta["test_opened"],
        "lock": str(lock),
        "test_window": [str(test_ev["as_of"].min()), str(test_ev["as_of"].max())],
        "selection_truth": truth,
        "selection": {"routes": sel.routes, "correction": sel.correction},
        "thresholds": config.load("thresholds")["layer1"],
    }
    step("score the test window")
    per_truth: dict[str, Any] = {}
    for t in TRUTHS:
        models: dict[str, Any] = {"assembled": _metrics(store, with_truth(asm, t), vol)}
        models["B0"] = _metrics(store, with_truth(b0, t), vol)
        w = with_truth(wide, t)
        for m in CANDIDATES:
            frame = model_frame(w, m).dropna(subset=[POINT])
            if len(frame):
                models[m] = _metrics(store, frame, vol)
        per_truth[t] = models
    results["test"] = per_truth
    # NAV events fall on quarter ends, so a two-year window has about 7 valuation dates and
    # the date-clustered tests need `leakage_min_dates` (F-22): they are also run on every
    # out-of-sample estimate the walk-forward made, train through test.
    earlier = pd.read_parquet(run_dir / "assembled.parquet")
    whole = pd.concat([earlier, asm], ignore_index=True)
    results["whole_period"] = {
        t: {"assembled": _metrics(store, with_truth(whole, t), vol)} for t in TRUTHS
    }
    step("exits as truth")
    exits = exit_events(store, END_OF_TIME)
    test_exits = exits[exits["as_of"] >= lock]
    ex = exit_scores(store, test_exits) if len(test_exits) else pd.DataFrame()
    results["exits_test"] = exit_summary(ex)
    step("multiples model against the median rule")
    mw = multiples_walk(store, _first_quarter(store), store_end(store))
    results["multiples"] = {
        "all": multiples_tests(mw),
        "test": multiples_tests(mw[mw["fit_at"] >= lock] if len(mw) else mw),
    }
    step("Layer 2 on test-window trades")
    cal = Calibrator(both, vol)
    results["layer2_test"] = _layer2_test(
        run_dir,
        store,
        lock,
        AssembledValuer(
            sel,
            cal,
            ComponentSet(
                sorted(s for s, r in sel.routes.items() if r == "layer1-particle"),
                correction=sel.correction,
            ),
        ),
    )
    if ablations:
        step("ablations")
        all_ev = with_truth(events, truth)
        variants = run_variants(store, all_ev, allow_test=True)
        base_rows = pd.concat(
            [pd.read_parquet(run_dir / "walk-truths.parquet"), wide], ignore_index=True
        )
        base = score(store, model_frame(with_truth(base_rows, truth), "layer1"), vol)["scored"]
        scored = {k: score(store, v, vol)["scored"] for k, v in variants.items()}
        results["ablations"] = {
            seg_name: loss_table(base, scored, seg_name).to_dict("records")
            for seg_name in ("validation", "test")
        }
    step("model evaluation on the test window")
    from pe_model.evaluate.stage import on_test_window

    walk_all = pd.concat(
        [pd.read_parquet(run_dir / "walk-truths.parquet"), wide], ignore_index=True
    )
    asm_all = pd.concat([earlier, asm], ignore_index=True)
    results["evaluation"] = on_test_window(run_dir, store, meta, walk_all, asm_all, log=log)
    results["spec_trials"] = trial_count(run_dir / "spec_trials.jsonl")
    results["layer2_fit"] = json.loads((run_dir / "layer2.json").read_text())
    results["seconds"] = round(time.time() - t0)
    return results


def _first_quarter(store: PointInTimeStore) -> pd.Timestamp:
    lf = store.as_known(END_OF_TIME).table("listed_company_fundamentals")
    start = pd.Timestamp(lf["as_of"].min()) if len(lf) else pd.Timestamp("2000-01-01", tz="UTC")
    return (pd.Period(start.tz_convert(None), freq="Q") + 4).end_time.tz_localize("UTC").normalize()


def store_end(store: PointInTimeStore) -> pd.Timestamp:
    nav = store.as_known(END_OF_TIME).table("fund_nav")
    return pd.Timestamp(nav["as_of"].max()) if len(nav) else END_OF_TIME
