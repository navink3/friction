"""The validation report a fit writes: what was selected and why, and how the emitted model
does on validation against every truth, before the test window is opened.

No wall-clock times or run dates appear in the report, so two fits of the same data on the
same code write the same report.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from friction import config
from friction.backtest.harness import trial_count
from friction.backtest.metrics import realised_leakage
from friction.calibration.conformal import coverage
from friction.run.scoring import market_vol, score
from friction.run.truths import TRUTHS, with_truth

if TYPE_CHECKING:
    from friction.run.fit import Run

FEW = 30  # a rule decided on fewer validation events is flagged in the report
LABELS = {
    "reported_nav": "reported NAV",
    "unsmoothed_nav": "unsmoothed NAV",
    "unsmoothed_nav_manager": "unsmoothed NAV with manager effect",
}


def _f(x: Any, pct: bool = False, digits: int = 3) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if pct:
        return f"{100 * float(x):.1f}%"
    return f"{float(x):.{digits}g}" if isinstance(x, float) else str(x)


def _span(df: pd.DataFrame, seg: str) -> str:
    s = df.loc[df["segment"] == seg, "as_of"]
    return f"{s.min():%Y-%m-%d} to {s.max():%Y-%m-%d}" if len(s) else "–"


def _metrics(run: Run, asm: pd.DataFrame, truth: str, segment: str) -> dict[str, Any]:
    vol = market_vol(run.store, run.lock)
    d = with_truth(asm[asm["segment"] == segment], truth).assign(model="assembled")
    sc = score(run.store, d, vol)
    s = sc["scored"]
    out = {
        "n": len(s),
        "mae": sc["summary"].get("mae"),
        "mean_signed": sc["summary"].get("mean_signed"),
        "signed_p": sc["summary"].get("signed_p"),
        "coverage": coverage(s, "p10", "p90"),
        "coverage_raw": coverage(s, "p10_raw", "p90_raw"),
        "leakage_p": sc["leakage"].get("joint_p"),
        "horizons": {h: r.get("joint_p") for h, r in sc["horizons"].items()},
        "realised_bps": sc["realised"]["L_bps"],
        "n_dates": int(s["as_of"].nunique()),
        "scored": s,
    }
    return out


def validation_report(run: Run) -> str:
    asm = pd.read_parquet(run.out / "assembled.parquet")
    sel = json.loads((run.out / "selection.json").read_text())
    l2 = json.loads((run.out / "layer2.json").read_text())
    thr = config.load("thresholds")["layer1"]
    truth = run.meta["selection_truth"]
    spec = run.meta["spec"]
    lines = [
        "# Validation report",
        "",
        f"Dataset `{run.data.name}` (content hash `{run.meta['data_hash'][:12]}`,"
        f" {'synthetic' if run.meta['synthetic'] else 'real'}). Specification `{spec['hash'][:12]}`"
        + (
            f", matching the frozen `{spec['frozen_label']}`."
            if spec["matches_frozen"]
            else " (**not frozen**: allowed only because the data is synthetic)."
        ),
        "",
        "The test window is locked: nothing below used data known after"
        f" {run.lock:%Y-%m-%d}, and no estimate in the test window was made. `friction"
        " final-report` opens it once.",
        "",
        "| Window | Dates |",
        "|---|---|",
        f"| Train | {_span(asm, 'train')} |",
        f"| Validation | {_span(asm, 'validation')} |",
        f"| Test (locked) | from {run.lock:%Y-%m-%d} |",
        "",
        f"The band is calibrated against the **{LABELS[truth]}** (D-28). Every metric"
        " is also given against the other truths: no fund-level truth is unbiased on real"
        " data (F-20).",
        "",
        "## How each strategy is valued",
        "",
    ]
    fixed = run.meta.get("routing") == "layer1_everywhere"
    if fixed:
        lines += [
            "Every strategy is valued by Layer 1, the return-index Kalman filter, with no"
            " correction network (D-30). The per-strategy rules still run on validation"
            " events and are shown for information only: on real data they can only be"
            " scored against a proxy truth, which pulls them towards stale models (F-20, F-25).",
            "",
            "| Strategy | Route | The rules would choose | Why |",
            "|---|---|---|---|",
        ]
    else:
        lines += ["| Strategy | Route | Why |", "|---|---|---|"]
    why = {e["strategy"]: e for e in sel["log"] if str(e.get("rule", "")).startswith("layer1 vs")}
    would = {
        e["strategy"]: ("layer1" if e.get("kept") else "a baseline")
        for e in sel["log"]
        if str(e.get("rule", "")).startswith("layer1 vs")
    }
    for s, r in sorted(sel["routes"].items()):
        e = why.get(s, {})
        detail = e.get("why", "")
        if "mae" in e:
            detail += (
                f" (MAE {_f(e['mae'], True)} against B2 {_f(e['mae_b2'], True)}, n = {e['n']})"
            )
        n = int(e.get("n", 0))
        if n < FEW:
            detail += f"; **decided on {n} event{'' if n == 1 else 's'}**"
        if fixed:
            lines.append(f"| {s} | {r} | {would.get(s, '–')} | {detail} |")
        else:
            lines.append(f"| {s} | {r} | {detail} |")
    net: dict[str, Any] = next(
        (e for e in sel["log"] if e.get("rule", "").startswith("correction")), {}
    )
    lines += [
        "",
        f"Correction network: {'kept' if sel['correction'] else 'not used'} (by its rule:"
        f" beats the filter {_f(net.get('beats'))}; leakage p = {_f(net.get('leakage_p'))}).",
    ]
    for e in sel["log"]:
        if e.get("rule") == "particle vs Kalman":
            lines.append(
                f"Particle filter for {e['strategy']}: Gaussian check fails"
                f" {_f(e['gaussian_check_fails'])} (kurtosis {_f(e['excess_kurtosis'])}),"
                f" beats Kalman {_f(e['beats_kalman'])}."
            )
    lines += ["", "## The emitted model on validation events", ""]
    lines += [
        "| Truth | Events | MAE | Mean signed (p) | 80% band coverage (raw) | Leakage p "
        "(daily / weekly / quarterly) | Realised leakage, bps (B2) |",
        "|---|---|---|---|---|---|---|",
    ]
    by_truth: dict[str, dict[str, Any]] = {}
    for t in TRUTHS:
        m = _metrics(run, asm, t, "validation")
        by_truth[t] = m
        b2_bps = _b2_realised(run, t)
        h = m["horizons"]
        name = LABELS[t] + (" (selection)" if t == truth else "")
        leak = f"{_f(h.get('daily'))} / {_f(h.get('weekly'))} / {_f(h.get('quarterly'))}"
        lines.append(
            f"| {name} | {m['n']} | {_f(m['mae'], True)} | "
            f"{_f(m['mean_signed'], True)} ({_f(m['signed_p'])}) | {_f(m['coverage'], True)} "
            f"({_f(m['coverage_raw'], True)}) | {leak} | "
            f"{_f(m['realised_bps'], digits=4)} ({_f(b2_bps, digits=4)}) |"
        )
    s = by_truth[truth]["scored"]
    lines += ["", f"Against the {LABELS[truth]}, by group:", ""]
    lines += ["| Group | Events | MAE | Coverage |", "|---|---|---|---|"]
    for col in ("strategy", "tier", "period"):
        for k, g in s.groupby(col):
            label = f"{int(k)}" if col == "tier" else str(k)
            lines.append(
                f"| {col} {label} | {len(g)} | {_f(g['abs_err'].mean(), True)} | "
                f"{_f(coverage(g, 'p10', 'p90'), True)} |"
            )
    m = by_truth[truth]
    lines += ["", "## Acceptance thresholds, provisionally on validation", ""]
    lines += ["The final report decides on the test window; these show where the model stands.", ""]
    lines += acceptance_table(m, _b2_mae(run, truth), _b2_realised(run, truth), thr)
    counts = ", ".join(f"{k} {v}" for k, v in sorted(l2["counts"].items())) or "none"
    learned = ", ".join(l2["use_learned"]) or "no strategy"
    if l2["use_learned"]:
        learned += f" ({l2['learned_model']})"
    lines += [
        "",
        "## Layer 2",
        "",
        "Trades labelled (before the lock, funds with a known NAV, D-23): "
        f"{sum(l2['counts'].values())} ({counts}).",
        (
            f"Learned required return used for: {learned}; every other strategy prices on the"
            " rule-based fallback, status at best `wide_band`."
            if l2["use_learned"]
            else "Every strategy prices on the rule-based fallback (no strategy has a learned"
            " model that beat it, or enough trades for one); status at best `wide_band`."
        ),
    ]
    if l2["selection_log"]:
        lines += ["", "| Rule | Result |", "|---|---|"]
        lines += [
            f"| {k} | {_f(v) if isinstance(v, float | bool) else v} |"
            for k, v in l2["selection_log"].items()
        ]
    lines += [
        "",
        "## Specifications tried",
        "",
        f"{trial_count(run.out / 'spec_trials.jsonl')} specifications were scored on validation"
        " data (`spec_trials.jsonl`). Read every significance level above with that count in"
        " mind.",
        "",
    ]
    return "\n".join(lines)


def acceptance_table(
    m: dict[str, Any], b2_mae: float, b2_bps: float, thr: dict[str, Any]
) -> list[str]:
    """The acceptance thresholds as a Markdown table (`m`: the model's metrics). A test that
    cannot be run (too few valuation dates for date-clustered errors) says so rather than
    counting as failed."""
    lo, hi = thr["coverage_80"]
    ratio = thr["mae_vs_b2_max_ratio"]
    need = int(config.load("cutoffs")["reporting"]["leakage_min_dates"])
    few = f"not testable: {m.get('n_dates', '?')} valuation dates, needs {need}"

    def met(value: Any, ok: bool) -> str:
        finite = value is not None and np.isfinite(float(value))
        return ("yes" if ok else "no") if finite else few

    rows = [
        (
            "MAE",
            f"{_f(m['mae'], True)} against B2 {_f(b2_mae, True)}",
            f"≤ {ratio:g} × B2",
            met(m["mae"], m["mae"] <= ratio * b2_mae),
        ),
        (
            "Mean signed error",
            f"{_f(m['mean_signed'], True)}, p = {_f(m['signed_p'])}",
            f"p ≥ {thr['signed_error_p_min']}",
            met(m["signed_p"], m["signed_p"] >= thr["signed_error_p_min"]),
        ),
        (
            "80% band coverage",
            _f(m["coverage"], True),
            f"{lo:.0%} to {hi:.0%}",
            met(m["coverage"], lo <= m["coverage"] <= hi),
        ),
        (
            "Leakage test",
            f"p = {_f(m['leakage_p'])}",
            f"p ≥ {thr['leakage_p_min']}",
            met(m["leakage_p"], m["leakage_p"] >= thr["leakage_p_min"]),
        ),
        (
            "Realised leakage",
            f"{_f(m['realised_bps'], digits=4)} bps",
            f"below B2 ({_f(b2_bps, digits=4)} bps)",
            met(m["realised_bps"], m["realised_bps"] < b2_bps),
        ),
    ]
    out = ["| Check | Result | Threshold | Met |", "|---|---|---|---|"]
    out += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows]
    return out


def _b2(run: Run, truth: str) -> pd.DataFrame:
    from friction.run.components import model_frame

    w = with_truth(pd.read_parquet(run.out / "walk-truths.parquet"), truth)
    w = w[w["segment"] == "validation"]
    return model_frame(w, "B2").dropna(subset=["point"])


def _b2_mae(run: Run, truth: str) -> float:
    s = score(run.store, _b2(run, truth), market_vol(run.store, run.lock))["scored"]
    return float(s["abs_err"].mean()) if len(s) else float("nan")


def _b2_realised(run: Run, truth: str) -> float:
    s = score(run.store, _b2(run, truth), market_vol(run.store, run.lock))["scored"]
    return float(realised_leakage(s)["L_bps"]) if len(s) else float("nan")
