"""The results report (`results-report.md`), rendered from `final-results.json` only, so it
can be re-rendered any number of times without looking at the test window again."""

from __future__ import annotations

from typing import Any

import numpy as np

from pe_model.run.report import LABELS, _f, acceptance_table

CHECKLIST = [
    "Data contract and synthetic data generator delivered",
    "No-look-ahead test passes",
    "Baselines reproduced in the harness",
    "Waterfall engine passes its unit tests",
    "All model code passes its recovery tests on synthetic data",
    "Specification frozen before any real data is loaded",
    "Data audit delivered and reviewed",
    "Layer 1 meets the acceptance thresholds on the held-out period",
    "Layer 2, or its fallback, produces calibrated bid, mid and ask",
    "Leakage test and realised leakage reported for normal and stress periods",
    "Every output record carries attribution, tier and status",
    "Results report, assumption log and decision log delivered",
]


def _model_row(name: str, m: dict[str, Any]) -> str:
    h = m.get("horizons", {})
    return (
        f"| {name} | {m.get('n', 0):.0f} | {_f(m.get('mae'), True)} | "
        f"{_f(m.get('mean_signed'), True)} ({_f(m.get('signed_p'))}) | "
        f"{_f(m.get('coverage'), True)} | {_f(h.get('daily'))} / {_f(h.get('weekly'))} / "
        f"{_f(h.get('quarterly'))} | {_f(m.get('realised_bps'), digits=4)} |"
    )


def render(r: dict[str, Any]) -> str:
    truth = r["selection_truth"]
    test = r["test"]
    a = test[truth]["assembled"]
    b2 = test[truth].get("B2", {})
    lines = [
        "# Results report",
        "",
        f"Run `{r['run']}` on `{r['data']}` (content hash `{r['data_hash'][:12]}`,"
        f" {'synthetic' if r['synthetic'] else 'real'} data), specification"
        f" `{r['spec']['hash'][:12]}`"
        + (
            f" (`{r['spec']['frozen_label']}`)."
            if r["spec"]["matches_frozen"]
            else " (not frozen)."
        ),
        "",
        f"The test window ({r['test_window'][0][:10]} to {r['test_window'][1][:10]}) was opened"
        f" once, at {r['opened']['at']}. Everything below on it was computed then and is only"
        " re-rendered here.",
        "",
        "Routes chosen by the fit (not re-selected): "
        + ", ".join(f"{s} {v}" for s, v in sorted(r["selection"]["routes"].items()))
        + f"; correction network {'kept' if r['selection']['correction'] else 'not kept'}.",
        "",
        *(
            [
                "Every evaluation measure on the test window (in and out of sample, confusion"
                " matrices, the fund-level benchmark, classifiers, diagnostic tests) is in"
                " `model-evaluation-test.md`.",
                "",
            ]
            if "evaluation" in r
            else []
        ),
        f"## Acceptance thresholds ({LABELS[truth]})",
        "",
    ]
    whole = r.get("whole_period", {}).get(truth, {}).get("assembled")
    decided = dict(a)
    if whole:
        # D-31: a two-year window of quarter-end NAVs has too few valuation dates for the
        # date-clustered tests (F-22); those two are decided over the whole walk-forward.
        for k in ("mean_signed", "signed_p", "leakage_p", "n_dates"):
            decided[k] = whole.get(k)
        lines += [
            "Point accuracy, coverage and realised leakage are on the test window. Mean signed"
            " error and the leakage test need more valuation dates than a two-year window of"
            " quarter-end NAVs has (F-22), so they are decided over every out-of-sample estimate"
            f" of the walk-forward, train through test ({whole['n']:.0f} events,"
            f" {whole.get('n_dates', '?')} dates; D-31).",
            "",
        ]
    lines += acceptance_table(
        decided, b2.get("mae", np.nan), b2.get("realised_bps", np.nan), r["thresholds"]
    )
    if whole:
        lines += [
            "",
            f"On the test window alone: mean signed error {_f(a.get('mean_signed'), True)},"
            f" {a.get('n_dates', '?')} valuation dates (not testable). Over the whole"
            f" walk-forward, 80% coverage {_f(whole.get('coverage'), True)}.",
        ]
    lines += [
        "",
        "## Every model on the test window, against every truth",
        "",
    ]
    for t in test:
        lines += [
            f"### {LABELS[t]}{' (selection truth)' if t == truth else ''}",
            "",
            "| Model | Events | MAE | Mean signed (p) | 80% coverage | Leakage p (d / w / q) "
            "| Realised leakage, bps |",
            "|---|---|---|---|---|---|---|",
        ]
        for name in (
            "assembled",
            "layer1",
            "layer1-corrected",
            "layer1-particle",
            "B2",
            "B1",
            "B0",
        ):
            if name in test[t]:
                lines.append(_model_row(name, test[t][name]))
        lines.append("")
    groups = a.get("groups", {})
    lines += ["## The emitted model by group (test window)", ""]
    lines += [
        "| Group | Events | MAE | 80% coverage | Leakage p | Realised leakage, bps |",
        "|---|---|---|---|---|---|",
    ]
    for col, rows in groups.items():
        for k, g in rows.items():
            label = str(int(float(k))) if col == "tier" else k
            cov = _f(g.get("coverage"), True)
            lines.append(
                f"| {col} {label} | {g['n']} | {_f(g['mae'], True)} | {cov} |"
                f" {_f(g.get('leakage_p'))} | {_f(g.get('realised_bps'), digits=4)} |"
            )
    lines += ["", "Normal and stress periods are the `period` rows above.", ""]
    lines += [
        "## Holdings",
        "",
        "Exits in the test window, against the model and the manager's mark:",
        "",
    ]
    ex = r.get("exits_test", {})
    if ex:
        lines += [
            "| Lag | Exits | MAE model | MAE mark | Mean model | Mean mark |",
            "|---|---|---|---|---|---|",
        ]
        for lag, s in ex.items():
            lines.append(
                f"| {lag} | {s['n']:.0f} | {_f(s['mae_model'], True)} | {_f(s['mae_mark'], True)} |"
                f" {_f(s['mean_model'], True)} | {_f(s['mean_mark'], True)} |"
            )
    else:
        lines.append("No exits in the test window.")
    for label, mt in r.get("multiples", {}).items():
        if not mt.get("n"):
            continue
        lines += [
            "",
            f"Multiples model ({'all periods' if label == 'all' else 'test window'}):"
            f" {mt['n']} out-of-sample company-periods ({mt['n_private']} private);"
            f" R² against the sector-and-period median {_f(mt['oos_r2'])}"
            f" (private deals {_f(mt['oos_r2_private'])}); MAE {_f(mt['mae_model'])} against"
            f" {_f(mt['mae_benchmark'])}; the cumulative error difference rose in"
            f" {_f(mt['share_of_quarters_won'], True)} of quarters.",
        ]
        tm, tb = mt["truncated_sd_model"], mt["truncated_sd_benchmark"]
        lines += [
            "",
            "| α | " + " | ".join(str(k) for k in tm) + " |",
            "|---|" + "---|" * len(tm),
            "| model | " + " | ".join(_f(v) for v in tm.values()) + " |",
            "| median rule | " + " | ".join(_f(v) for v in tb.values()) + " |",
        ]
        for split, rows in mt["splits"].items():
            cells = "; ".join(
                f"{k} {_f(v['model'])} against {_f(v['benchmark'])} (n {v['n']:.0f})"
                for k, v in rows.items()
            )
            lines.append(f"\nBy {split}: {cells}.")
    l2 = r.get("layer2_test", {})
    lines += ["", "## Layer 2 on test-window trades", ""]
    if l2.get("n"):
        lines += [
            "| Required return from | Required return MAE | Mid price MAE | 80% band "
            "coverage | Bid-ask coverage (target 50%) |",
            "|---|---|---|---|---|",
        ]
        for name in ("selected", "fallback only"):
            s = l2[name]
            lines.append(
                f"| {name} | {_f(s['required_return_mae'])} | {_f(s['price_mid_mae'], True)} |"
                f" {_f(s['coverage_80'], True)} | {_f(s['coverage_bid_ask'], True)} |"
            )
        lines.append("\nThe 'fallback only' row is the secondary-trades ablation.")
        if set(l2["selected"]["sources"]) == {"fallback"}:
            lines.append(
                "Every strategy was below the trade cut-off for a learned model, so the"
                " selected model is the fallback and the two rows are the same."
            )
    else:
        lines.append("No trades in the test window: Layer 2 could not be scored on it.")
    if "ablations" in r:
        lines += ["", "## Ablations (Kalman filter with one signal removed)", ""]
        for seg, rows in r["ablations"].items():
            lines += [
                f"{seg.capitalize()} window:",
                "",
                "| Removed | Events | MAE with | MAE without | Loss |",
                "|---|---|---|---|---|",
            ]
            for row in rows:
                lines.append(
                    f"| {row['variant']} | {row['n']} | {_f(row['mae_full'], True)} |"
                    f" {_f(row['mae_variant'], True)} | {_f(row['loss'], True)} |"
                )
            lines.append("")
        lines.append(
            "A positive loss means the signal earns its place; `rolling` compares the"
            " rolling window with the expanding one."
        )
    lines += [
        "",
        "## Specifications tried",
        "",
        f"{r['spec_trials']} specifications were scored on validation data before the test"
        " window was opened.",
        "",
        "## Completion checklist",
        "",
        "Items 1 to 6 were settled before any data; 7 is the data audit, reviewed before"
        " the fit; 8 is the first table above; 9 to 12 are this report with the logs.",
        "",
    ]
    lines += [f"- {item}" for item in CHECKLIST]
    return "\n".join(lines) + "\n"
