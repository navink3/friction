"""`model-evaluation.md` from `model-evaluation.json` (evaluate/stage.py).

Errors on fund values are relative (estimate / truth - 1); errors of the company models
are in their target's units (log multiple, cap rate); probabilities are scored by ROC-AUC,
Brier skill (against forecasting the base rate) and the confusion matrix at the training
base rate.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from typing import Any

MAX_HOLM_ROWS = 40
MEANING = {
    "kpss": "not stationary",
    "jarque_bera": "residuals not normal",
    "ljung_box": "residuals autocorrelated",
    "breusch_pagan": "residual variance uneven",
    "kupiec": "band misses at the wrong rate",
    "christoffersen": "band misses cluster in time",
    "adf": "stationary",
}


def _f(v: Any, digits: int = 3) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, float):
        if math.isnan(v):
            return "-"
        if v != 0 and abs(v) < 10 ** (-digits):
            return f"{v:.1e}"
        return f"{v:,.{digits}f}"
    return str(v)


def _pct(v: Any) -> str:
    return "-" if not isinstance(v, (int, float)) or math.isnan(float(v)) else f"{100 * v:.1f}%"


def _table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    if not rows:
        return ["(none)", ""]
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(c if isinstance(c, str) else _f(c) for c in r) + " |" for r in rows]
    return [*out, ""]


def _get(d: Any, *path: str) -> Any:
    for k in path:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def _untestable(d: Any) -> str | None:
    return d.get("not_testable") if isinstance(d, dict) else None


def not_testable(node: Any, path: str = "") -> Iterator[tuple[str, str]]:
    if isinstance(node, dict):
        if isinstance(node.get("not_testable"), str):
            yield path or "(all)", node["not_testable"]
            return
        for k, v in node.items():
            yield from not_testable(v, f"{path}/{k}" if path else str(k))


def _matrix(labels: Sequence[str], m: Sequence[Sequence[int]]) -> list[str]:
    rows = [[f"**{a}**", *(str(x) for x in r)] for a, r in zip(labels, m, strict=False)]
    return _table(["actual \\ called", *labels], rows)


# ------------------------------------------------------------------ sections


def _fund(ev: dict[str, Any]) -> list[str]:
    seg = ev["scored_window"]
    out = ["## 1. The emitted fund model", ""]
    io = _get(ev, "fund_model", "in_out")
    if io is not None:
        out += ["### In sample against out of sample", ""]
        if _untestable(io):
            out += [f"Not testable: {_untestable(io)}", ""]
        else:
            out += [
                "In sample: the filter fitted once at the lock and replayed over the events it"
                " learned from. Out of sample: the walk-forward, refitted each quarter on what"
                " was known then. Mean absolute relative error.",
                "",
            ]
            rows = [
                [t, s, r["n"], r["in_sample_mae"], r["walk_forward_mae"], r["gap"], r["overfit"]]
                for t, by in io.items()
                for s, r in by.items()
            ]
            out += _table(
                ["truth", "window", "n", "in sample", "out of sample", "gap", "overfit"], rows
            )
    dec = _get(ev, "fund_model", "decisions")
    out += [f"### Confusion matrices ({seg} window)", ""]
    if _untestable(dec):
        return [*out, f"Not testable: {_untestable(dec)}", ""]
    out += [
        "**Direction since the last report** (against B1, the mechanical roll-forward; a move"
        " within ±1% is flat):",
        "",
    ]
    rows = [
        [m, r["n"], r["accuracy"], r["balanced_accuracy"], r["macro_f1"], r["kappa"]]
        for m, r in dec["direction"].items()
    ]
    out += _table(["model", "n", "accuracy", "balanced accuracy", "macro F1", "kappa"], rows)
    for m, r in dec["direction"].items():
        out += [f"{m}:", "", *_matrix(r["labels"], r["matrix"])]
    b = dec["band"]
    o = b["overall"]
    out += [
        "**Band**: where the truth fell against the 80% band (10% expected each side).",
        "",
        *_table(
            ["n", "below", "inside", "above", "Kupiec p", "Christoffersen p"],
            [
                [
                    o["n"],
                    _pct(o["share_below"]),
                    _pct(o["share_inside"]),
                    _pct(o["share_above"]),
                    _get(o, "kupiec", "p"),
                    _get(o, "christoffersen", "p"),
                ]
            ],
        ),
    ]
    rows = [
        [
            col,
            k,
            r["n"],
            _pct(r["share_below"]),
            _pct(r["share_inside"]),
            _pct(r["share_above"]),
            _get(r, "kupiec", "p"),
        ]
        for col, groups in b["groups"].items()
        for k, r in groups.items()
    ]
    out += _table(["by", "group", "n", "below", "inside", "above", "Kupiec p"], rows)
    fl = dec["flags"]
    out += ["**Flags**: the circuit-breaker status against whether the truth missed the band.", ""]
    rows = [[s, r.get("inside", 0), r.get("miss", 0)] for s, r in fl["matrix"].items()]
    out += _table(["status", "inside", "miss"], rows)
    rows = [[s, r["n"], r["mae"], _pct(r["miss_rate"])] for s, r in fl["by_status"].items()]
    out += _table(["status", "n", "mean abs error", "miss rate"], rows)
    det = fl["flag_as_miss_detector"]
    out += [
        f"A flag as a detector of misses: precision {_f(det['precision'])}, recall"
        f" {_f(det['recall'])}, balanced accuracy {_f(det['balanced_accuracy'])}.",
        "",
    ]
    rg = dec["regime"]
    if rg.get("n"):
        out += [
            f"**Regime**: stressed probability against the configured stress periods, {rg['n']}"
            f" quarter ends; ROC-AUC {_f(rg.get('roc_auc'))}, accuracy {_f(rg.get('accuracy'))}.",
            "",
            *_matrix(rg["matrix"]["labels"], rg["matrix"]["matrix"]),
        ]
    return out


def _scored_beside(b: dict[str, Any], label: str) -> list[str]:
    rows = [
        [m, r["n"], r["mae"], r["median_abs"], r["mean_signed"], _pct(r["within_10"])]
        for m, r in b["models"].items()
    ]
    out = _table(["model", "n", "MAE", "median abs", "mean signed", "within 10%"], rows)
    for other in ("emitted model", "B2"):
        dm = b.get(f"against {other}")
        if dm:
            out.append(
                f"{label} against {other}: Diebold-Mariano p {_f(dm['p'])}, relative gain"
                f" {_pct(dm['relative_gain'])}, beats by the frozen rule: {_f(dm['beats'])}."
            )
    return [*out, ""]


def _benchmark(ev: dict[str, Any]) -> list[str]:
    b = ev["fund_benchmark"]
    out = ["## 2. Fund-level benchmarks (D-34, D-42)", ""]
    out += [
        "### The fund ladder",
        "",
        "The model ladder on reported NAVs alone, predicting each fund's return since its last"
        " NAV. A benchmark only: never adopted (its target is the smoothed reported NAV, F-25).",
        "",
    ]
    if _untestable(b) and not b.get("models"):
        out += [f"Not testable: {_untestable(b)}", ""]
    else:
        out += _scored_beside(b, "Fund ladder")
    r = ev.get("replication")
    if r is None:
        return out
    out += [
        "### The replicating portfolio of listed strips",
        "",
        "Each fund valued as the listed claims that match its remaining cash flows: bond"
        " strips priced on the government curve and gain strips priced at the strategy"
        " index. It reads no reported NAV and no mark, so it is an independent cross-check;"
        " it is never adopted and feeds no valuation.",
        "",
    ]
    if _untestable(r) and not r.get("models"):
        return [*out, f"Not testable: {_untestable(r)}", ""]
    if r.get("events"):
        out += [
            f"Valued {_f(r['n'])} of {_f(r['events'])} events (a fund older than its"
            " strategy's horizon has no strips left to price).",
            "",
        ]
    out += _scored_beside(r, "Replication")
    rows = [
        [s, e["horizon_years"], e["own_years"], e["bond_total"], e["gain_total"], e["calls_total"]]
        for s, e in (r.get("exposures") or {}).items()
    ]
    out += [
        "Strip exposures per unit of commitment, summed over the fund's life to the horizon"
        " (years estimated from the strategy's own funds; the rest are pooled):",
        "",
        *_table(
            ["strategy", "horizon, years", "own years", "bond strips", "gain strips", "calls"],
            rows,
        ),
    ]
    return out


def _factor(ev: dict[str, Any]) -> list[str]:
    f = ev["factor_model"]
    out = ["## 3. Factor model (Dimson regressions)", ""]
    if _untestable(f):
        return [*out, f"Not testable: {_untestable(f)}", ""]
    rows = []
    for s, r in f.items():
        d = r["diagnostics"]
        st = d["stationarity"]
        unit = [k for k, v in st.items() if v.get("verdict") == "unit root"]
        vif_max = max(d["vif"].values()) if d["vif"] else float("nan")
        rows.append(
            [
                s,
                r["in_sample"]["n"],
                r["in_sample"]["mae"],
                r["validation"]["mae"],
                r["in_sample"]["r2"],
                r["overfit"],
                ", ".join(unit) or "none",
                _get(d, "jarque_bera", "p"),
                _get(d, "ljung_box", "p"),
                _get(d, "breusch_pagan", "p"),
                vif_max,
            ]
        )
    out += _table(
        [
            "strategy",
            "n",
            "in-sample MAE",
            "validation MAE",
            "R²",
            "overfit",
            "unit root (ADF and KPSS)",
            "Jarque-Bera p",
            "Ljung-Box p",
            "Breusch-Pagan p",
            "max VIF",
        ],
        rows,
    )
    return out


def _companies(ev: dict[str, Any]) -> list[str]:
    c = ev["company_models"]
    out = ["## 4. Company models (the model ladder)", ""]
    if _untestable(c):
        return [*out, f"Not testable: {_untestable(c)}", ""]
    for table, r in c.items():
        out += [f"### {table}", ""]
        io = r["in_out"]
        if _untestable(io):
            out += [f"Not testable: {_untestable(io)}", ""]
        else:
            out += [
                f"{_f(io['n_train'])} training rows, {_f(io['n_validation'])} validation rows.",
                "",
            ]
            rows = [
                [
                    name,
                    m["in_sample"]["mae"],
                    m["cross_validated"]["mae"],
                    m["cv_mae_sd"],
                    _get(m, "validation", "mae"),
                    m["gap"],
                    m["overfit"],
                ]
                for name, m in io["rungs"].items()
            ]
            out += _table(
                ["rung", "in sample", "k-fold", "k-fold sd", "validation", "gap", "overfit"], rows
            )
        s = r.get("search")
        if s is not None:
            out += ["**Hyperparameter search** (nested k-fold; one-standard-error rule):", ""]
            if _untestable(s):
                out += [f"Not testable: {_untestable(s)}", ""]
            else:
                rows = [
                    [
                        rung,
                        f"{x['method']} ({x['settings_scored']} of {x['grid_size']})",
                        _kv(x["frozen"]),
                        _kv(x["tuned"]),
                        x["nested"]["mae_frozen"],
                        x["nested"]["mae_tuned"],
                        _get(x, "validation", "mae_frozen"),
                        _get(x, "validation", "mae_tuned"),
                        x["eligible"],
                    ]
                    for rung, x in s["rungs"].items()
                ]
                out += _table(
                    [
                        "rung",
                        "search",
                        "frozen",
                        "tuned",
                        "nested MAE frozen",
                        "nested MAE tuned",
                        "validation frozen",
                        "validation tuned",
                        "eligible",
                    ],
                    rows,
                )
        sh = r.get("shap")
        if sh is not None:
            if _untestable(sh):
                out += [f"SHAP: not testable: {_untestable(sh)}", ""]
            elif not sh.get("explained"):
                out += [f"SHAP: the chosen rung is {sh['chosen']}, {sh['reason']}.", ""]
            else:
                top = list(sh["mean_abs_shap"].items())[:10]
                out += [
                    f"**SHAP values** of the chosen rung ({sh['chosen']}) on {_f(sh['rows'])}"
                    f" validation rows, in `{sh['values_file']}`; base plus SHAP values differs"
                    f" from the prediction by at most {_f(sh['additivity_error'], 6)}.",
                    "",
                    *_table(["feature", "mean |SHAP|"], top),
                ]
        out += _challengers(r.get("challengers"), ev["scored_window"])
    return out


def _verdict_row(name: str, x: dict[str, Any]) -> list[Any]:
    cv, va = x.get("cross_validated") or {}, x.get("validation") or {}
    return [
        name,
        cv.get("mae_frozen"),
        cv.get("mae_challenger"),
        va.get("mae_frozen"),
        va.get("mae_challenger"),
        va.get("n"),
        x.get("eligible"),
    ]


VERDICT_HEADER = [
    "challenger",
    "k-fold frozen",
    "k-fold challenger",
    "validation frozen",
    "validation challenger",
    "validation rows",
    "eligible",
]


def _challengers(ch: Any, seg: str) -> list[str]:
    if ch is None:
        return []
    out = ["**Challengers to the frozen design** (D-38 to D-40), mean absolute error:", ""]
    if _untestable(ch):
        return [*out, f"Not testable: {_untestable(ch)}", ""]
    rows, notes = [], []
    labels = {
        "full_features": "full company feature list",
        "ev_ebitda": "EV/EBITDA, profitable rows",
    }
    for key, label in labels.items():
        x = ch.get(key)
        if x is None:
            continue
        if _untestable(x):
            notes.append(f"{label}: not testable ({_untestable(x)}).")
            continue
        rows.append(_verdict_row(f"{label} ({x['chosen']} rung)", x))
    q = ch.get("quantile_levels") or {}
    if _untestable(q):
        notes.append(f"quantile-transformed levels: not testable ({_untestable(q)}).")
    for rung, x in (q.get("rungs") or {}).items():
        rows.append(_verdict_row(f"{rung}, levels quantile-transformed", x))
    out += [
        f"The frozen design's ladder chose the {ch['frozen']['chosen']} rung. Each challenger"
        " is scored on the same rows as the frozen design; one is eligible only if it beats"
        " it on validation by the frozen rule.",
        "",
        *_table(VERDICT_HEADER, rows),
    ]
    if notes:
        out += [" ".join(notes), ""]
    present = (ch.get("full_features") or {}).get("share_present") or {}
    if present:
        thin = {k: v for k, v in present.items() if v < 0.5}
        if thin:
            out += [
                "Added features present on under half the training rows: "
                + ", ".join(f"{k} ({_pct(v)})" for k, v in thin.items())
                + ".",
                "",
            ]
    return out


def _kv(d: dict[str, Any]) -> str:
    return ", ".join(f"{k} {v}" for k, v in d.items())


def _layer2(ev: dict[str, Any]) -> list[str]:
    r = ev["layer2"]
    out = ["## 5. Layer 2 required-return models", ""]
    if _untestable(r) and not r.get("models"):
        return [*out, f"Not testable: {_untestable(r)}", ""]
    out += [f"{_f(r['n_train'])} earlier and {_f(r['n_validation'])} later trades.", ""]
    rows = [
        [m, x["in_sample"]["mae"], x["validation"]["mae"], x["gap"], x["overfit"]]
        for m, x in r.get("models", {}).items()
    ]
    out += _table(["model", "in sample MAE", "later trades MAE", "gap", "overfit"], rows)
    return out + _layer2_features(ev.get("layer2_features"))


def _layer2_features(c: Any) -> list[str]:
    if c is None:
        return []
    out = ["**Challenger: further required-return features** (D-41)", ""]
    if _untestable(c):
        return [*out, f"Not testable: {_untestable(c)}", ""]
    rows = [
        [
            m,
            x["validation"]["mae_frozen"],
            x["validation"]["mae_challenger"],
            x["validation"]["n"],
            x["eligible"],
        ]
        for m, x in c["models"].items()
    ]
    present = ", ".join(f"{k} {_pct(v)}" for k, v in c["share_present"].items())
    return [
        *out,
        "The same model on the frozen features and with the further features added, fitted"
        " on the earlier trades and scored on the later ones.",
        "",
        *_table(
            ["model", "later trades, frozen", "later trades, challenger", "trades", "eligible"],
            rows,
        ),
        f"Share of training trades on which each added feature is present: {present}.",
        "",
    ]


def _classifiers(ev: dict[str, Any]) -> list[str]:
    seg = ev["scored_window"]
    c = ev["classifiers"]
    out = ["## 6. Classifiers (D-33)", ""]
    if _untestable(c):
        return [*out, f"Not testable: {_untestable(c)}", ""]
    out += [
        "Rungs climb simplest first; one replaces the current choice only if it beats it on"
        " Brier loss by the frozen rule. A probability above the training base rate is called"
        " positive. Probabilities are reported, never used in a valuation.",
        "",
    ]
    for task, r in c.items():
        out += [f"### {task}", ""]
        if isinstance(r.get("not_testable"), str):
            out += [f"Not testable: {r['not_testable']}", ""]
            continue
        n = r["counts"]
        out += [
            f"{r['description']}. Training {_f(n['train'])} rows ({_f(n['train_positive'])}"
            f" positive, from {_f(n['train_positive_groups'])} groups); {seg}"
            f" {_f(n['validation'])} rows ({_f(n['validation_positive'])} positive)."
            + (f" {r['note']}" if r.get("note") else ""),
            "",
        ]
        rows = []
        for name, m in r["models"].items():
            cv, va = m["cross_validated"], m.get("validation") or {}
            rows.append(
                [
                    name,
                    cv["roc_auc"],
                    cv["brier_skill"],
                    cv["balanced_accuracy"],
                    va.get("roc_auc"),
                    va.get("brier_skill"),
                    va.get("balanced_accuracy"),
                    m["overfit"],
                ]
            )
        out += _table(
            [
                "rung",
                "k-fold AUC",
                "k-fold Brier skill",
                "k-fold bal. acc.",
                f"{seg} AUC",
                f"{seg} Brier skill",
                f"{seg} bal. acc.",
                "overfit",
            ],
            rows,
        )
        chosen = r["chosen"]
        va = r["models"][chosen].get("validation")
        if va:
            cm = va["confusion"]
            out += [
                f"Chosen: **{chosen}**. Its {seg} confusion matrix:",
                "",
                *_table(
                    ["actual \\ called", "negative", "positive"],
                    [["**negative**", cm["tn"], cm["fp"]], ["**positive**", cm["fn"], cm["tp"]]],
                ),
            ]
        dm = _get(r, "against_benchmark", "validation")
        if dm:
            out += [
                f"Against the benchmark ({r['benchmark']}) on {seg}: Diebold-Mariano p"
                f" {_f(dm['p'])}, Brier gain {_pct(dm['relative_gain'])}. Eligible (D-35):"
                f" {_f(r['eligible'])}.",
                "",
            ]
    return out


def _holm(ev: dict[str, Any]) -> list[str]:
    h = ev["multiple_testing"]
    out = [
        "## 7. Diagnostic tests, adjusted for multiple testing",
        "",
        f"{h['n']} diagnostic tests, Holm-adjusted together at {h['alpha']}: {h['rejected']}"
        " rejected after adjustment.",
        "",
    ]
    rejected = [t for t in h["tests"] if t["rejected"]]
    problems = [t for t in rejected if not t["test"].endswith(("/adf",))]
    stationary = [t for t in rejected if t["test"].endswith("/adf")]
    out += [
        "Rejections that point to a problem (the test's null hypothesis is the healthy case):",
        "",
    ]
    rows = [
        [t["test"], MEANING[t["test"].rsplit("/", 1)[-1]], t["p"], t["p_holm"]] for t in problems
    ]
    out += _table(["test", "finding", "p", "p (Holm)"], rows[:MAX_HOLM_ROWS])
    out += [
        f"ADF rejections, which mean the series is stationary (a unit root is its null):"
        f" {len(stationary)}"
        + (
            ": " + ", ".join(t["test"].removesuffix("/adf") for t in stationary)
            if stationary
            else ""
        )
        + ". Stationarity verdicts combine ADF with KPSS (section 3).",
        "",
    ]
    return out


def _sensitivity(ev: dict[str, Any]) -> list[str]:
    s = ev.get("sensitivity")
    if s is None:
        return []
    out = ["## 8. Sensitivity of price to required return and exit timing (D-43)", ""]
    if _untestable(s):
        return [*out, f"Not testable: {_untestable(s)}", ""]
    out += [
        "Price as a percentage of fair value for a representative stake of each strategy"
        " (100 of fair value, the strategy's median age and unfunded share), through the"
        " pacing model and the price equation. This describes the price equation; it is not"
        " a forecast.",
        "",
    ]
    rows = [
        [
            k,
            int(v["funds"]),
            f"{v['age']:.1f}",
            _pct(v["unfunded_share"]),
            _pct(v["growth"]),
            f"{v['per_point_of_return']:+.2f}",
            f"{v['per_year_of_delay']:+.2f}",
        ]
        for k, v in s.items()
    ]
    middle = next(iter(s.values()))["middle_return"]
    out += _table(
        [
            "strategy",
            "funds",
            "age, years",
            "unfunded / NAV",
            "asset growth",
            "price change per point of required return",
            f"per year of later exits (at {100 * middle:.0f}%)",
        ],
        rows,
    )
    for k, v in s.items():
        header = [
            "required return",
            *(f"exits {x:+.0f}y" if x else "as projected" for x in v["life_shifts_years"]),
        ]
        rows = [
            [f"{100 * r:.0f}%", *(f"{x:.1f}" for x in line)]
            for r, line in zip(v["required_returns"], v["price_pct_fv"], strict=True)
        ]
        out += [f"**{k}**", "", *_table(header, rows)]
    return out


def _plots(ev: dict[str, Any]) -> list[str]:
    plots = ev.get("plots")
    if not plots:
        return []
    out = ["## 9. Plots", ""]
    for p in plots:
        out += [f"![{p['caption']}]({p['file']})", "", p["caption"], ""]
    return out


def render(ev: dict[str, Any], title: str) -> str:
    seg = ev["scored_window"]
    out = [
        f"# {title}",
        "",
        f"Scored window: **{seg}**. Known at {ev['known_at']}; lock {ev['windows']['lock']}."
        f" Truth: {ev['truth']}.",
        "",
        *([ev["note"], ""] if ev.get("note") else []),
    ]
    el = ev["eligible"]
    if seg == "test":
        out += [
            "## Challengers that beat their benchmark on the test window",
            "",
            "For information only. The test window is looked at once, after every choice is"
            " made: nothing is adopted from it (D-35).",
            "",
        ]
        out += (
            _table(["kind", "name", "what"], [[e["kind"], e["name"], e["what"]] for e in el])
            if el
            else ["None.", ""]
        )
    else:
        out += ["## Challengers eligible for adoption (D-35)", ""]
        if el:
            out += [
                "Each beat the frozen choice by the frozen rule. Adopting one is a separate"
                " step: a logged decision, a re-freeze and a fresh fit, before the test"
                " window is opened.",
                "",
                *_table(["kind", "name", "what"], [[e["kind"], e["name"], e["what"]] for e in el]),
            ]
        else:
            out += ["None: every frozen choice stands.", ""]
    nt = list(not_testable(ev))
    out += ["## What could not be tested", ""]
    out += _table(["part", "why"], [[p, w] for p, w in nt]) if nt else ["Everything ran.", ""]
    sections = (
        _fund,
        _benchmark,
        _factor,
        _companies,
        _layer2,
        _classifiers,
        _holm,
        _sensitivity,
        _plots,
    )
    for section in sections:
        out += section(ev)
    return "\n".join(out).rstrip() + "\n"
