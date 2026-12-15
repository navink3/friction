"""Score several models through the harness and write the comparison."""

from __future__ import annotations

from typing import Any, Literal

import pandas as pd

from friction import config
from friction.backtest.harness import walk_forward
from friction.backtest.interface import FundValuer
from friction.backtest.metrics import (
    breakdown,
    leakage_by_horizon,
    leakage_features,
    leakage_test,
    realised_leakage,
    stress_label,
    summary,
    with_errors,
)
from friction.store import PointInTimeStore


def evaluate(
    models: list[FundValuer],
    store: PointInTimeStore,
    events: pd.DataFrame,
    window: Literal["expanding", "rolling"] = "expanding",
    allow_test: bool = False,
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    for model in models:
        pred = walk_forward(model, store, events, window=window, allow_test=allow_test)
        scored = leakage_features(store, with_errors(pred))
        scored["period"] = stress_label(scored["as_of"])
        results[model.name] = {
            "summary": summary(scored),
            "by_period": breakdown(scored, "period"),
            "by_strategy": breakdown(scored, "strategy"),
            "by_segment": breakdown(scored, "segment"),
            "leakage": leakage_test(scored),
            "leakage_by_horizon": leakage_by_horizon(scored),
            "realised": realised_leakage(scored),
            "scored": scored,
        }
    return results


def acceptance(results: dict[str, dict[str, Any]], model: str) -> dict[str, bool | None]:
    """Acceptance thresholds for `model`, against B2 (None where not applicable)."""
    t = config.load("thresholds")["layer1"]
    m, b2 = results[model], results["B2"]
    s = m["summary"]
    lo, hi = t["coverage_80"]
    cov = s.get("coverage80")
    return {
        "mae_20pct_below_b2": s["mae"] <= t["mae_vs_b2_max_ratio"] * b2["summary"]["mae"],
        "signed_error_not_significant": s["signed_p"] >= t["signed_error_p_min"],
        "coverage_77_83": None if cov is None else lo <= cov <= hi,
        "leakage_not_significant": m["leakage"]["joint_p"] >= t["leakage_p_min"],
        "realised_leakage_below_b2": m["realised"]["L"] < b2["realised"]["L"],
    }


def _fmt(x: Any, pct: bool = False) -> str:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "–"
    if isinstance(x, bool):
        return "yes" if x else "no"
    return f"{100 * x:.2f}%" if pct else f"{x:.3g}"


def render(results: dict[str, dict[str, Any]], title: str) -> str:
    lines = [
        f"# {title}",
        "",
        "## Overall",
        "",
        "| Model | Events | MAE | Mean signed | Signed p | Coverage 80 | Pinball | "
        "Leakage joint p | Realised leakage (bps) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        s = r["summary"]
        lines.append(
            f"| {name} | {int(s['n'])} | {_fmt(s.get('mae'), True)} | "
            f"{_fmt(s.get('mean_signed'), True)} | {_fmt(s.get('signed_p'))} | "
            f"{_fmt(s.get('coverage80'), True)} | {_fmt(s.get('pinball'))} | "
            f"{_fmt(r['leakage'].get('joint_p'))} | {_fmt(r['realised']['L_bps'])} |"
        )
    for section, key in (("By period", "by_period"), ("By strategy", "by_strategy")):
        lines += [
            "",
            f"## {section}",
            "",
            "| Model | Group | Events | MAE | Mean signed |",
            "|---|---|---|---|---|",
        ]
        for name, r in results.items():
            for group, row in r[key].iterrows():
                lines.append(
                    f"| {name} | {group} | {int(row['n'])} | {_fmt(row['mae'], True)}"
                    f" | {_fmt(row['mean_signed'], True)} |"
                )
    lines += [
        "",
        "## Leakage test coefficients",
        "",
        "| Model | Feature | Coefficient | p |",
        "|---|---|---|---|",
    ]
    for name, r in results.items():
        for feat, coef in r["leakage"].get("coef", {}).items():
            lines.append(f"| {name} | {feat} | {coef:.4f} | {r['leakage']['p'][feat]:.3g} |")
    return "\n".join(lines) + "\n"
