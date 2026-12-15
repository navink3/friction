"""Plots of the model evaluation (coverage plots, error curves and
sensitivity surfaces; D-43).

Each plot is drawn from the finished evaluation alone, so every value plotted is also in
the evaluation's JSON and in the report's tables.

- `coverage.png`: the share of truths inside the 80% band, overall and by strategy, tier
  and period, against the acceptance range.
- `error-curves.png`: the share of estimates within each error of the truth for the
  emitted model, B2 and B1; and the error saved against B2 over time.
- `in-and-out-of-sample.png`: each ladder rung's error on its training rows and on
  grouped folds.
- `calibration.png`: each classifier's predicted probability against what happened.
- `sensitivity.png`: price as a percentage of fair value over required return and exit
  timing, per strategy.

A plot whose section could not be tested is not drawn. Images carry no timestamp or
version stamp, so two runs of the same evaluation write identical files.

Colour is used for one job per plot: one hue for a single series, three fixed hues for
the three fund models (checked for colour-blind separation), and two opposite hues around
a neutral grey for a price above or below fair value.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from friction import config

SURFACE, INK, INK_SECONDARY = "#ffffff", "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BLUE_LIGHT, BLUE_DARK = "#84b9f3", "#1757ac"
RED, NEUTRAL = "#ec4647", "#efefef"
MODEL_COLOURS = {"emitted model": BLUE, "B2": ORANGE, "B1": AQUA}
DPI = 150


def _pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg")  # files only: no window, no display needed
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",  # ships with matplotlib: the same on every machine
            "font.size": 9,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_SECONDARY,
            "axes.titlecolor": INK,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "text.color": INK,
            "legend.frameon": False,
        }
    )
    return plt


def _quiet(ax: Any, grid: str | None = "y") -> None:
    """Recessive axes: a baseline, hairline gridlines on the value axis, nothing else."""
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8)


def _save(fig: Any, path: Path) -> None:
    fig.savefig(path, dpi=DPI, metadata={"Software": None}, facecolor=SURFACE)
    _pyplot().close(fig)


def _ok(node: Any) -> bool:
    return isinstance(node, dict) and "not_testable" not in node


# ---------------------------------------------------------------------- coverage


def coverage(ev: dict[str, Any], path: Path) -> str | None:
    band = (ev.get("fund_model", {}).get("decisions") or {}).get("band")
    if not isinstance(band, dict) or not _ok(band):
        return None
    plt = _pyplot()
    rows: list[tuple[str, float, int]] = [
        ("All", band["overall"]["share_inside"], band["overall"]["n"])
    ]
    breaks = [1]
    for by, groups in band["groups"].items():
        for name, r in groups.items():
            label = f"Tier {name}" if by == "tier" else str(name).replace("_", " ").capitalize()
            rows.append((label, r["share_inside"], r["n"]))
        breaks.append(len(rows))
    lo, hi = config.load("thresholds")["layer1"]["coverage_80"]
    target = float(band["expected"]["inside"])
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(rows) + 1.3))
    y = np.arange(len(rows))[::-1]
    ax.axvspan(100 * lo, 100 * hi, color=NEUTRAL, linewidth=0)
    ax.axvline(100 * target, color=AXIS, linewidth=1)
    values = np.array([100 * r[1] for r in rows])
    ax.hlines(y, 100 * target, values, color=BLUE_LIGHT, linewidth=2)
    ax.plot(values, y, "o", color=BLUE, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
    for yi, (_, share, n) in zip(y, rows, strict=True):
        ax.text(104, yi, f"{100 * share:.0f}%  (n = {n:,})", va="center", color=INK, fontsize=8)
    for b in breaks[:-1]:
        ax.axhline(len(rows) - b - 0.5, color=GRID, linewidth=0.8)
    ax.set_yticks(y, [r[0] for r in rows])
    left = min(40.0, float(values.min()) - 5)
    ax.set_xlim(left, 124)
    ticks = [t for t in (0, 20, 40, 60, 80, 100) if t >= left]
    ax.set_xticks(ticks, [f"{t}%" for t in ticks])
    ax.set_ylim(-0.7, len(rows) - 0.3)
    _quiet(ax, grid=None)
    ax.set_title(f"Truths inside the {100 * target:.0f}% band ({ev['scored_window']} window)")
    ax.set_xlabel(
        f"Share inside the band; shaded: the acceptance range, {100 * lo:.0f}% to {100 * hi:.0f}%"
    )
    fig.tight_layout()
    _save(fig, path)
    return "Band coverage, overall and by strategy, data tier and stress period."


# ------------------------------------------------------------------- error curves


def error_curves(ev: dict[str, Any], path: Path) -> str | None:
    c = ev.get("fund_model", {}).get("curves")
    if not _ok(c):
        return None
    plt = _pyplot()
    saved = c.get("saved_against_B2")
    fig, axes = plt.subplots(1, 2 if saved else 1, figsize=(10.0 if saved else 5.2, 3.6))
    ax = axes[0] if saved else axes
    x = 100 * np.asarray(c["thresholds"], dtype=float)
    for name, shares in c["within"].items():
        ax.plot(
            x,
            100 * np.asarray(shares),
            color=MODEL_COLOURS.get(name, INK_SECONDARY),
            linewidth=2,
            label=name,
            solid_capstyle="round",
        )
    ax.set_xlim(0, x.max())
    ax.set_ylim(0, 102)
    ax.set_xticks([0, 10, 20, 30, 40, 50], ["0%", "10%", "20%", "30%", "40%", "50%"])
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    _quiet(ax)
    ax.legend(loc="lower right", handlelength=1.4)
    ax.set_title(f"Estimates within each error of the truth (n = {c['n']:,})")
    ax.set_xlabel("Absolute error, % of the truth")
    ax.set_ylabel("Share of estimates")
    if saved:
        ax = axes[1]
        import matplotlib.dates as mdates
        import pandas as pd

        dates = pd.to_datetime(saved["dates"])
        total = np.asarray(saved["cumulative"], dtype=float)
        ax.axhline(0, color=AXIS, linewidth=1)
        ax.plot(dates, total, color=BLUE, linewidth=2, solid_capstyle="round")
        ax.fill_between(dates, 0, total, color=BLUE, alpha=0.10, linewidth=0)
        ax.plot(
            dates[-1], total[-1], "o", color=BLUE, markersize=8,
            markeredgecolor=SURFACE, markeredgewidth=2,
        )  # fmt: skip
        ax.annotate(
            f"{total[-1]:+.2f}", (dates[-1], total[-1]), textcoords="offset points",
            xytext=(8, 0), va="center", color=INK, fontsize=8,
        )  # fmt: skip
        ax.margins(x=0.12)
        ticks = mdates.AutoDateLocator(minticks=3, maxticks=6)
        ax.xaxis.set_major_locator(ticks)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ticks))
        _quiet(ax)
        ax.set_title("Error saved against B2, running total")
        ax.set_xlabel("Event date")
        ax.set_ylabel("B2's absolute error less the model's (NAVs)")
    fig.tight_layout()
    _save(fig, path)
    return (
        "Left: how many estimates fall within each error of the truth (higher is better)."
        " Right: the running total of B2's absolute error less the emitted model's, which"
        " rises while the model is the more accurate."
    )


# ------------------------------------------------------------- in and out of sample


def in_out(ev: dict[str, Any], path: Path) -> str | None:
    tables = {
        name: t["in_out"]["rungs"]
        for name, t in (ev.get("company_models") or {}).items()
        if isinstance(t, dict) and _ok(t.get("in_out")) and t["in_out"].get("rungs")
    }
    if not tables:
        return None
    plt = _pyplot()
    most = max(len(r) for r in tables.values())
    fig, axes = plt.subplots(
        1,
        len(tables),
        figsize=(5.0 * len(tables), 0.34 * most + 1.9),
        squeeze=False,
        layout="constrained",
    )
    for ax, (name, rungs) in zip(axes[0], tables.items(), strict=True):
        names = list(rungs)
        y = np.arange(len(names))[::-1]
        inside = np.array([rungs[n]["in_sample"]["mae"] for n in names], dtype=float)
        folds = np.array([rungs[n]["cross_validated"]["mae"] for n in names], dtype=float)
        ax.hlines(y, inside, folds, color=AXIS, linewidth=2)
        ring = {"markersize": 8, "markeredgecolor": SURFACE, "markeredgewidth": 2}
        ax.plot(inside, y, "o", color=BLUE_LIGHT, label="in sample", **ring)
        ax.plot(folds, y, "o", color=BLUE_DARK, label="grouped folds", **ring)
        ax.set_yticks(y, [n.replace("_", " ") for n in names])
        ax.set_xlim(0, 1.12 * float(np.nanmax([inside, folds])))
        ax.set_ylim(-0.7, len(names) - 0.3)
        _quiet(ax, grid="x")
        ax.set_title(f"{name.replace('_', ' ').capitalize()}: error in and out of sample")
        ax.set_xlabel("Mean absolute error")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, handlelength=1.0)
    _save(fig, path)
    return (
        "Each rung of the ladder: its error on the rows it was fitted on and on grouped"
        " folds it did not see. A long line is a model that memorises."
    )


# -------------------------------------------------------------------- calibration


def calibration(ev: dict[str, Any], path: Path) -> str | None:
    tasks = {}
    for task, r in (ev.get("classifiers") or {}).items():
        if not _ok(r) or not isinstance(r.get("models"), dict):
            continue
        bins = (r["models"].get(r.get("chosen")) or {}).get("calibration", {}).get("bins") or []
        if len(bins) >= 2:
            tasks[task] = (r["chosen"], bins)
    if not tasks:
        return None
    plt = _pyplot()
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.4 * len(tasks), 3.5), squeeze=False)
    for ax, (task, (chosen, bins)) in zip(axes[0], tasks.items(), strict=True):
        p = 100 * np.array([b["mean_prob"] for b in bins], dtype=float)
        o = 100 * np.array([b["observed"] for b in bins], dtype=float)
        top = 1.15 * max(float(p.max()), float(o.max()), 1e-9)
        ax.plot([0, top], [0, top], color=AXIS, linewidth=1)
        ax.plot(p, o, color=BLUE_LIGHT, linewidth=2, solid_capstyle="round")
        ax.plot(
            p, o, "o", color=BLUE, markersize=8, markeredgecolor=SURFACE,
            markeredgewidth=2, clip_on=False, zorder=3,
        )  # fmt: skip
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_aspect("equal")
        _quiet(ax)
        ax.set_title(f"{task.replace('_', ' ').capitalize()} ({chosen.replace('_', ' ')})")
        ax.set_xlabel("Predicted probability, %")
    axes[0][0].set_ylabel("Share that happened, %")
    fig.tight_layout()
    _save(fig, path)
    return (
        f"Each classifier's chosen rung on the {ev['scored_window']} window: rows grouped by"
        " predicted probability, against the share that happened. On the diagonal, a"
        " predicted probability means what it says."
    )


# -------------------------------------------------------------------- sensitivity


def sensitivity(ev: dict[str, Any], path: Path) -> str | None:
    s = ev.get("sensitivity")
    if not _ok(s) or not s:
        return None
    plt = _pyplot()
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    grids = {k: np.asarray(v["price_pct_fv"], dtype=float) for k, v in s.items()}
    spread = max(float(np.abs(g - 100.0).max()) for g in grids.values())
    norm = TwoSlopeNorm(vmin=100 - spread, vcenter=100.0, vmax=100 + spread)
    cmap = LinearSegmentedColormap.from_list("discount_premium", [RED, NEUTRAL, BLUE])
    cols = min(3, len(grids))
    rows = -(-len(grids) // cols)
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(3.5 * cols + 1.3, 3.0 * rows + 0.5),
        squeeze=False,
        layout="constrained",
    )
    mesh = None
    for ax, (strategy, grid) in zip(axes.ravel(), grids.items(), strict=False):
        v = s[strategy]
        returns, shifts = v["required_returns"], v["life_shifts_years"]
        mesh = ax.pcolormesh(grid, cmap=cmap, norm=norm, edgecolors=SURFACE, linewidth=1.5)
        ax.invert_yaxis()
        ax.set_xticks(np.arange(len(shifts)) + 0.5, [f"{x:+.0f}" if x else "0" for x in shifts])
        step = max(1, len(returns) // 5)
        ax.set_yticks(
            np.arange(0, len(returns), step) + 0.5,
            [f"{100 * r:.0f}%" for r in returns[::step]],
        )
        for side in ax.spines.values():
            side.set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(strategy.replace("_", " ").capitalize())
        ax.set_xlabel("Exits earlier (-) or later (+), years")
    for ax in axes[:, 0]:
        ax.set_ylabel("Required return")
    for ax in axes.ravel()[len(grids) :]:
        ax.set_visible(False)
    bar = fig.colorbar(mesh, ax=axes, fraction=0.03, pad=0.02)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)
    bar.set_label("Price, % of fair value (100 = fair value)")
    _save(fig, path)
    return (
        "Price as a percentage of fair value for a representative stake of each strategy:"
        " the buyer's required return down, the timing of exits across. Red is a discount,"
        " blue a premium, grey fair value."
    )


PLOTS = {
    "coverage.png": coverage,
    "error-curves.png": error_curves,
    "in-and-out-of-sample.png": in_out,
    "calibration.png": calibration,
    "sensitivity.png": sensitivity,
}


def draw(ev: dict[str, Any], out_dir: Path) -> list[dict[str, str]]:
    """Draw every plot the evaluation supports into `out_dir`; returns each one's file
    (relative to the report) and caption."""
    out = []
    for name, plot in PLOTS.items():
        out_dir.mkdir(parents=True, exist_ok=True)
        caption = plot(ev, out_dir / name)
        if caption:
            out.append({"file": f"{out_dir.name}/{name}", "caption": caption})
    return out
