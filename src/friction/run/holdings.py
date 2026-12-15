"""Holdings-level tests: exits as truth, and the multiples model scored
on its own.

**Exits** are the cleanest truth: a holding's realised value, against the model's value of
that holding one and two quarters earlier and against the manager's mark standing then. The
implied value of the whole position is proceeds over the share sold (a full exit if not
given).

**The multiples model** is walked forward a quarter at a time: fitted on what was known at
each quarter end, it predicts the log EV/revenue of every listed company-period and private
deal that appears in the next quarter, against the practitioners' rule (the sector-and-
period median). Reported: out-of-sample R² against that rule; the cumulative error
difference over time (a steady rise, not one lucky period); the α-truncated standard
deviation for α from 1% to 33%; errors by size, sector and profitability; and errors on
companies the model had seen against companies it had not.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from friction.layer1.holdings.bottom_up import BottomUp
from friction.layer1.holdings.independent import Independent
from friction.layer1.multiples import design, training_table
from friction.ml.ladder import MedianRule
from friction.store import PointInTimeStore

QUARTER = pd.DateOffset(months=3)
ALPHAS = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.33]


# ---------------------------------------------------------------- metrics (pure)


def oos_r2(y: np.ndarray, model: np.ndarray, benchmark: np.ndarray) -> float:
    """1 - SSE(model) / SSE(benchmark): positive means the model beats the benchmark."""
    sse_b = float(np.sum((y - benchmark) ** 2))
    return float(1.0 - np.sum((y - model) ** 2) / sse_b) if sse_b > 0 else float("nan")


def cumulative_difference(errors: pd.DataFrame) -> pd.Series:
    """Running sum, by date, of |benchmark error| - |model error| (rising = the model wins
    steadily). `errors`: as_of, model, benchmark (signed errors)."""
    gain = errors["benchmark"].abs() - errors["model"].abs()
    return gain.groupby(errors["as_of"]).sum().sort_index().cumsum()


def truncated_sd(e: np.ndarray, alpha: float) -> float:
    """Standard deviation of the errors between the α and 1 - α quantiles."""
    e = np.asarray(e, dtype=float)
    e = e[np.isfinite(e)]
    if len(e) < 3:
        return float("nan")
    lo, hi = np.quantile(e, [alpha, 1.0 - alpha])
    core = e[(e >= lo) & (e <= hi)]
    return float(np.std(core, ddof=1)) if len(core) > 1 else float("nan")


def truncated_curve(e: np.ndarray, alphas: Sequence[float] = ALPHAS) -> dict[float, float]:
    return {a: truncated_sd(e, a) for a in alphas}


def split_errors(df: pd.DataFrame) -> dict[str, dict[str, dict[str, float]]]:
    """MAE of model and benchmark by size tercile, sector, profitability and whether the
    company was seen in training. `df`: model, benchmark, log_revenue, sector, margin, seen."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    size = pd.qcut(df["log_revenue"], 3, labels=["small", "mid", "large"], duplicates="drop")
    groups = {
        "size": size,
        "sector": df["sector"].astype(str),
        "profit": np.where(df["margin"] > 0, "profitable", "loss-making"),
        "company": np.where(df["seen"], "seen", "unseen"),
    }
    for name, key in groups.items():
        out[name] = {
            str(k): {
                "n": float(len(g)),
                "model": float(g["model"].abs().mean()),
                "benchmark": float(g["benchmark"].abs().mean()),
            }
            for k, g in df.groupby(np.asarray(key))
        }
    return out


# ---------------------------------------------------------------- the multiples walk


def multiples_walk(store: PointInTimeStore, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Out-of-sample errors of the multiples model and the median rule, quarter by quarter.
    One row per company-period first known in (q, q + 1 quarter], for q from `start` to
    `end` - 1 quarter."""
    ind = Independent()
    rows = []
    q = pd.Timestamp(start)
    while q + QUARTER <= end:
        snap, nxt = store.as_known(q), store.as_known(q + QUARTER)
        ind.fit(snap)
        past = training_table(snap)
        new = training_table(nxt)
        if ind.multiple is None or past.empty or new.empty:
            q += QUARTER
            continue
        # First known in the quarter (listed results arrive weeks after the period they
        # describe, so selecting by as_of would never score them).
        key = ["group", "as_of", "private"]
        seen_rows = pd.MultiIndex.from_frame(past[key])
        new = new[~pd.MultiIndex.from_frame(new[key]).isin(seen_rows)]
        if len(new):
            x_new, _, _ = design(new, ind.sectors)
            model = ind.multiple.predict(x_new)
            x_past, _, _ = design(past, ind.sectors)
            bench = MedianRule(["sector", "period"]).fit(x_past, past["target"].to_numpy())
            y = new["target"].to_numpy()
            rows.append(
                pd.DataFrame(
                    {
                        "as_of": new["as_of"].to_numpy(),
                        "fit_at": q,
                        "group": new["group"].to_numpy(),
                        "sector": new["sector"].to_numpy(),
                        "private": new["private"].to_numpy(),
                        "log_revenue": new["log_revenue"].to_numpy(),
                        "margin": new["margin"].to_numpy(),
                        "y": y,
                        "model": model - y,
                        "benchmark": bench.predict(x_new) - y,
                        "seen": new["group"].isin(set(past["group"])).to_numpy(),
                        "rung": ind.rungs.get("multiple"),
                    }
                )
            )
        q += QUARTER
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def multiples_tests(errors: pd.DataFrame) -> dict[str, Any]:
    if errors.empty:
        return {"n": 0}
    y = errors["y"].to_numpy()
    model = errors["model"].to_numpy() + y
    bench = errors["benchmark"].to_numpy() + y
    private = errors[errors["private"] > 0]
    cum = cumulative_difference(errors)
    return {
        "n": len(errors),
        "n_private": len(private),
        "oos_r2": oos_r2(y, model, bench),
        "oos_r2_private": oos_r2(
            private["y"].to_numpy(),
            (private["model"] + private["y"]).to_numpy(),
            (private["benchmark"] + private["y"]).to_numpy(),
        )
        if len(private)
        else float("nan"),
        "mae_model": float(errors["model"].abs().mean()),
        "mae_benchmark": float(errors["benchmark"].abs().mean()),
        "cumulative_difference": {str(k)[:10]: float(v) for k, v in cum.items()},
        "share_of_quarters_won": float((cum.diff().fillna(cum).gt(0)).mean()) if len(cum) else 0.0,
        "truncated_sd_model": truncated_curve(errors["model"].to_numpy()),
        "truncated_sd_benchmark": truncated_curve(errors["benchmark"].to_numpy()),
        "splits": split_errors(errors),
        "rungs": errors["rung"].value_counts().to_dict(),
    }


# ---------------------------------------------------------------- exits as truth


def exit_events(store: PointInTimeStore, until: pd.Timestamp) -> pd.DataFrame:
    """Exits known before `until`: the implied value of the whole position at exit."""
    real = store.as_known(until).latest("realisations")
    real = real[real["proceeds"].notna()].copy()
    share = real["share_sold"].astype(float).where(real["share_sold"] > 0, 1.0).fillna(1.0)
    real["implied_value"] = real["proceeds"].astype(float) / share
    return real[["fund_id", "company_id", "as_of", "known_at", "implied_value", "exit_type"]]


def exit_scores(
    store: PointInTimeStore,
    exits: pd.DataFrame,
    lags: Sequence[int] = (1, 2),
    make: Callable[[], BottomUp] = BottomUp,
) -> pd.DataFrame:
    """For each exit and lag: the model's value of the holding `lag` quarters before the
    exit (bottom-up, fitted a quarter before that, as in the walk-forward) and the manager's
    mark standing then. One row per exit, lag and method."""
    rows = []
    wanted: dict[pd.Timestamp, list[tuple[int, dict[str, Any]]]] = {}
    records: list[dict[str, Any]] = [
        {str(k): v for k, v in r.items()} for r in exits.to_dict("records")
    ]
    for e in records:
        for lag in lags:
            at = pd.Timestamp(e["as_of"]) - lag * QUARTER
            wanted.setdefault(at, []).append((lag, e))
    model: BottomUp | None = None
    fitted_q: pd.Period | None = None
    for at in sorted(wanted):
        q = pd.Period(at.tz_convert(None), freq="Q")
        if fitted_q != q:
            model = make()
            model.fit(store.as_known(at - QUARTER), None)
            fitted_q = q
        assert model is not None
        snap = store.as_known(at)
        marks = snap.latest("holdings")
        by_fund: dict[str, dict[str, float]] = {}
        for lag, e in wanted[at]:
            fid, cid = str(e["fund_id"]), str(e["company_id"])
            if fid not in by_fund:
                hvs, _ = model.holdings(snap, fid)
                by_fund[fid] = {h.company_id: h.value for h in hvs}
            m = marks[(marks["fund_id"] == fid) & (marks["company_id"] == cid)]
            mark = float(m.sort_values("as_of")["mark"].iloc[-1]) if len(m) else np.nan
            truth = float(e["implied_value"])
            for method, value in (("model", by_fund[fid].get(cid, np.nan)), ("mark", mark)):
                rows.append(
                    {
                        "fund_id": fid,
                        "company_id": cid,
                        "exit_at": e["as_of"],
                        "valued_at": at,
                        "lag": lag,
                        "method": method,
                        "value": value,
                        "truth": truth,
                    }
                )
    out = pd.DataFrame(rows)
    ok = (out["value"] > 0) & (out["truth"] > 0) if len(out) else pd.Series(dtype=bool)
    out["log_error"] = np.where(
        ok, np.log(out["value"].where(ok, 1.0) / out["truth"].where(ok, 1.0)), np.nan
    )
    return out


def exit_summary(scores: pd.DataFrame) -> dict[str, dict[str, float]]:
    """MAE and mean of log errors, model against the manager's mark, by lag (exits both
    methods valued)."""
    out: dict[str, dict[str, float]] = {}
    if scores.empty:
        return out
    wide = scores.pivot_table(
        index=["fund_id", "company_id", "exit_at", "lag"], columns="method", values="log_error"
    ).dropna()
    for lag, g in wide.groupby(level="lag"):
        out[f"lag {lag}"] = {
            "n": float(len(g)),
            "mae_model": float(g["model"].abs().mean()),
            "mae_mark": float(g["mark"].abs().mean()),
            "mean_model": float(g["model"].mean()),
            "mean_mark": float(g["mark"].mean()),
        }
    return out
