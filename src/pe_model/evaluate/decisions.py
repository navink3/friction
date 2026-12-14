"""Confusion matrices for the calls the model itself makes.

These need only fund NAVs and public series, so they run on every dataset, even one with
no holdings, exits or trades.

- **Direction.** Since the last report, did the model call the fund's value down, flat or
  up (beyond ±`ml.evaluation.direction_flat` of the mechanical roll-forward B1), and what
  happened? The same for B2. B1 always calls flat, so its row is the share of flat truths.
- **Band.** Did the truth fall below, inside or above the 80% band, against the 10/80/10
  the band promises; Kupiec tests the miss rate and Christoffersen whether a fund's misses
  cluster in time. By strategy, tier and period (calm or the configured stress periods).
- **Flags.** The frozen circuit-breaker rule (`controls.breakers.status`), applied with the
  inputs the engine uses, against whether the truth then fell outside the band: does a
  `wide_band` or `halt` flag pick out the estimates that miss?
- **Regime.** The Markov regime model's stressed probability at each quarter end, against
  the configured stress periods.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from pe_model import config
from pe_model.backtest.baselines import strategy_index_series
from pe_model.backtest.metrics import stress_label
from pe_model.controls.breakers import status
from pe_model.evaluate import stat_tests as T
from pe_model.evaluate.metrics import binary, confusion, multiclass
from pe_model.store import PointInTimeStore

DIRECTIONS = ["down", "flat", "up"]
POSITIONS = ["below", "inside", "above"]
STATUSES = ["tradeable", "wide_band", "halt"]


def _cfg() -> dict[str, Any]:
    cfg: dict[str, Any] = config.load("ml")["evaluation"]
    return cfg


# ------------------------------------------------------------------ direction


def direction_labels(value: pd.Series, reference: pd.Series) -> pd.Series:
    """down, flat or up: the move of `value` from `reference`; missing where undefined."""
    flat = float(_cfg()["direction_flat"]) + 1e-12  # a move of exactly ±flat is flat
    v, r = value.astype(float), reference.astype(float)
    move = v / r - 1.0
    ok = np.isfinite(move) & (r > 0)
    lab = np.select([move < -flat, move > flat], ["down", "up"], "flat")
    return _labels(lab, np.asarray(ok, dtype=bool), value.index)


def direction(frame: pd.DataFrame, models: Mapping[str, str]) -> dict[str, Any]:
    """`frame`: events with `truth` and `B1.point`; `models`: name -> point column."""
    ref = frame["B1.point"]
    actual = direction_labels(frame["truth"], ref)
    out: dict[str, Any] = {}
    for name, column in models.items():
        if column not in frame.columns:
            continue
        called = direction_labels(frame[column], ref)
        ok = actual.notna() & called.notna()
        out[name] = multiclass(actual[ok], called[ok], DIRECTIONS)
    return out


# ----------------------------------------------------------------------- band


def band_position(frame: pd.DataFrame) -> pd.Series:
    t, lo, hi = frame["truth"], frame["p10"], frame["p90"]
    ok = t.notna() & lo.notna() & hi.notna()
    lab = np.select([t < lo, t > hi], ["below", "above"], "inside")
    return _labels(lab, np.asarray(ok, dtype=bool), frame.index)


def _labels(lab: np.ndarray, ok: np.ndarray, index: pd.Index) -> pd.Series:
    """Labels as text, missing (None) where `ok` is false."""
    out = pd.Series(lab, index=index).astype(object)
    out[~ok] = None
    return out


def _band_counts(pos: pd.Series) -> dict[str, Any]:
    counts = pos.value_counts().reindex(POSITIONS, fill_value=0)
    n = int(counts.sum())
    miss = (pos != "inside").astype(float)
    expected = 1.0 - float(_cfg()["band_coverage"])
    return {
        "n": n,
        **{str(k): int(v) for k, v in counts.items()},
        **{f"share_{k}": (float(v) / n if n else float("nan")) for k, v in counts.items()},
        "kupiec": T.kupiec(miss.to_numpy(), expected),
    }


def band(frame: pd.DataFrame, by: Sequence[str] = ("strategy", "tier", "period")) -> dict[str, Any]:
    """Below, inside and above the band, overall and by group, with the expected shares."""
    d = frame.assign(position=band_position(frame), period=stress_label(frame["as_of"]))
    d = d[d["position"].notna()].sort_values(["fund_id", "as_of"])
    cov = float(_cfg()["band_coverage"])
    overall = _band_counts(d["position"])
    miss = (d["position"] != "inside").astype(float).to_numpy()
    overall["christoffersen"] = T.christoffersen(miss, 1 - cov, groups=d["fund_id"].to_numpy())
    out: dict[str, Any] = {
        "expected": {"below": (1 - cov) / 2, "inside": cov, "above": (1 - cov) / 2},
        "overall": overall,
        "groups": {},
    }
    for col in by:
        if col not in d.columns:
            continue
        key = d[col].map(
            lambda v: str(int(v)) if isinstance(v, float) and np.isfinite(v) else str(v)
        )
        out["groups"][col] = {str(k): _band_counts(g["position"]) for k, g in d.groupby(key)}
    return out


# ---------------------------------------------------------------------- flags


def flag_inputs(store: PointInTimeStore, frame: pd.DataFrame, at: pd.Timestamp) -> pd.DataFrame:
    """The breaker's inputs for each event, computed as the engine computes them: days
    since the last NAV known at the event, the strategy index's log move since that NAV
    date and its quarterly volatility, and the band width against the median for the tier
    on that date."""
    snap = store.as_known(at)
    nav = snap.table("fund_nav")[["fund_id", "as_of", "known_at"]].sort_values("known_at")
    nav["nav_at"] = nav.groupby("fund_id")["as_of"].cummax()
    nav["fund_id"] = nav["fund_id"].astype(str)
    ev = frame[["fund_id", "as_of", "strategy", "tier", "point", "p10", "p90"]].copy()
    ev["fund_id"] = ev["fund_id"].astype(str)  # read from parquet, ids may be string-typed
    ev["_t"] = pd.to_datetime(ev["as_of"], utc=True)
    merged = (
        pd.merge_asof(
            ev.reset_index().sort_values("_t"),
            nav[["fund_id", "known_at", "nav_at"]].rename(columns={"known_at": "_t"}),
            on="_t",
            by="fund_id",
            direction="backward",
        )
        .set_index("index")
        .reindex(ev.index)
    )
    ev["nav_at"] = merged["nav_at"]
    ev["staleness_days"] = (ev["_t"] - pd.to_datetime(ev["nav_at"], utc=True)).dt.days
    ev["width"] = (ev["p90"] - ev["p10"]) / ev["point"]
    ev["median_width"] = ev.groupby(["as_of", "tier"])["width"].transform("median")
    ev["proxy_move"], ev["proxy_vol"] = np.nan, np.nan
    for s, g in ev.groupby("strategy"):
        idx = strategy_index_series(snap, str(s))
        if idx.empty:
            continue
        logs = np.log(idx)
        for t, gg in g.groupby("_t"):
            hist = logs[logs.index <= t]
            if len(hist) > 253:
                ev.loc[gg.index, "proxy_vol"] = float(
                    np.std(np.diff(hist.to_numpy()[-253:])) * np.sqrt(63)
                )
            if len(hist):
                then = [hist.asof(n) if pd.notna(n) else np.nan for n in gg["nav_at"]]
                ev.loc[gg.index, "proxy_move"] = float(hist.iloc[-1]) - np.asarray(
                    then, dtype=float
                )
    return ev


def flags(store: PointInTimeStore, frame: pd.DataFrame, at: pd.Timestamp) -> dict[str, Any]:
    """The frozen breaker status of each event against whether its truth fell outside the
    band. Fallback pricing is a Layer 2 matter and is left out: this judges fair value."""
    ev = flag_inputs(store, frame, at)
    inputs = ["staleness_days", "proxy_move", "proxy_vol", "width", "median_width", "tier"]
    ev["status"] = [
        status(a, b, c, d, e, int(t) if np.isfinite(t) else 2, False).status.value
        for a, b, c, d, e, t in zip(*(ev[k].to_numpy(dtype=float) for k in inputs), strict=True)
    ]
    pos = band_position(frame)
    ok = pos.notna()
    miss = (pos[ok] != "inside").map({True: "miss", False: "inside"})
    st = ev.loc[ok, "status"]
    abs_err = ((frame["point"] - frame["truth"]) / frame["truth"]).abs()[ok]
    by_status = {
        s: {
            "n": int((st == s).sum()),
            "mae": float(abs_err[st == s].mean()) if (st == s).any() else float("nan"),
            "miss_rate": float((miss[st == s] == "miss").mean())
            if (st == s).any()
            else float("nan"),
        }
        for s in STATUSES
    }
    flagged = (st != "tradeable").astype(float)
    return {
        "matrix": confusion(st, miss, None)
        .reindex(index=STATUSES, columns=["inside", "miss"], fill_value=0)
        .to_dict(orient="index"),
        "by_status": by_status,
        "flag_as_miss_detector": binary((miss == "miss").astype(float), flagged),
    }


# --------------------------------------------------------------------- regime


def regime(store: PointInTimeStore, dates: Sequence[pd.Timestamp]) -> dict[str, Any]:
    """The regime model's stressed probability at each date against the configured stress
    periods (a probability of at least one half calls the date stressed)."""
    from pe_model.layer2.regime import stress_probability

    ts = pd.Series(sorted(pd.to_datetime(list(dates), utc=True).unique()))
    if ts.empty:
        return {"n": 0}
    prob = np.array([stress_probability(store.as_known(t)) for t in ts], dtype=float)
    actual = (stress_label(ts) != "calm").astype(float).to_numpy()
    ok = np.isfinite(prob)
    called = np.where(prob >= 0.5, "stressed", "calm")
    truth = np.where(actual == 1, "stressed", "calm")
    out = binary(actual[ok], prob[ok], threshold=0.5)
    out["matrix"] = multiclass(truth[ok], called[ok], ["calm", "stressed"])
    out["dates_without_a_fit"] = int((~ok).sum())
    return out
