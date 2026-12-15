"""Accuracy and coverage metrics, the leakage test and realised leakage in a simulated venue."""

from __future__ import annotations

import zlib
from typing import Any, cast

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import ndtri

from friction import config
from friction.backtest.baselines import strategy_index_series
from friction.backtest.interface import POINT, QUANTILES
from friction.store import PointInTimeStore

END_OF_TIME = pd.Timestamp("2200-01-01", tz="UTC")


def with_errors(pred: pd.DataFrame) -> pd.DataFrame:
    """Add relative errors; drop events whose truth is too small for a percentage error."""
    floor = config.load("thresholds")["scoring"]["min_truth_share_of_commitments"]
    df = pred.dropna(subset=[POINT, "truth"]).copy()
    ok = df["truth"] > 0
    if "commitments" in df.columns:
        ok &= df["truth"] >= floor * df["commitments"].fillna(0.0)
    df = df[ok]
    df["rel_err"] = (df[POINT] - df["truth"]) / df["truth"]
    df["abs_err"] = df["rel_err"].abs()
    return df


def _cluster_p(y: pd.Series, x: pd.DataFrame | None, clusters: pd.Series) -> tuple[Any, Any, float]:
    """OLS of y on x (with constant), errors clustered by `clusters`. Returns params, p, joint p."""
    X = sm.add_constant(x, has_constant="add") if x is not None else np.ones((len(y), 1))
    codes = pd.factorize(clusters)[0]
    # Public features vary by date only, so dates, not rows, carry the information: the
    # cluster-robust covariance has rank at most (dates - 1), and with few dates the Wald
    # test is singular. Too few dates means the test is not informative (NaN), and the
    # small-sample t / F reference distributions with (dates - 1) degrees of freedom apply.
    n_dates = len(np.unique(codes))
    min_dates = int(config.load("cutoffs")["reporting"]["leakage_min_dates"])
    if n_dates < max(3, min_dates, X.shape[1] + 1):
        return None, None, float("nan")
    res = sm.OLS(y.to_numpy(), X).fit(cov_type="cluster", cov_kwds={"groups": codes}, use_t=True)
    if x is None:
        return res.params, res.pvalues, float(res.pvalues[0])
    names = list(x.columns)
    r = np.zeros((len(names), len(names) + 1))
    r[:, 1:] = np.eye(len(names))
    joint = float(np.asarray(res.wald_test(r, scalar=True, use_f=True).pvalue))
    params = pd.Series(np.asarray(res.params), index=["const", *names])
    pvals = pd.Series(np.asarray(res.pvalues), index=["const", *names])
    return params, pvals, joint


def pinball(df: pd.DataFrame) -> float:
    cols = [(q, c) for q, c in QUANTILES.items() if c in df.columns]
    if not cols:
        return float("nan")
    losses = []
    for q, c in cols:
        diff = (df["truth"] - df[c]) / df["truth"]
        losses.append(np.maximum(q * diff, (q - 1) * diff).mean())
    return float(np.mean(losses))


def summary(df: pd.DataFrame) -> dict[str, float]:
    """Point accuracy, bias, coverage and quantile loss for scored events."""
    out: dict[str, float] = {"n": float(len(df))}
    if not len(df):
        return out
    out["mae"] = float(df["abs_err"].mean())
    out["mean_signed"] = float(df["rel_err"].mean())
    _, _, out["signed_p"] = _cluster_p(df["rel_err"], None, df["as_of"])
    if {"p10", "p90"} <= set(df.columns):
        inside = (df["truth"] >= df["p10"]) & (df["truth"] <= df["p90"])
        out["coverage80"] = float(inside.mean())
    out["pinball"] = pinball(df)
    return out


def stress_label(as_of: pd.Series) -> pd.Series:
    periods = config.load("cutoffs")["reporting"]["stress_periods"]
    label = pd.Series("calm", index=as_of.index)
    for start, end in periods:
        lo = pd.Timestamp(str(start), tz="UTC")
        hi = pd.Timestamp(str(end), tz="UTC") + pd.Timedelta(days=1)
        label[(as_of >= lo) & (as_of < hi)] = f"stress {str(start)[:4]}"
    return label


def breakdown(df: pd.DataFrame, by: str) -> pd.DataFrame:
    rows = {key: summary(g) for key, g in df.groupby(by)}
    return pd.DataFrame(rows).T


# ----------------------------------------------------------------- leakage test


def leakage_features(store: PointInTimeStore, df: pd.DataFrame) -> pd.DataFrame:
    """Public information known at each event time (config/backtest.yaml)."""
    specs = config.load("backtest")["leakage_features"]
    funds = store.as_known(END_OF_TIME).latest("funds").set_index("fund_id")["strategy"]
    df = df.copy()
    df["strategy"] = df["fund_id"].map(funds)
    rows = []
    for at, group in df.groupby("as_of"):
        snap = store.as_known(pd.Timestamp(cast(Any, at)))
        feats: dict[str, Any] = {}
        for name, spec in specs.items():
            if spec.get("strategy_index"):
                vals = {}
                for s in group["strategy"].dropna().unique():
                    vals[s] = _window(strategy_index_series(snap, str(s)), spec)
                feats[name] = group["strategy"].map(vals)
            else:
                feats[name] = _window(snap.series(spec["instrument_id"], spec["field"]), spec)
        rows.append(group.assign(**feats))
    return pd.concat(rows) if rows else df


def _window(s: pd.Series, spec: dict[str, Any]) -> float:
    days = int(spec["days"])
    if len(s) <= days:
        return float("nan")
    now, then = float(s.iloc[-1]), float(s.iloc[-1 - days])
    return now / then - 1.0 if spec["kind"] == "return" else now - then


def leakage_test(df: pd.DataFrame) -> dict[str, Any]:
    """Regress errors on public information; any significant coefficient means the error
    is predictable, so someone can trade against it."""
    names = list(config.load("backtest")["leakage_features"])
    d = df.dropna(subset=["rel_err", *names])
    if len(d) < 30:
        return {"n": len(d), "joint_p": float("nan")}
    params, pvals, joint = _cluster_p(d["rel_err"], d[names], d["as_of"])
    if params is None:  # too few dates to say anything
        return {"n": len(d), "joint_p": float("nan")}
    return {"n": len(d), "coef": params.to_dict(), "p": pvals.to_dict(), "joint_p": joint}


def leakage_by_horizon(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """The leakage test run separately on each horizon's public information."""
    out = {}
    for horizon, names in config.load("backtest")["leakage_horizons"].items():
        d = df.dropna(subset=["rel_err", *names])
        if len(d) < 30:
            out[horizon] = {"n": len(d), "joint_p": float("nan")}
            continue
        params, _, joint = _cluster_p(d["rel_err"], d[names], d["as_of"])
        out[horizon] = (
            {"n": len(d), "joint_p": float("nan")}
            if params is None
            else {"n": len(d), "coef": params.to_dict(), "joint_p": joint}
        )
    return out


# ------------------------------------------------------------ realised leakage


def venue_flows(df: pd.DataFrame) -> pd.Series:
    """Signed share of each fund traded with the pool (positive = the pool buys).

    Depends only on public information and a fixed seed, so it is the same for every model.
    """
    cfg = config.load("backtest")["venue"]
    keys = df["fund_id"].astype(str) + "|" + df["as_of"].astype(str)
    u = keys.map(lambda k: (zlib.crc32(f"{cfg['seed']}|{k}".encode()) + 0.5) / 2**32)
    noise = ndtri(u.to_numpy(dtype=float)) * cfg["noise_sd"]
    informed = -cfg["informed_loading"] * df["market_1q"].fillna(0.0).to_numpy()
    return pd.Series(informed + noise, index=df.index)


def realised_leakage(df: pd.DataFrame) -> dict[str, float]:
    """L = sum q (P - V): what holders who stay lose when the pool deals at the model's
    value P while V turns out true. Also given in basis points of value
    traded."""
    d = df.dropna(subset=["market_1q", POINT, "truth"])
    q = venue_flows(d)
    cost = q * (d[POINT] - d["truth"])
    traded = (q.abs() * d["truth"]).sum()
    total = float(cost.sum())
    return {"L": total, "L_bps": float(1e4 * total / traded) if traded > 0 else float("nan")}
