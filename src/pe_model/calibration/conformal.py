"""Conformal calibration of bands, adaptive for time series.

Conformalised quantile regression in log space: each scored event's nonconformity is how
far the truth fell outside its band, s = max(log(lo / y), log(y / hi)). At each valuation
time the band is widened (or narrowed) by the (1 - α_t) quantile of the scores of events
whose truth was already known. α_t adapts as misses come in (adaptive conformal inference:
α ← α + γ(α* − miss)), so coverage holds when markets shift. Implemented directly rather
than with MAPIE because the models are not scikit-learn regressors (D-18).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pe_model import config


def scores(lo: np.ndarray, hi: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.maximum(np.log(lo / y), np.log(y / hi))


def conformalize(
    pred: pd.DataFrame,
    lo: str = "p10",
    hi: str = "p90",
    target: float = 0.8,
    min_calibration: int = 30,
    group: str | None = None,
    scale: str | None = None,
) -> pd.DataFrame:
    """Add `<lo>_c`, `<hi>_c` (calibrated band) and `alpha_t` to `pred`.

    `pred` needs as_of, truth, truth_known_at and the two band columns. At each time only
    events whose truth was already known are used. With `group`, each group (e.g. strategy
    and tier) is calibrated on its own scores once it has `min_group` of them, and on all
    scores until then. With `scale` (e.g. recent market volatility, known at each time),
    scores are measured in units of it, so bands widen when markets do.
    """
    gamma = float(config.load("cutoffs")["reporting"]["adaptive_conformal_step"])
    min_group = int(config.load("cutoffs")["reporting"].get("conformal_min_group", 50))
    alpha_star = 1.0 - target
    df = pred.copy()
    unit = df[scale].astype(float) if scale else pd.Series(1.0, index=df.index)
    unit = unit.where(unit > 0, unit[unit > 0].median() if (unit > 0).any() else 1.0)
    ok = (df[lo] > 0) & (df[hi] > 0) & (df["truth"] > 0) & np.isfinite(unit)
    df[f"{lo}_c"], df[f"{hi}_c"], df["alpha_t"] = np.nan, np.nan, np.nan
    known = df[ok].sort_values("truth_known_at")
    s_known = scores(known[lo].to_numpy(), known[hi].to_numpy(), known["truth"].to_numpy())
    s_known = s_known / unit.loc[known.index].to_numpy()
    g_known = known[group].astype(str).to_numpy() if group else np.full(len(known), "")
    t_known = pd.DatetimeIndex(known["truth_known_at"])
    alpha = alpha_star
    counted = 0
    q_used: dict[int, float] = {}  # row position in `known` -> score threshold it was given
    pos_of = {idx: i for i, idx in enumerate(known.index)}
    for at in sorted(df.loc[ok, "as_of"].unique()):
        at = pd.Timestamp(at)
        n = int(t_known.searchsorted(at, side="right"))
        while counted < n:
            q_then = q_used.get(counted)
            if q_then is not None and np.isfinite(q_then):
                miss = float(s_known[counted] > q_then)
                alpha = float(np.clip(alpha + gamma * (alpha_star - miss), 0.005, 0.5))
            counted += 1
        if n < min_calibration:
            continue
        rows = df.index[ok & (df["as_of"] == at)]
        level_all = min(1.0, (1.0 - alpha) * (1.0 + 1.0 / n))
        q_all = float(np.quantile(s_known[:n], level_all, method="higher"))
        for g in df.loc[rows, group].astype(str).unique() if group else [""]:
            mask = g_known[:n] == g
            m = int(mask.sum())
            if group and m >= min_group:
                level = min(1.0, (1.0 - alpha) * (1.0 + 1.0 / m))
                q = float(np.quantile(s_known[:n][mask], level, method="higher"))
            else:
                q = q_all
            sel = rows if not group else rows[(df.loc[rows, group].astype(str) == g).to_numpy()]
            u = unit.loc[sel].to_numpy()
            df.loc[sel, f"{lo}_c"] = df.loc[sel, lo] * np.exp(-q * u)
            df.loc[sel, f"{hi}_c"] = df.loc[sel, hi] * np.exp(q * u)
            df.loc[sel, "alpha_t"] = alpha
            for idx in sel:
                if idx in pos_of:
                    q_used[pos_of[idx]] = q
    return df


def coverage(df: pd.DataFrame, lo: str, hi: str) -> float:
    d = df.dropna(subset=[lo, hi, "truth"])
    return float(((d["truth"] >= d[lo]) & (d["truth"] <= d[hi])).mean()) if len(d) else float("nan")
