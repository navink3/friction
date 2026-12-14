"""Frozen selection rules: choices that depend on the data are rules with stated cut-offs.
Each component is kept, per strategy, only if it beats the simpler
alternative on validation data by the `beaten` rule (config/cutoffs.yaml)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from pe_model.ml.ladder import beats

PAIRS = [("layer1", "B2"), ("layer1-particle", "layer1"), ("B2", "B1")]


def _matched(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    keys = ["fund_id", "as_of"]
    return a[[*keys, "rel_err", "strategy", "segment"]].merge(
        b[[*keys, "rel_err"]], on=keys, suffixes=("_challenger", "_incumbent")
    )


def network_kept(
    scores: dict[str, dict[str, Any]], challenger: str, incumbent: str, segment: str
) -> dict[str, Any]:
    """A fund-level network stays only if it beats the model without it on `segment` events
    by the `beaten` rule **and** the leakage test on its out-of-sample errors before the
    test window still passes (D-07). Pooled across strategies: the network is
    one model, not one per strategy."""
    from pe_model.backtest.metrics import leakage_test
    from pe_model.config import load

    m = _matched(scores[challenger]["scored"], scores[incumbent]["scored"])
    m = m[m["segment"] == segment]
    if m.empty:
        return {"n": 0, "beats": False, "leakage_p": float("nan"), "kept": False}
    better = beats(
        np.abs(m["rel_err_challenger"].to_numpy()), np.abs(m["rel_err_incumbent"].to_numpy())
    )
    # The leakage test needs many dates (metrics._cluster_p); every walk-forward estimate
    # before the test window is out of sample, so it runs on all of them.
    s = scores[challenger]["scored"]
    p = float(leakage_test(s[s["segment"] != "test"])["joint_p"])
    quiet = bool(np.isfinite(p) and p >= load("cutoffs")["reporting"]["leakage_test_p_below"])
    return {"n": len(m), "beats": bool(better), "leakage_p": p, "kept": bool(better and quiet)}


def layer1_kept(
    layer1: pd.DataFrame, b2: pd.DataFrame, segment: str, strategy: str
) -> dict[str, Any]:
    """Layer 1 against B2 for one strategy (D-26).

    Kept if it beats B2 by the `beaten` rule, **or** if B2 does not beat it by the same rule
    and its realised leakage on the same validation events is lower: a tie in accuracy is
    settled by which model holders lose less to (realised leakage matters more than
    accuracy alone). `layer1` and `b2` are scored predictions with
    rel_err, point, truth and market_1q."""
    from pe_model.backtest.metrics import realised_leakage

    keys = ["fund_id", "as_of"]
    cols = [*keys, "rel_err", "strategy", "segment", "point", "truth", "market_1q"]
    m = layer1[cols].merge(b2[[*keys, "rel_err", "point"]], on=keys, suffixes=("", "_b2"))
    m = m[(m["segment"] == segment) & (m["strategy"] == strategy)].dropna(
        subset=["rel_err", "rel_err_b2"]
    )
    out: dict[str, Any] = {"n": len(m)}
    if m.empty:
        return {**out, "kept": False, "why": "no validation events"}
    a, b = np.abs(m["rel_err"].to_numpy()), np.abs(m["rel_err_b2"].to_numpy())
    out["beats_b2"] = bool(beats(a, b))
    out["b2_beats"] = bool(beats(b, a))
    out["mae"], out["mae_b2"] = float(a.mean()), float(b.mean())
    out["leakage"] = float(realised_leakage(m)["L"])
    out["leakage_b2"] = float(realised_leakage(m.assign(point=m["point_b2"]))["L"])
    lower = out["leakage"] < out["leakage_b2"]
    if out["beats_b2"]:
        out["kept"], out["why"] = True, "beats B2"
    elif not out["b2_beats"] and lower:
        out["kept"], out["why"] = True, "ties B2 on error, lower realised leakage"
    else:
        out["kept"] = False
        out["why"] = "B2 beats it" if out["b2_beats"] else "ties B2, leakage not lower"
    return out


def beats_on(scores: dict[str, dict[str, Any]], segment: str) -> dict[str, str]:
    """For each pair and strategy, which model the rule keeps on `segment` events (the pairs
    the synthetic proof reports, `pe-model prove`; the emitted model uses `run.selection`)."""
    out: dict[str, str] = {}
    for challenger, incumbent in PAIRS:
        if challenger not in scores or incumbent not in scores:
            continue
        m = _matched(scores[challenger]["scored"], scores[incumbent]["scored"])
        m = m[m["segment"] == segment]
        for strategy, g in m.groupby("strategy"):
            keep = beats(
                np.abs(g["rel_err_challenger"].to_numpy()),
                np.abs(g["rel_err_incumbent"].to_numpy()),
            )
            out[f"{challenger} vs {incumbent} / {strategy} (n={len(g)})"] = (
                challenger if keep else incumbent
            )
    return out
