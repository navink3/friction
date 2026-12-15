"""Layer 2 price: project the stake's cash flows, take the required return,
solve for the price, and report quantiles as bid, mid and ask.

Fair value (Layer 1's band) and the required return (the chosen model's mean and spread)
are both uncertain; Monte Carlo draws of each are pushed through the price equation, so the
spread widens with either (D-04). Projected flows are linear in value and
unfunded, so PV(V, U, r) = V·a(r) + b(U, r) and thousands of draws cost two projections.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from friction import config
from friction.layer2.pacing import Pacing
from friction.layer2.solver import present_value

Z10 = 1.2815515655446004


def price_draws(
    pace: Pacing,
    fv_p10: float,
    fv_p50: float,
    fv_p90: float,
    unfunded: float,
    age: float,
    r_mean: float,
    r_sd: float,
    n: int,
    seed: int,
    market_1y: float = 0.0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if fv_p50 > 0 and fv_p10 > 0 and fv_p90 > 0:
        sd = max(np.log(fv_p90 / fv_p10) / (2 * Z10), 0.0)
        fv = fv_p50 * np.exp(sd * rng.standard_normal(n))
    else:
        fv = np.full(n, max(fv_p50, 0.0))
    r = r_mean + r_sd * rng.standard_normal(n)
    unit = pace.project(1.0, 0.0, age, market_1y)
    unf = (
        pace.project(0.0, unfunded, age, market_1y) if unfunded > 0 else (np.zeros(1), np.zeros(1))
    )
    grid = np.linspace(r.min() - 1e-6, r.max() + 1e-6, 201)
    a = np.interp(r, grid, present_value(unit[0], unit[1], grid))
    b = np.interp(r, grid, present_value(unf[0], unf[1], grid))
    return np.asarray(fv * a + b)


def quote(
    pace: Pacing,
    fv: dict[str, float],
    unfunded: float,
    age: float,
    r_mean: float,
    r_sd: float,
    market_1y: float = 0.0,
) -> dict[str, Any]:
    """Bid, mid, ask (25th/50th/75th) and the 80% band of price for one stake."""
    cfg = config.load("layer2")["pricer"]
    draws = price_draws(
        pace,
        fv["p10"],
        fv["point"],
        fv["p90"],
        unfunded,
        age,
        r_mean,
        r_sd,
        cfg["draws"],
        cfg["seed"],
        market_1y,
    )
    q = np.quantile(draws, [0.10, 0.25, 0.50, 0.75, 0.90])
    return {
        "price_p10": q[0],
        "price_bid": q[1],
        "price_mid": q[2],
        "price_ask": q[3],
        "price_p90": q[4],
        "required_return": r_mean,
        "required_return_sd": r_sd,
    }


def quotes(pacings: dict[str, Pacing], stakes: pd.DataFrame, r: pd.DataFrame) -> pd.DataFrame:
    """Quote every stake. `stakes`: strategy, point, p10, p90, unfunded, age;
    `r`: r_mean, r_sd, source (same index)."""
    rows: dict[Any, dict[str, Any]] = {}
    rr: dict[Any, dict[Any, Any]] = r.to_dict("index")
    for sid, s in stakes.to_dict("index").items():
        pace = pacings.get(str(s["strategy"]))
        rm = rr[sid]
        if pace is None or not np.isfinite(s["point"]) or not np.isfinite(rm["r_mean"]):
            rows[sid] = {"price_mid": np.nan}
            continue
        unf = float(s["unfunded"]) if np.isfinite(s["unfunded"]) else 0.0
        age = float(s["age"]) if np.isfinite(s["age"]) else 0.0
        q = quote(
            pace,
            {"point": s["point"], "p10": s["p10"], "p90": s["p90"]},
            unf,
            age,
            float(rm["r_mean"]),
            float(rm["r_sd"]),
        )
        q["required_return_source"] = rm["source"]
        rows[sid] = q
    return pd.DataFrame.from_dict(rows, orient="index")
