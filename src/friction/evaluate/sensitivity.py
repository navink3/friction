"""Sensitivity surfaces of price against required return and exit timing (D-43).

A reader of a price should be able to see how far it moves if the buyer's required return
or the timing of exits is different from what the model assumed. For each strategy a
representative stake is priced over a grid through the same pacing model and price
equation the pricer uses (`layer2.pacing`, `layer2.solver`):

- the stake: 100 of fair value, with the median age and the median unfunded commitment
  (as a share of NAV) of the strategy's funds at the valuation time;
- down the rows, the buyer's required return (`required_returns`);
- across the columns, every exit brought forward or pushed back by whole years
  (`life_shifts_years`; the pacing model's fund life is shifted, as its scenarios do).

Each cell is the price as a percentage of fair value. Two summaries are read off the grid:
the average change in price per point of required return with exits as projected, and per
year of delay at the middle required return. This describes the price equation; it is not
a forecast and feeds no valuation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from friction import config
from friction.layer2.pacing import Pacing, fit_pacing
from friction.layer2.solver import present_value
from friction.store import Snapshot

VALUE = 100.0


def _cfg() -> dict[str, Any]:
    cfg: dict[str, Any] = config.load("ml")["sensitivity"]
    return cfg


def surface(
    pace: Pacing,
    age: float,
    unfunded_share: float,
    returns: list[float],
    shifts: list[float],
) -> pd.DataFrame:
    """Price as a percentage of fair value: one row per required return, one column per
    shift of exit timing in years."""
    out = {}
    for shift in shifts:
        dist, calls = pace.project(VALUE, unfunded_share * VALUE, age, life_shift=float(shift))
        out[float(shift)] = present_value(dist, calls, np.asarray(returns, dtype=float))
    return pd.DataFrame(out, index=pd.Index([float(r) for r in returns], name="required_return"))


def representative(snap: Snapshot, strategy: str) -> dict[str, float] | None:
    """The median age and unfunded share of the strategy's funds that have reported."""
    funds = snap.latest("funds")
    funds = funds[funds["strategy"] == strategy].set_index("fund_id")
    nav = snap.latest("fund_nav").sort_values(["fund_id", "as_of"])
    last = nav[nav["fund_id"].isin(funds.index)].groupby("fund_id").tail(1).set_index("fund_id")
    last = last[last["nav"].astype(float) > 0]
    if last.empty:
        return None
    first = pd.to_datetime(funds["first_close"].reindex(last.index), utc=True, errors="coerce")
    age = ((snap.at - first).dt.days / 365.25).dropna()
    share = (last["unfunded_total"].astype(float) / last["nav"].astype(float)).dropna()
    return {
        "funds": float(len(last)),
        "age": float(age.median()) if len(age) else 0.0,
        "unfunded_share": float(min(share.median(), 5.0)) if len(share) else 0.0,
    }


def surfaces(snap: Snapshot) -> dict[str, Any]:
    """One surface per strategy that has a fund with a reported NAV at `snap`."""
    cfg = _cfg()
    returns = [float(r) for r in cfg["required_returns"]]
    shifts = [float(s) for s in cfg["life_shifts_years"]]
    if 0.0 not in shifts:
        raise ValueError("life_shifts_years must include 0, the projection as it stands")
    defaults = config.load("layer2")["pacing"]["defaults"]
    out: dict[str, Any] = {}
    for strategy in sorted(snap.latest("funds")["strategy"].dropna().astype(str).unique()):
        stake = representative(snap, strategy)
        if stake is None:
            continue
        pace = fit_pacing(snap, strategy, defaults)
        grid = surface(pace, stake["age"], stake["unfunded_share"], returns, shifts)
        base = grid[0.0].to_numpy()
        middle = grid.iloc[len(returns) // 2].to_numpy()
        out[strategy] = {
            **stake,
            "fund_life": float(pace.life),
            "growth": float(pace.growth),
            "required_returns": returns,
            "life_shifts_years": shifts,
            "price_pct_fv": grid.to_numpy().tolist(),
            "per_point_of_return": float(
                (base[-1] - base[0]) / ((returns[-1] - returns[0]) * 100.0)
            ),
            "per_year_of_delay": float((middle[-1] - middle[0]) / (shifts[-1] - shifts[0])),
            "middle_return": returns[len(returns) // 2],
        }
    if not out:
        return {"not_testable": "no fund with a reported NAV"}
    return out
