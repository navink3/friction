"""Listed private-equity vehicles: a basket of synthetic funds, traded daily at a discount.

The vehicle's true value per share follows the basket's true total return. Its published
NAV follows the basket's *reported* NAVs and is released late, so the listed discount
mixes a planted liquidity discount with NAV staleness, as a real listed discount does.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from friction.synth.funds import FundSim
from friction.synth.markets import Markets
from friction.synth.params import Planted

VEHICLES = [
    ("listed_pe_trust", "buyout", ("buyout", "growth")),
    ("listed_pe_trust", "venture", ("venture", "growth")),
    ("bdc", "private_credit", ("private_credit",)),
    ("listed_pe_company", "buyout", ("buyout", "growth", "infrastructure", "real_estate")),
]


def _chain_true(funds: list[FundSim], n: int) -> np.ndarray:
    """Daily total-return index of the basket's true LP net NAV."""
    nav = np.sum([f.lp_net for f in funds], axis=0)
    calls = np.sum([np.diff(f.cum_calls, prepend=0.0) for f in funds], axis=0)
    dists = np.sum([np.diff(f.cum_lp_dist, prepend=0.0) for f in funds], axis=0)
    idx = np.ones(n)
    for t in range(1, n):
        if nav[t - 1] > 0:
            growth = (nav[t] + dists[t] - calls[t]) / nav[t - 1]
            idx[t] = idx[t - 1] * (growth if np.isfinite(growth) and growth > 0 else 1.0)
        else:
            idx[t] = idx[t - 1]
    return idx


def _chain_reported(funds: list[FundSim], m: Markets) -> pd.Series:
    """Quarterly total-return index built from the basket's reported NAVs."""
    qe = m.quarter_ends
    nav = np.zeros(len(qe))
    for f in funds:
        by_day = {r["_day"]: r["nav"] for r in f.reports}
        nav += np.array([by_day.get(int(q), 0.0) for q in qe])
    calls = np.sum([f.cum_calls[qe] for f in funds], axis=0)
    dists = np.sum([f.cum_lp_dist[qe] for f in funds], axis=0)
    idx = np.ones(len(qe))
    for i in range(1, len(qe)):
        if nav[i - 1] > 0 and nav[i] > 0:
            growth = (nav[i] + (dists[i] - dists[i - 1]) - (calls[i] - calls[i - 1])) / nav[i - 1]
            idx[i] = idx[i - 1] * (growth if growth > 0 else 1.0)
        else:
            idx[i] = idx[i - 1]
    return pd.Series(idx, index=qe)


def simulate_listed(
    funds: list[FundSim],
    n_vehicles: int,
    m: Markets,
    planted: Planted,
    rng: np.random.Generator,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    lp = planted.listed
    instruments, vehicles, prices, navs = [], [], [], []
    for i in range(n_vehicles):
        vtype, primary, pool = VEHICLES[i % len(VEHICLES)]
        candidates = [f for f in funds if f.strategy in pool]
        if not candidates:
            continue
        size = min(lp.basket_size, len(candidates))
        basket = [candidates[j] for j in rng.choice(len(candidates), size=size, replace=False)]
        iid = f"LPV-{i + 1:02d}"
        gearing = float(rng.uniform(0.0, 0.2))
        true_idx = 10.0 * _chain_true(basket, m.n)
        rep_idx = 10.0 * _chain_reported(basket, m)

        disc = np.empty(m.n)
        noise = 0.0
        for t in range(m.n):
            noise = (
                lp.discount_persistence * noise
                + lp.discount_noise_sd
                * np.sqrt(1 - lp.discount_persistence**2)
                * rng.standard_normal()
            )
            disc[t] = lp.calm_discount + lp.hy_loading * max(m.hy[t] - 0.035, 0.0) + noise
        disc = np.clip(disc, -0.2, 0.8)
        price = true_idx * (1.0 - disc)

        instruments.append(
            {
                "instrument_id": iid,
                "kind": "bdc" if vtype == "bdc" else "listed_pe_vehicle",
                "name": f"Synthetic vehicle {i + 1}",
                "currency": "USD",
                "as_of": m.close(0),
                "known_at": m.close(0),
                "source": "synth",
            }
        )
        vehicles.append(
            {
                "instrument_id": iid,
                "vehicle_type": vtype,
                "primary_strategy": primary,
                "buyout_share": float(np.mean([f.strategy == "buyout" for f in basket])),
                "venture_growth_share": float(
                    np.mean([f.strategy in ("venture", "growth") for f in basket])
                ),
                "credit_share": float(np.mean([f.strategy == "private_credit" for f in basket])),
                "direct_share": 0.0,
                "gearing": gearing,
                "commitment_overhang": 0.0,
                "as_of": m.close(0),
                "known_at": m.close(0),
                "source": "synth",
                "_funds": [f.fund_id for f in basket],
            }
        )
        prices.append(
            {"instrument_id": iid, "price": price, "true_nav": true_idx, "discount": disc}
        )
        lag = planted.reporting.listed_nav_lag_days
        for q, value in zip(rep_idx.index.to_numpy(), rep_idx.to_numpy(), strict=True):
            as_of = m.close(int(q))
            navs.append(
                {
                    "instrument_id": iid,
                    "nav_per_share": float(value),
                    "currency": "USD",
                    "as_of": as_of,
                    "known_at": as_of.normalize()
                    + pd.Timedelta(days=int(rng.integers(lag[0], lag[1] + 1)), hours=7),
                    "source": "synth",
                }
            )
    return instruments, vehicles, prices, navs
