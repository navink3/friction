"""Secondary trades in LP stakes, priced at a planted required return.

Only some fund-quarters trade. Whether a fund trades depends on a latent index whose error
is correlated with the required-return error (rho), so funds that trade are not a random
sample: the Heckman selection step has something to correct.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from pe_model.synth.funds import FundSim
from pe_model.synth.markets import DT, Markets
from pe_model.synth.params import STRATEGIES, Planted
from pe_model.synth.valuation import project_and_price

COUNTERPARTIES = [
    "secondary_fund",
    "pension",
    "endowment_foundation",
    "insurer",
    "sovereign",
    "family_office",
    "fund_of_funds",
    "asset_manager",
    "bank",
]
BUYERS = [
    "secondary_fund",
    "secondary_fund",
    "secondary_fund",
    "fund_of_funds",
    "insurer",
    "asset_manager",
    "family_office",
]


@dataclass
class Stake:
    stake_id: str
    fund_id: str
    share: float  # share of fund commitments
    reporting_currency: str


def planted_required_return(
    planted: Planted,
    strategy: str,
    years_left: float,
    unfunded_share: float,
    staleness_days: float,
    hy: float,
) -> float:
    f = planted.required_return
    return (
        f.growth[strategy]
        + f.gap[strategy]
        + f.remaining_life * (years_left - 4.0)
        + f.unfunded_share * min(unfunded_share, 1.0)
        + f.staleness_days * staleness_days
        + f.hy_excess * max(hy - f.hy_calm, 0.0)
    )


def simulate_trades(
    funds: list[FundSim],
    stakes: dict[str, list[Stake]],
    m: Markets,
    planted: Planted,
    rng: np.random.Generator,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sel = planted.selection
    rr = planted.required_return
    rows: list[dict[str, Any]] = []
    truth: list[dict[str, Any]] = []
    k = 0
    for f in funds:
        fund_stakes = stakes.get(f.fund_id, [])
        if not fund_stakes or not f.reports:
            continue
        sp = STRATEGIES[f.strategy]
        report_days = np.array([r["_day"] for r in f.reports])
        report_known = pd.DatetimeIndex([r["known_at"] for r in f.reports])
        start = f.first_close + 2 * 252
        for q_start, q_end in zip(m.quarter_ends[:-1], m.quarter_ends[1:], strict=True):
            if q_start < start:
                continue
            day = int(rng.integers(q_start + 1, q_end + 1))
            if day >= m.n or f.lp_net[day] <= 0:
                continue
            ts = m.close(day)
            known_mask = report_known <= ts
            if not known_mask.any():
                continue
            ref = int(np.nonzero(known_mask)[0][-1])
            age = float(m.years[day] - m.years[f.first_close])
            u = rng.standard_normal()
            latent = (
                sel.intercept
                + sel.age_years * age
                + sel.stress * float(m.stress[day])
                + sel.log_size * np.log(f.spec.commitments / 1e8)
                + u
            )
            eps = rr.noise_sd * (sel.rho * u + np.sqrt(1 - sel.rho**2) * rng.standard_normal())
            stake = fund_stakes[int(rng.integers(len(fund_stakes)))]
            nav0 = stake.share * f.lp_net[day]
            unfunded = stake.share * f.unfunded[day]
            years_left = max(1.0, (f.horizon_true - day) * DT)
            years_to_ip = max(0.0, (f.ip_end - day) * DT)
            ref_day = int(report_days[ref])
            staleness = float((ts - f.reports[ref]["as_of"]).total_seconds() / 86400.0)
            r_star = (
                planted_required_return(
                    planted,
                    f.strategy,
                    years_left,
                    unfunded / nav0 if nav0 > 0 else 1.0,
                    staleness,
                    float(m.hy[day]),
                )
                + eps
            )
            truth_row = {
                "fund_id": f.fund_id,
                "day": day,
                "as_of": ts,
                "selection_index": latent,
                "traded": bool(latent > 0),
                "r_star": r_star,
                "r_noise": eps,
            }
            if latent <= 0:
                truth.append(truth_row)
                continue
            growth = rr.growth[f.strategy]
            price = project_and_price(nav0, unfunded, years_left, years_to_ip, growth, r_star)
            ref_nav = stake.share * f.reports[ref]["nav"]
            calls_since = stake.share * (f.cum_calls[day] - f.cum_calls[ref_day])
            dists_since = stake.share * (f.cum_lp_dist[day] - f.cum_lp_dist[ref_day])
            pct = (price - calls_since + dists_since) / ref_nav if ref_nav > 0 else np.nan
            portfolio = bool(rng.random() < 0.2)
            if portfolio and np.isfinite(pct):
                pct *= float(np.exp(rr.portfolio_deal_noise_sd * rng.standard_normal()))
            if not np.isfinite(pct) or pct <= 0:
                truth.append(truth_row)
                continue
            k += 1
            trade_id = f"T{k:06d}"
            lag = planted.reporting.trade_report_lag_days
            rows.append(
                {
                    "trade_id": trade_id,
                    "fund_id": f.fund_id,
                    "stake_id": stake.stake_id,
                    "price_pct_nav": pct,
                    "reference_nav_date": f.reports[ref]["as_of"],
                    "reference_nav": ref_nav,
                    "unfunded": unfunded,
                    "deferred_share": 0.0,
                    "buyer_type": str(rng.choice(BUYERS)),
                    "seller_type": str(rng.choice(COUNTERPARTIES)),
                    "deal_type": "portfolio" if portfolio else "single_interest",
                    "currency": f.spec.currency,
                    "as_of": ts,
                    "known_at": ts.normalize()
                    + pd.Timedelta(days=int(rng.integers(lag[0], lag[1] + 1)), hours=16),
                    "source": "synth",
                }
            )
            truth_row.update(
                {
                    "trade_id": trade_id,
                    "stake_id": stake.stake_id,
                    "true_fv": nav0,
                    "unfunded": unfunded,
                    "years_left": years_left,
                    "years_to_ip_end": years_to_ip,
                    "growth": growth,
                    "staleness_days": staleness,
                    "hy": float(m.hy[day]),
                    "price": price,
                    "price_over_fv": price / nav0,
                    "calls_since": calls_since,
                    "dists_since": dists_since,
                    "portfolio": portfolio,
                    "investment_period_years": sp.investment_period,
                }
            )
            truth.append(truth_row)
    return rows, truth
