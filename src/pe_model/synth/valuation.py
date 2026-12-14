"""The generator's own valuation formulas.

Deliberately separate from the model's code: recovery tests compare the model against
these, so the model must never import them.
"""

from __future__ import annotations

import numpy as np

from pe_model.synth.params import CapRateFunction, MultipleFunction


def log_ev_revenue(
    f: MultipleFunction, sector: str, growth: float, margin: float, y10: float, private: bool
) -> float:
    """Planted log EV/revenue multiple, without noise."""
    base = f.sector_base.get(sector, float(np.mean(list(f.sector_base.values()))))
    value = (
        base
        + f.growth * growth
        + f.margin * (margin - 0.20)
        + f.rate * (y10 - 0.04)
        + f.growth_kink * max(growth - f.kink_at, 0.0)
    )
    return value + (f.private_discount if private else 0.0)


def cap_rate(
    f: CapRateFunction, property_type: str, real_yield: float, occupancy: float, walt: float
) -> float:
    """Planted cap rate, without noise."""
    c = (
        f.type_base[property_type]
        + f.real_yield * (real_yield - 0.01)
        + f.occupancy * (occupancy - 0.90)
        + f.walt * (walt - 5.0)
    )
    return max(c, f.floor)


def floating_loan_price(
    ref: np.ndarray, coupon_spread: float, market_spread: np.ndarray, years_left: np.ndarray
) -> np.ndarray:
    """Price per unit principal of a floating-rate bullet loan, continuous approximation.

    Coupons pay ref + coupon_spread; cash flows are discounted at ref + market_spread.
    """
    k = np.maximum(ref + market_spread, 1e-6)
    tau = np.maximum(years_left, 0.0)
    annuity = (1.0 - np.exp(-k * tau)) / k
    return (ref + coupon_spread) * annuity + np.exp(-k * tau)


def project_flows(
    nav: float, unfunded: float, years_left: float, years_to_ip_end: float, growth: float
) -> tuple[np.ndarray, np.ndarray]:
    """Generator's projected quarterly (distributions, calls) for a stake.

    Unfunded capital is called evenly over what remains of the investment period (or 30% of
    it over two years as reserves once the period has ended), invested at par, and grows
    with the rest of the NAV at `growth`. What remains is distributed in equal shares of the
    remaining value each quarter, so the stake is fully paid out by the end of its life.
    """
    n = max(4, round(years_left * 4))
    calls = np.zeros(n)
    if years_to_ip_end > 0:
        k = min(n, max(1, int(np.ceil(years_to_ip_end * 4))))
        calls[:k] = unfunded / k
    else:
        k = min(n, 8)
        calls[:k] = 0.3 * unfunded / k
    dist = np.zeros(n)
    value = nav
    q_growth = (1.0 + growth) ** 0.25
    for i in range(n):
        value = value * q_growth + calls[i]
        dist[i] = value / (n - i)
        value -= dist[i]
    return dist, calls


def project_and_price(
    nav: float,
    unfunded: float,
    years_left: float,
    years_to_ip_end: float,
    growth: float,
    required_return: float,
) -> float:
    """Generator's price for a stake: PV at `required_return` of its projected flows."""
    dist, calls = project_flows(nav, unfunded, years_left, years_to_ip_end, growth)
    t = (np.arange(len(dist)) + 1) / 4.0
    return float(np.sum((dist - calls) / (1.0 + required_return) ** t))
