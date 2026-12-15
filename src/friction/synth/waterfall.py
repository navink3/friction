"""The generator's own distribution waterfall, separate from the model's engine.

Whole fund (European): limited partners first receive their contributions plus a
compounding preferred return; the GP then catches up at 100% until it holds `carry` of
all profit; after that, profit splits `1 - carry` / `carry`.

Deal by deal (American): each exit pays carry on that deal's profit if the deal cleared the
hurdle on its own cost, with a full catch-up. No netting of losses; no clawback. A
deliberate simplification; the model's engine is tested against hand-worked examples, not
against this.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class WholeFundState:
    """Running state of a whole-fund waterfall, all in fund currency."""

    hurdle: float
    carry: float
    hurdle_balance: float = 0.0  # what LPs must still receive to reach the hurdle
    contributed: float = 0.0
    lp_received: float = 0.0
    gp_received: float = 0.0
    last_years: float = 0.0

    def accrue(self, years: float) -> None:
        if self.hurdle_balance > 0 or self.hurdle > 0:
            grow = (1.0 + self.hurdle) ** max(years - self.last_years, 0.0)
            self.hurdle_balance *= grow
        self.last_years = years

    def contribute(self, amount: float, years: float) -> None:
        self.accrue(years)
        self.hurdle_balance += amount
        self.contributed += amount

    def split(self, amount: float) -> tuple[float, float]:
        """LP and GP shares of `amount` distributed now, without changing the state."""
        lp, gp = split_whole_fund(
            amount,
            self.hurdle_balance,
            self.contributed,
            self.lp_received,
            self.gp_received,
            self.carry,
        )
        return float(lp), float(gp)

    def distribute(self, amount: float, years: float) -> tuple[float, float]:
        self.accrue(years)
        lp, gp = self.split(amount)
        self.hurdle_balance -= lp
        self.lp_received += lp
        self.gp_received += gp
        return lp, gp


def split_whole_fund(
    amount: np.ndarray | float,
    hurdle_balance: np.ndarray | float,
    contributed: np.ndarray | float,
    lp_received: np.ndarray | float,
    gp_received: np.ndarray | float,
    carry: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised whole-fund split with a 100% catch-up."""
    a = np.asarray(amount, dtype=float)
    to_hurdle = np.maximum(np.asarray(hurdle_balance, dtype=float), 0.0)
    first = np.minimum(a, to_hurdle)
    excess = a - first
    lp_profit = np.asarray(lp_received, dtype=float) + first - np.asarray(contributed, dtype=float)
    catch_up = np.maximum(carry / (1.0 - carry) * lp_profit - gp_received, 0.0)
    gp = np.where(excess <= catch_up, excess, catch_up + carry * (excess - catch_up))
    gp = np.where(excess > 0, gp, 0.0)
    return a - gp, gp


def deal_by_deal_carry(
    value: np.ndarray | float,
    cost: float,
    years_held: np.ndarray | float,
    hurdle: float,
    carry: float,
) -> np.ndarray:
    """Carry on one deal sold at `value` after `years_held` (full catch-up)."""
    v = np.asarray(value, dtype=float)
    profit = v - cost
    cleared = v >= cost * (1.0 + hurdle) ** np.asarray(years_held, dtype=float)
    return np.where(cleared & (profit > 0), carry * profit, 0.0)
