"""Fee and carry waterfall.

Deterministic code that turns gross asset value into the limited partners' net value.
Carry makes net value a non-linear function of gross value near the hurdle, so it cannot
be a flat percentage. Hand-worked examples: docs/worked-examples/waterfall.md.

Every function that takes a gross amount accepts an array, so Layer 1 can push a whole
distribution of gross values through the waterfall at once.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

Arr = NDArray[np.float64]


@dataclass(frozen=True)
class Terms:
    """The parts of a fund's terms that decide who receives what."""

    carry: float
    hurdle: float = 0.0
    compounding: Literal["compound", "simple"] = "compound"
    catch_up: float = 1.0  # manager's share during catch-up; 0 = no catch-up
    carry_type: Literal["whole_fund", "deal_by_deal"] = "whole_fund"
    netting: Literal["realised", "none"] = "realised"  # deal by deal only

    def __post_init__(self) -> None:
        if not 0.0 <= self.carry < 1.0:
            raise ValueError("carry must lie in [0, 1)")
        if self.catch_up and self.catch_up <= self.carry:
            raise ValueError("a catch-up share must exceed the carry rate, or be 0")
        if self.hurdle < 0:
            raise ValueError("hurdle must be non-negative")

    @classmethod
    def from_contract(
        cls, row: dict[str, Any], defaults: dict[str, Any]
    ) -> tuple[Terms, list[str]]:
        """Terms from a `fund_terms` row. Missing fields take `defaults`, and their names are
        returned so the caller records each one in the assumption log (never silently)."""
        fields = {
            "carry": "carry_rate",
            "hurdle": "hurdle_rate",
            "compounding": "hurdle_compounding",
            "catch_up": "catch_up_share",
            "carry_type": "carry_type",
        }
        values: dict[str, Any] = {}
        imputed: list[str] = []
        for attr, column in fields.items():
            v = row.get(column)
            if v is None or (isinstance(v, float) and np.isnan(v)):
                values[attr] = defaults[attr]
                imputed.append(column)
            else:
                values[attr] = v
        values["carry"] = float(values["carry"])
        values["hurdle"] = float(values["hurdle"])
        values["catch_up"] = float(values["catch_up"])
        return cls(**values), imputed


@dataclass(frozen=True)
class State:
    """Position of the waterfall just before a distribution."""

    hurdle_balance: float  # what LPs must still receive to reach the preferred return
    contributed: float
    lp_received: float
    gp_received: float


# ------------------------------------------------------------------- the tiers


def split(amount: ArrayLike, state: State, terms: Terms) -> tuple[Arr, Arr]:
    """LP and GP shares of `amount` distributed from `state`. Vectorised over `amount`."""
    a = np.asarray(amount, dtype=float)
    c, k = terms.carry, terms.catch_up
    # Tier 1 always covers at least the capital not yet returned, whatever the hurdle.
    owed = max(state.hurdle_balance, state.contributed - state.lp_received, 0.0)
    first = np.minimum(a, owed)
    excess = a - first
    if c == 0.0:
        return a.copy(), np.zeros_like(a)
    if k == 0.0:
        gp = c * excess
        return a - gp, gp
    profit_at_hurdle = state.lp_received + first + state.gp_received - state.contributed
    tier = np.maximum((c * profit_at_hurdle - state.gp_received) / (k - c), 0.0)
    in_tier = np.minimum(excess, tier)
    gp = k * in_tier + c * (excess - in_tier)
    return a - gp, gp


def hurdle_balance(times: ArrayLike, net_lp_flows: ArrayLike, at: float, terms: Terms) -> float:
    """What LPs must still receive at `at` to reach the preferred return.

    `net_lp_flows` are contributions (positive) and LP distributions (negative) at `times`.
    """
    t = np.asarray(times, dtype=float)
    f = np.asarray(net_lp_flows, dtype=float)
    mask = t <= at
    dt = at - t[mask]
    if terms.compounding == "compound":
        growth = (1.0 + terms.hurdle) ** dt
    else:
        growth = 1.0 + terms.hurdle * dt
    return float(np.sum(f[mask] * growth))


# ----------------------------------------------------------------- whole fund


@dataclass
class Ledger:
    """Running record of a fund's waterfall: contributions and both sides of every
    distribution, in time order."""

    terms: Terms
    times: list[float]
    net_lp: list[float]  # +contribution, -LP distribution
    contributed: float = 0.0
    lp_received: float = 0.0
    gp_received: float = 0.0

    @classmethod
    def empty(cls, terms: Terms) -> Ledger:
        return cls(terms, [], [])

    def state(self, at: float) -> State:
        if self.times and at < self.times[-1]:
            raise ValueError("the ledger moves forward in time only")
        return State(
            hurdle_balance(self.times, self.net_lp, at, self.terms),
            self.contributed,
            self.lp_received,
            self.gp_received,
        )

    def contribute(self, at: float, amount: float) -> None:
        self.state(at)
        self.times.append(at)
        self.net_lp.append(amount)
        self.contributed += amount

    def distribute(self, at: float, amount: float) -> tuple[float, float]:
        """Distribute a gross `amount`; returns (LP, GP)."""
        lp, gp = split(amount, self.state(at), self.terms)
        self._record(at, float(lp), float(gp))
        return float(lp), float(gp)

    def record_lp_distribution(self, at: float, lp_amount: float) -> float:
        """Record a distribution of which only the LP part is known (the usual case in fund
        reports); returns the carry the manager must have been paid alongside it."""
        gross = gross_for_lp(lp_amount, self.state(at), self.terms)
        _, gp = split(gross, self.state(at), self.terms)
        self._record(at, lp_amount, float(gp))
        return float(gp)

    def net_value(self, at: float, gross: ArrayLike) -> Arr:
        """LPs' share if the remaining assets, worth `gross`, were distributed at `at`."""
        lp, _ = split(gross, self.state(at), self.terms)
        return lp

    def _record(self, at: float, lp: float, gp: float) -> None:
        self.times.append(at)
        self.net_lp.append(-lp)
        self.lp_received += lp
        self.gp_received += gp


def gross_for_lp(lp_amount: float, state: State, terms: Terms) -> float:
    """Smallest gross distribution whose LP share is `lp_amount` (bisection).

    LP share rises with the gross amount but is flat inside a full catch-up, where every
    dollar goes to the manager. Taking the smallest gross amount means a catch-up is assumed
    paid in full before limited partners received anything beyond the hurdle.
    """
    if lp_amount <= 0:
        return 0.0
    lo, hi = lp_amount, lp_amount
    while float(split(hi, state, terms)[0]) < lp_amount:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if float(split(mid, state, terms)[0]) >= lp_amount:
            hi = mid
        else:
            lo = mid
        if hi - lo <= 1e-12 * max(hi, 1.0):
            break
    return hi


# ------------------------------------------------------------------ deal by deal


@dataclass(frozen=True)
class Deal:
    deal_id: str
    cost: float
    entry: float  # time of investment
    realised_at: float | None = None
    proceeds: float = 0.0


def deal_by_deal(deals: Sequence[Deal], terms: Terms) -> dict[str, tuple[float, float]]:
    """(LP, GP) for each realised deal, in order of realisation."""
    if terms.carry_type != "deal_by_deal":
        raise ValueError("terms are not deal by deal")
    done = sorted(
        (d for d in deals if d.realised_at is not None), key=lambda d: float(d.realised_at or 0.0)
    )
    out: dict[str, tuple[float, float]] = {}
    gp_paid = 0.0
    realised: list[Deal] = []
    for d in done:
        at = float(d.realised_at or 0.0)
        pool = [*realised, d] if terms.netting == "realised" else [d]
        state = _deal_state(pool, out, gp_paid if terms.netting == "realised" else 0.0, at, terms)
        lp, gp = split(d.proceeds, state, terms)
        out[d.deal_id] = (float(lp), float(gp))
        gp_paid += float(gp)
        realised.append(d)
    return out


def _deal_state(
    pool: Iterable[Deal],
    paid: dict[str, tuple[float, float]],
    gp_paid: float,
    at: float,
    terms: Terms,
) -> State:
    pool = list(pool)
    times = [d.entry for d in pool]
    flows = [d.cost for d in pool]
    lp_so_far = 0.0
    for d in pool:
        if d.deal_id in paid:
            times.append(float(d.realised_at or 0.0))
            flows.append(-paid[d.deal_id][0])
            lp_so_far += paid[d.deal_id][0]
    return State(
        hurdle_balance(times, flows, at, terms),
        float(sum(d.cost for d in pool)),
        lp_so_far,
        gp_paid,
    )


def deal_by_deal_net_value(
    deals: Sequence[Deal], values: Mapping[str, ArrayLike], at: float, terms: Terms
) -> Arr:
    """LPs' share if every unrealised deal were sold at `values[deal_id]` at `at`.

    With realised netting the hypothetical sales are pooled with the realised deals, in
    one tranche; without netting each deal is settled on its own.
    """
    realised = deal_by_deal(deals, terms)
    open_deals = [d for d in deals if d.realised_at is None]
    if not open_deals:
        return np.zeros(1)
    gross = [np.asarray(values[d.deal_id], dtype=float) for d in open_deals]
    if terms.netting == "realised":
        gp_paid = sum(g for _, g in realised.values())
        done = [d for d in deals if d.realised_at is not None]
        pool = [*done, *(replace(d, realised_at=at) for d in open_deals)]
        state = _deal_state(pool, realised, gp_paid, at, terms)
        total = np.sum(gross, axis=0)
        lp, _ = split(total, state, terms)
        return lp
    lp_total = np.zeros_like(gross[0])
    for d, g in zip(open_deals, gross, strict=True):
        state = _deal_state([d], {}, 0.0, at, terms)
        lp, _ = split(g, state, terms)
        lp_total = lp_total + lp
    return lp_total
