"""Cash-flow pacing: a Takahashi-Alexander type model, extended
so that the distribution rate responds to the market.

Per year: calls = RC x unfunded (RC_post after the investment period); value grows at G;
distributions = RD(age) x value, with RD(age) = min(1, (age / L)^B) x exp(k x market
return over the past year). Fitted per strategy from fund reports; projected per stake on a
quarterly grid until fully distributed.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import Any, cast

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from friction import config
from friction.backtest.baselines import strategy_index_series
from friction.store import Snapshot


@dataclass(frozen=True)
class Pacing:
    rc: float  # annual call rate on unfunded, investment period
    rc_post: float  # after it
    growth: float  # annual value growth
    life: float  # years to full distribution
    bow: float
    market: float  # sensitivity of the distribution rate to last year's market return
    ip_years: float

    def rd(self, age: float | np.ndarray, market_1y: float = 0.0) -> np.ndarray:
        base = (
            np.minimum(1.0, np.maximum(np.asarray(age, dtype=float), 0.0) / self.life) ** self.bow
        )
        return np.minimum(1.0, base * np.exp(self.market * market_1y))

    def project(
        self,
        value: float,
        unfunded: float,
        age: float,
        market_1y: float = 0.0,
        growth: float | None = None,
        life_shift: float = 0.0,
        horizon_years: float = 25.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Quarterly (distributions, calls) for a stake of `value` and `unfunded` at `age`."""
        g = (1.0 + (self.growth if growth is None else growth)) ** 0.25
        p = replace_life(self, self.life + life_shift)
        n = int(max(4, min(horizon_years, max(p.life - age, 1.0) + 2.0) * 4))
        dist, calls = np.zeros(n), np.zeros(n)
        v, u = value, unfunded
        for k in range(n):
            a = age + k / 4.0
            rc = self.rc if a < self.ip_years else self.rc_post
            calls[k] = u * (1.0 - (1.0 - rc) ** 0.25)
            u -= calls[k]
            v = v * g + calls[k]
            rd_q = 1.0 - (1.0 - float(p.rd(a, market_1y if k < 4 else 0.0))) ** 0.25
            dist[k] = v if (k == n - 1 or a >= p.life) else v * rd_q
            v -= dist[k]
            if v <= 1e-9 * max(value, 1.0) and u <= 1e-9 * max(unfunded, 1.0):
                return dist[: k + 1], calls[: k + 1]
        return dist, calls


def replace_life(p: Pacing, life: float) -> Pacing:
    return Pacing(p.rc, p.rc_post, p.growth, max(life, 1.0), p.bow, p.market, p.ip_years)


def scenarios(p: Pacing) -> dict[str, dict[str, float]]:
    """Base, downside and upside cases: growth and exit timing, not odds."""
    s = config.load("layer2")["scenarios"]
    return {
        "base": {"growth": p.growth, "life_shift": 0.0},
        "downside": {"growth": p.growth - s["growth_shift"], "life_shift": s["life_shift"]},
        "upside": {"growth": p.growth + s["growth_shift"], "life_shift": -s["life_shift"]},
    }


def fit_pacing(snap: Snapshot, strategy: str, defaults: dict[str, Any]) -> Pacing:
    """Fit RC, G, L, B and the market loading for one strategy from its funds' reports."""
    funds = snap.latest("funds").set_index("fund_id")
    funds = funds[funds["strategy"] == strategy]
    nav = snap.latest("fund_nav")
    nav = nav[nav["fund_id"].isin(funds.index)].sort_values(["fund_id", "as_of"])
    flows = snap.table("fund_cashflows")
    flows = flows[flows["fund_id"].isin(funds.index) & (flows["as_of"] <= snap.at)]
    ip = float(funds["investment_period_years"].median()) if len(funds) else defaults["ip_years"]
    if not np.isfinite(ip):
        ip = defaults["ip_years"]
    index = strategy_index_series(snap, strategy)
    obs = []  # (age, rd_annualised, rc_annualised, growth, market_1y)
    first_close: dict[Any, Any] = funds["first_close"].to_dict()
    for fid, g in nav.groupby("fund_id"):
        first = first_close.get(fid)
        if first is None or pd.isna(first) or len(g) < 2:
            continue
        start = pd.Timestamp(first)
        f = flows[flows["fund_id"] == fid]
        recs: list[dict[Any, Any]] = g.to_dict("records")
        for a, b in pairwise(recs):
            if not a["nav"] > 0 or pd.isna(a["unfunded_total"]):
                continue
            a_at, b_at = pd.Timestamp(a["as_of"]), pd.Timestamp(b["as_of"])
            w = f[(f["as_of"] > a_at) & (f["as_of"] <= b_at)]
            dist = float(w.loc[w["flow_type"] == "distribution", "amount"].sum())
            call = float(w.loc[w["flow_type"] == "capital_call", "amount"].sum())
            age = (a_at - start).days / 365.25
            m1 = (
                float(
                    cast(Any, index.asof(a_at))
                    / cast(Any, index.asof(a_at - pd.DateOffset(years=1)))
                    - 1
                )
                if len(index)
                else 0.0
            )
            obs.append(
                (
                    age,
                    dist / (a["nav"] * 1.0),
                    call / max(a["unfunded_total"], 1e-9),
                    (b["nav"] + dist - call) / a["nav"] - 1.0,
                    m1 if np.isfinite(m1) else 0.0,
                )
            )
    if len(obs) < defaults["min_quarters"]:
        return Pacing(
            defaults["rc"],
            defaults["rc_post"],
            defaults["growth"],
            defaults["life"],
            defaults["bow"],
            0.0,
            ip,
        )
    o = np.array(obs)
    age, rd_q, rc_q, ret, m1 = o.T
    from friction.layer1.returns import reported_returns

    rr = reported_returns(snap)
    rr = rr[rr["fund_id"].isin(funds.index)]
    q_ret = rr["ret"].to_numpy() if len(rr) >= defaults["min_quarters"] else ret
    # Expected (arithmetic) growth: a mean of log returns would subtract half the variance,
    # several points a year for volatile funds, and projections need expected cash flows.
    growth = float(np.clip((1.0 + np.mean(np.clip(q_ret, -0.9, None))) ** 4 - 1.0, -0.2, 0.4))
    in_ip = age < ip

    def annual(rate_q: np.ndarray) -> float:
        # Calls are lumpy (one per deal), so pool the quarters: mean quarterly rate.
        if len(rate_q) == 0:
            return 0.0
        q = float(np.clip(np.mean(np.clip(rate_q, 0, 1)), 0.0, 0.99))
        return float(np.clip(1 - (1 - q) ** 4, 0.0, 0.95))

    rc = annual(rc_q[in_ip]) if in_ip.any() else defaults["rc"]
    rc_post = annual(rc_q[~in_ip]) if (~in_ip).any() else defaults["rc_post"]
    rd_a = 1 - (1 - np.clip(rd_q, 0, 0.99)) ** 4

    def resid(p: np.ndarray) -> np.ndarray:
        model = np.minimum(1.0, np.maximum(age, 0) / p[0]) ** p[1] * np.exp(p[2] * m1)
        return np.minimum(model, 1.0) - rd_a

    sol = least_squares(
        resid,
        [defaults["life"], defaults["bow"], 0.0],
        bounds=([3.0, 0.2, -3.0], [25.0, 10.0, 3.0]),
    )
    return Pacing(rc, rc_post, growth, float(sol.x[0]), float(sol.x[1]), float(sol.x[2]), ip)
