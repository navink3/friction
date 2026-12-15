"""True value paths of individual holdings, and the observations each one produces.

Every simulation returns a `Holding`: the fund's true value of the position per day (local
currency), how and when it ended, and rows for the Class B tables. Observations are noisy
and late views of the truth; the truth itself never enters a contract table.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from friction.contract.enums import Strategy
from friction.synth.markets import DT, Markets
from friction.synth.params import STRATEGIES, VALUE_DRIFT, Planted
from friction.synth.valuation import cap_rate, floating_loan_price, log_ev_revenue

S = Strategy
SQ = np.sqrt(DT)
ROUND_NAMES = [
    "Seed",
    "Series A",
    "Series B",
    "Series C",
    "Series D",
    "Series E",
    "Series F",
    "Series G",
    "Series H",
]
PROPERTY_TYPES = ["office", "industrial", "residential", "retail", "hotel"]

# Picks the day a voluntary exit happens: (entry, earliest, horizon, base hazard) -> day
ExitDraw = Callable[[int, int, int, float], int]


@dataclass
class Holding:
    company_id: str
    strategy: str
    sector: str
    currency: str
    entry: int
    end: int
    exit_type: str  # exit, default, failure, maturity, prepayment, horizon
    value: np.ndarray  # fund's true value, local currency; 0 outside [entry, end]
    cost: float
    proceeds: float
    ownership: float
    instrument: str
    ev: np.ndarray  # whole-company gross asset value (NaN outside life)
    debt: np.ndarray
    income: list[tuple[int, float]] = field(default_factory=list)  # (day, amount) to the fund
    rows: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    entry_row: dict[str, Any] | None = None
    venture_post: np.ndarray | None = None  # last headline post-money known, per day
    truth: dict[str, Any] = field(default_factory=dict)

    @property
    def is_written_off(self) -> bool:
        return self.exit_type in ("default", "failure") and self.proceeds == 0.0


@dataclass
class SimContext:
    m: Markets
    planted: Planted
    rng: np.random.Generator
    draw_exit: ExitDraw

    def known_lag(self, as_of: pd.Timestamp, lag: tuple[int, int], hour: int = 15) -> pd.Timestamp:
        days = int(self.rng.integers(lag[0], lag[1] + 1))
        return as_of.normalize() + pd.Timedelta(days=days, hours=hour)


def _years_between(m: Markets, a: int, b: int) -> float:
    return float(m.years[b] - m.years[a])


def _empty(n: int) -> np.ndarray:
    return np.full(n, np.nan)


def _quarters_in(m: Markets, start: int, end: int) -> np.ndarray:
    q = m.quarter_ends
    return q[(q >= start) & (q <= end)]


def _finish(value: np.ndarray, entry: int, end: int) -> np.ndarray:
    out = np.zeros_like(value)
    out[entry : end + 1] = value[entry : end + 1]
    return out


# ------------------------------------------------------------------ buyout and growth


def sim_operating_company(
    ctx: SimContext,
    company_id: str,
    strategy: str,
    sector: str,
    currency: str,
    entry: int,
    horizon: int,
    amount: float,
) -> Holding:
    """Buyout or growth equity: EV follows the sector's comparables; equity = EV - net debt."""
    m, rng, P = ctx.m, ctx.rng, ctx.planted
    bp = P.buyout
    sp = STRATEGIES[strategy]
    growth_strategy = strategy == S.GROWTH
    n = m.n

    lo, hi = bp.growth_comps_loading_range if growth_strategy else bp.comps_loading_range
    loading = rng.uniform(lo, hi)
    d_index = np.diff(m.sector_log_index[sector], prepend=m.sector_log_index[sector][0])
    steps = (
        loading * d_index + VALUE_DRIFT[strategy] * DT + sp.idio_vol * SQ * rng.standard_normal(n)
    )
    if growth_strategy:
        steps -= bp.growth_rate_duration * np.diff(m.y10, prepend=m.y10[0])
    log_path = np.zeros(n)
    log_path[entry:] = np.cumsum(steps[entry:]) - steps[entry]

    if growth_strategy:
        mu_g, mu_m = rng.uniform(0.15, 0.45), rng.uniform(-0.25, 0.15)
    else:
        mu_g, mu_m = rng.uniform(0.02, 0.10), rng.uniform(0.12, 0.30)
    g0, m0 = mu_g, mu_m
    eps0 = P.multiple.noise_sd * rng.standard_normal()
    log_r0 = log_ev_revenue(P.multiple, sector, g0, m0, m.y10[entry], private=True) + eps0

    ownership = rng.uniform(*bp.ownership_range)
    if growth_strategy:
        debt_ratio = rng.uniform(0.0, 0.10)
    else:
        leverage = rng.uniform(*bp.leverage_range)
        debt_ratio = min(leverage * m0 / np.exp(log_r0), 0.75)
    ev0 = amount / (ownership * (1.0 - debt_ratio))
    ev = _empty(n)
    ev[entry:] = ev0 * np.exp(log_path[entry:])
    debt = _empty(n)
    elapsed = m.years[entry:] - m.years[entry]
    paydown = 0.0 if growth_strategy else bp.debt_paydown
    debt[entry:] = debt_ratio * ev0 * np.exp(-paydown * elapsed)
    equity = np.maximum(ev - debt, 0.0)

    # Default (buyout: EV below debt at a quarter end) or failure (growth: cash burn).
    forced, forced_type = horizon, "horizon"
    qs = _quarters_in(m, entry + 1, horizon)
    if not growth_strategy:
        under = qs[ev[qs] < debt[qs]]
        if len(under):
            forced, forced_type = int(under[0]), "default"
    min_hold = entry + int(sp.min_hold_years * 252)
    exit_day = ctx.draw_exit(entry, min_hold, horizon, sp.exit_hazard)
    end, exit_type = (exit_day, "exit") if exit_day < forced else (forced, forced_type)

    # Quarterly growth and margin paths, and the financials they produce.
    rows: list[dict[str, Any]] = []
    g, mg = g0, m0
    recurring = rng.uniform(0.3, 0.9)
    failure_day = None
    for q in _quarters_in(m, entry, end):
        g = mu_g + 0.7 * (g - mu_g) + 0.03 * rng.standard_normal() - 0.05 * m.stress[q]
        mg = mu_m + 0.8 * (mg - mu_m) + 0.01 * rng.standard_normal()
        if growth_strategy and mg < 0 and failure_day is None:
            hazard = bp.growth_failure_hazard * (1 + 2 * m.stress[q]) / 4.0
            if rng.random() < hazard:
                failure_day = int(q)
        log_r = log_ev_revenue(P.multiple, sector, g, mg, m.y10[q], private=True)
        log_r += P.multiple.noise_sd * rng.standard_normal()
        revenue = ev[q] / np.exp(log_r)
        ebitda = revenue * mg
        as_of = m.close(int(q))
        rows.append(
            {
                "company_id": company_id,
                "period_type": "ltm",
                "revenue": revenue,
                "ebitda": ebitda,
                "ebit": 0.8 * ebitda if ebitda > 0 else ebitda - 0.03 * revenue,
                "net_debt": debt[q],
                "cash": (0.10 if growth_strategy else 0.05) * ev[q],
                "interest_expense": debt[q] * (m.y10[q] + 0.05),
                "operating_cash_flow": 0.7 * ebitda,
                "capex": 0.03 * revenue,
                "recurring_revenue_share": recurring,
                "rd_expense": (0.12 if growth_strategy else 0.02) * revenue,
                "sm_expense": (0.20 if growth_strategy else 0.05) * revenue,
                "currency": currency,
                "as_of": as_of,
                "known_at": ctx.known_lag(as_of, P.reporting.financials_lag_days),
                "source": "synth",
                "_growth": g,
                "_margin": mg,
                "_log_ev_revenue": log_r,
            }
        )
    if failure_day is not None and failure_day < end:
        end, exit_type = failure_day, "failure"
        rows = [r for r in rows if r["as_of"] <= m.close(failure_day)]

    value = ownership * equity
    if exit_type in ("default", "failure"):
        value[end:] = 0.0
    proceeds = 0.0 if exit_type in ("default", "failure") else float(value[end])
    revenue0 = ev0 / np.exp(log_r0)
    ebitda0 = revenue0 * m0
    entry_row = {
        "company_id": company_id,
        "entry_ev": ev0,
        "entry_ebitda": ebitda0,
        "entry_revenue": revenue0,
        "entry_net_debt": debt_ratio * ev0,
        "entry_multiple": ev0 / revenue0 if growth_strategy else ev0 / ebitda0,
        "entry_multiple_basis": "ev_revenue" if growth_strategy else "ev_ebitda",
        "currency": currency,
        "as_of": m.close(entry),
        "known_at": m.close(entry) + pd.Timedelta(days=30),
        "source": "synth",
    }
    return Holding(
        company_id=company_id,
        strategy=strategy,
        sector=sector,
        currency=currency,
        entry=entry,
        end=end,
        exit_type=exit_type,
        value=_finish(value, entry, end),
        cost=amount,
        proceeds=proceeds,
        ownership=ownership,
        instrument="common_equity",
        ev=ev,
        debt=debt,
        rows={"company_financials": rows},
        entry_row=entry_row,
        truth={
            "comps_loading": loading,
            "debt_ratio_entry": debt_ratio,
            "mean_growth": mu_g,
            "mean_margin": mu_m,
            "idio_vol": sp.idio_vol,
        },
    )


# ------------------------------------------------------------------------- venture


def sim_venture(
    ctx: SimContext,
    company_id: str,
    sector: str,
    currency: str,
    entry: int,
    horizon: int,
    amount: float,
) -> Holding:
    m, rng, P = ctx.m, ctx.rng, ctx.planted
    vp = P.venture
    sp = STRATEGIES[S.VENTURE]
    n = m.n
    steps = m.r_vc + VALUE_DRIFT[S.VENTURE] * DT + sp.idio_vol * SQ * rng.standard_normal(n)
    log_path = np.zeros(n)
    log_path[entry:] = np.cumsum(steps[entry:]) - steps[entry]
    ownership = rng.uniform(*vp.ownership_range)
    v0 = amount / ownership
    v = _empty(n)
    v[entry:] = v0 * np.exp(log_path[entry:])

    # Funding rounds: the fund's own round at entry, then every 1-2 years.
    rounds: list[dict[str, Any]] = []
    post_known = np.full(n, np.nan)
    round_idx = int(rng.integers(1, 4))
    day = entry
    failure_day = None
    round_days = [entry]
    while True:
        gap = int(rng.uniform(*vp.round_interval_years) * 252)
        nxt = day + gap
        if nxt > horizon:
            break
        round_days.append(nxt)
        day = nxt
    for rank, d in enumerate(round_days):
        post = v[d] * vp.preference_overstatement * np.exp(0.1 * rng.standard_normal())
        as_of = m.close(d)
        known = ctx.known_lag(as_of, P.reporting.round_report_lag_days, hour=12)
        rounds.append(
            {
                "company_id": company_id,
                "round_name": ROUND_NAMES[min(round_idx + rank, len(ROUND_NAMES) - 1)],
                "post_money": post,
                "amount_raised": post * rng.uniform(0.1, 0.25),
                "share_class": f"Preferred {ROUND_NAMES[min(round_idx + rank, 8)].split()[-1]}",
                "liquidation_preference_multiple": 1.0,
                "participating": False,
                "seniority_rank": 1,
                "fund_holds_class": rank == 0,
                "currency": currency,
                "as_of": as_of,
                "known_at": known,
                "source": "synth",
                "_true_value": v[d],
            }
        )
        known_day = min(m.day_of(known), n - 1)
        post_known[known_day:] = post

    # Failure: hazard rises in stress and after a large fall since the last round.
    round_value_by_day = np.full(n, np.nan)
    for d in round_days:
        round_value_by_day[d:] = v[d]
    down = v < 0.6 * round_value_by_day
    hazard = vp.failure_hazard * np.where(m.stress, vp.failure_stress_multiple, 1.0)
    hazard = hazard * np.where(down, vp.failure_down_multiple, 1.0) * DT
    u = rng.random(n)
    fails = np.nonzero((u < hazard) & (np.arange(n) > entry) & (np.arange(n) <= horizon))[0]
    if len(fails):
        failure_day = int(fails[0])

    # Exits happen only once value has multiplied (IPO or sale).
    trigger = np.nonzero(v >= vp.exit_multiple_trigger * v0)[0]
    earliest = max(entry + int(sp.min_hold_years * 252), int(trigger[0]) if len(trigger) else n)
    exit_day = (
        ctx.draw_exit(entry, earliest, horizon, sp.exit_hazard) if earliest <= horizon else horizon
    )
    end, exit_type = exit_day, ("exit" if exit_day < horizon else "horizon")
    if failure_day is not None and failure_day < end:
        end, exit_type = failure_day, "failure"
    rounds = [r for r in rounds if r["as_of"] <= m.close(end)]

    value = ownership * np.nan_to_num(v)
    if exit_type == "failure":
        value[end:] = 0.0
    proceeds = 0.0 if exit_type == "failure" else float(value[end])
    for r in rounds:
        r["_ownership"] = ownership
    return Holding(
        company_id=company_id,
        strategy=S.VENTURE,
        sector=sector,
        currency=currency,
        entry=entry,
        end=end,
        exit_type=exit_type,
        value=_finish(value, entry, end),
        cost=amount,
        proceeds=proceeds,
        ownership=ownership,
        instrument="preferred_equity",
        ev=v,
        debt=np.where(np.isnan(v), np.nan, 0.0),
        rows={"venture_rounds": rounds},
        venture_post=post_known,
        truth={"idio_vol": sp.idio_vol, "n_rounds": len(rounds)},
        entry_row={
            "company_id": company_id,
            "entry_ev": v0,
            "entry_multiple": vp.preference_overstatement,
            "entry_multiple_basis": "post_money",
            "currency": currency,
            "as_of": m.close(entry),
            "known_at": m.close(entry) + pd.Timedelta(days=30),
            "source": "synth",
        },
    )


# ------------------------------------------------------------------------ credit


def sim_loan(
    ctx: SimContext,
    company_id: str,
    facility_id: str,
    sector: str,
    currency: str,
    entry: int,
    horizon: int,
    amount: float,
) -> Holding:
    m, rng, P = ctx.m, ctx.rng, ctx.planted
    cp = P.credit
    n = m.n
    grades = list(cp.grade_probs)
    grade = str(rng.choice(grades, p=list(cp.grade_probs.values())))
    mult = cp.spread_multiple[grade]
    s0 = mult * m.hy[entry]
    maturity_true = entry + int(cp.maturity_years * 252)
    maturity = min(maturity_true, n - 1)
    days = np.arange(n)
    ref = np.maximum(m.y10 + cp.ref_rate_offset, 0.0)
    years_left = (maturity - days) * DT
    price = floating_loan_price(ref, s0, mult * m.hy, years_left)

    hazard = cp.base_default[grade] * (m.hy / cp.default_spread_ref) ** cp.default_spread_power * DT
    u = rng.random(n)
    live = (days > entry) & (days <= min(maturity, horizon))
    defaults = np.nonzero((u < hazard) & live)[0]
    default_day = int(defaults[0]) if len(defaults) else None
    prepay_day = ctx.draw_exit(entry, entry + 252, min(maturity, horizon), cp.prepay_hazard)

    value = np.zeros(n)
    if default_day is not None and default_day < prepay_day:
        workout_end = min(default_day + int(cp.workout_years * 252), n - 1)
        end, exit_type = workout_end, "default"
        value[entry:default_day] = amount * price[entry:default_day]
        value[default_day : end + 1] = amount * cp.recovery
        proceeds = amount * cp.recovery
        if end >= horizon and horizon < workout_end:
            end, exit_type = horizon, "horizon"
    else:
        end = prepay_day
        if end >= maturity and maturity_true <= horizon:
            end, exit_type, proceeds = maturity, "maturity", amount
        elif end >= horizon:
            end, exit_type, proceeds = horizon, "horizon", float(amount * price[horizon])
        else:
            exit_type, proceeds = "prepayment", amount
        value[entry : end + 1] = amount * price[entry : end + 1]
    performing_until = default_day if default_day is not None else end

    income = []
    rows = []
    seniority = "first_lien" if rng.random() < 0.8 else "unitranche"
    maturity_ts = m.close(0) + pd.Timedelta(days=round((maturity_true * DT) * 365.25))
    for q in _quarters_in(m, entry + 1, end):
        if q <= performing_until:
            income.append((int(q), amount * (ref[q] + s0) / 4.0))
        as_of = m.close(int(q))
        rows.append(
            {
                "facility_id": facility_id,
                "company_id": company_id,
                "principal": amount,
                "coupon_type": "floating",
                "spread_bps": s0 * 1e4,
                "reference_rate": "SOFR",
                "floor_rate": 0.0,
                "maturity_date": maturity_ts,
                "seniority": seniority,
                "grade": grade,
                "pik_share": 0.0,
                "non_accrual": bool(default_day is not None and q >= default_day),
                "currency": currency,
                "as_of": as_of,
                "known_at": ctx.known_lag(as_of, P.reporting.financials_lag_days),
                "source": "synth",
            }
        )
    ev = np.where(value > 0, value, np.nan)
    return Holding(
        company_id=company_id,
        strategy=S.PRIVATE_CREDIT,
        sector=sector,
        currency=currency,
        entry=entry,
        end=end,
        exit_type=exit_type,
        value=_finish(value, entry, end),
        cost=amount,
        proceeds=float(proceeds),
        ownership=1.0,
        instrument="loan",
        ev=ev,
        debt=np.where(np.isnan(ev), np.nan, 0.0),
        income=income,
        rows={"credit_positions": rows},
        truth={
            "grade": grade,
            "spread_multiple": mult,
            "coupon_spread": s0,
            "default_day": default_day,
            "maturity_day": maturity_true,
        },
    )


# ----------------------------------------------------------------- infrastructure


def sim_infrastructure(
    ctx: SimContext,
    company_id: str,
    currency: str,
    entry: int,
    horizon: int,
    amount: float,
) -> Holding:
    m, rng, P = ctx.m, ctx.rng, ctx.planted
    ip = P.infra
    sp = STRATEGIES[S.INFRASTRUCTURE]
    n = m.n
    steps = ip.market_beta * m.r_mkt + ip.idio_vol * SQ * rng.standard_normal(n)
    shock = np.zeros(n)
    shock[entry:] = np.cumsum(steps[entry:]) - steps[entry]
    shock = np.exp(shock)
    infl = np.zeros(n)
    infl[entry:] = np.cumsum(m.breakeven[entry:] * DT)
    infl_index = np.exp(infl)
    pay_years = np.arange(1, ip.years + 1, dtype=float)

    elapsed = np.clip(m.years - m.years[entry], 0.0, None)
    remaining = pay_years[None, :] - elapsed[:, None]
    disc = np.where(
        remaining > 0,
        np.exp(-(m.y_real[:, None] + ip.discount_premium) * np.maximum(remaining, 0.0)),
        0.0,
    )
    annuity = disc.sum(axis=1)
    ownership = rng.uniform(0.3, 0.6)
    cf_real = amount / (ownership * annuity[entry])
    gav = _empty(n)
    gav[entry:] = cf_real * shock[entry:] * infl_index[entry:] * annuity[entry:]

    min_hold = entry + int(sp.min_hold_years * 252)
    end = ctx.draw_exit(entry, min_hold, horizon, sp.exit_hazard)
    exit_type = "exit" if end < horizon else "horizon"
    value = ownership * np.nan_to_num(gav)

    income = []
    for y in pay_years:
        d = entry + int(y * 252)
        if d <= end:
            income.append((d, ownership * cf_real * shock[d] * infl_index[d]))
    rows = []
    power = 0.2 if rng.random() < 0.3 else 0.0
    for q in m.quarter_ends[(m.quarter_ends >= entry) & (m.quarter_ends <= end)]:
        if pd.Timestamp(m.days[q]).month != 12:
            continue
        as_of = m.close(int(q))
        known = ctx.known_lag(as_of, P.reporting.financials_lag_days)
        for y in pay_years:
            pay_day_years = float(m.years[entry] + y)
            if pay_day_years <= m.years[q]:
                continue
            tau = pay_day_years - float(m.years[q])
            projected = cf_real * shock[q] * infl_index[q] * np.exp(m.breakeven[q] * tau)
            projected *= np.exp(ip.projection_noise_sd * rng.standard_normal())
            period_end = (as_of + pd.Timedelta(days=round(tau * 365.25))).normalize()
            rows.append(
                {
                    "company_id": company_id,
                    "period_end": period_end,
                    "cash_flow": projected,
                    "contracted_share": ip.contracted_share,
                    "inflation_index": "CPI",
                    "inflation_pass_through": ip.pass_through,
                    "power_price_share": power,
                    "currency": currency,
                    "as_of": as_of,
                    "known_at": known,
                    "source": "synth",
                }
            )
    return Holding(
        company_id=company_id,
        strategy=S.INFRASTRUCTURE,
        sector="infrastructure",
        currency=currency,
        entry=entry,
        end=end,
        exit_type=exit_type,
        value=_finish(value, entry, end),
        cost=amount,
        proceeds=float(value[end]),
        ownership=ownership,
        instrument="common_equity",
        ev=gav,
        debt=np.where(np.isnan(gav), np.nan, 0.0),
        income=income,
        rows={"infra_cashflows": rows},
        truth={"cf_real": cf_real, "discount_premium": ip.discount_premium},
    )


# ------------------------------------------------------------------- real estate


def sim_property(
    ctx: SimContext,
    company_id: str,
    currency: str,
    entry: int,
    horizon: int,
    amount: float,
) -> Holding:
    m, rng, P = ctx.m, ctx.rng, ctx.planted
    rp = P.real_estate
    sp = STRATEGIES[S.REAL_ESTATE]
    n = m.n
    loading = rng.uniform(*rp.reit_loading_range)
    steps = loading * m.r_reit + VALUE_DRIFT[S.REAL_ESTATE] * DT
    steps = steps + sp.idio_vol * SQ * rng.standard_normal(n)
    log_path = np.zeros(n)
    log_path[entry:] = np.cumsum(steps[entry:]) - steps[entry]
    ownership = rng.uniform(0.5, 1.0)
    gav0 = amount / (ownership * (1.0 - rp.ltv))
    gav = _empty(n)
    gav[entry:] = gav0 * np.exp(log_path[entry:])
    debt_amount = rp.ltv * gav0
    debt = np.where(np.isnan(gav), np.nan, debt_amount)
    mortgage_rate = m.y10[entry] + rp.mortgage_spread
    maturity_true = entry + int(rp.mortgage_years * 252)
    maturity = min(maturity_true, n - 1)

    ptype = str(rng.choice(PROPERTY_TYPES))
    occupancy = rng.uniform(0.80, 0.98)
    walt0 = rng.uniform(2.0, 10.0)
    indexed = rng.uniform(0.0, 0.8)
    cap_noise = P.cap_rate.noise_sd * rng.standard_normal()

    foreclose = np.nonzero(
        (gav * rp.foreclosure_ltv < debt_amount * 1.0)
        & (np.arange(n) > entry)
        & (np.arange(n) <= horizon)
    )[0]
    forced, forced_type = horizon, "horizon"
    if len(foreclose):
        forced, forced_type = int(foreclose[0]), "default"
    if maturity_true <= horizon and gav[maturity] < debt_amount and maturity < forced:
        forced, forced_type = maturity, "default"
    min_hold = entry + int(sp.min_hold_years * 252)
    exit_day = ctx.draw_exit(entry, min_hold, horizon, sp.exit_hazard)
    end, exit_type = (exit_day, "exit") if exit_day < forced else (forced, forced_type)

    equity = np.maximum(np.nan_to_num(gav) - debt_amount, 0.0)
    value = ownership * equity
    if exit_type == "default":
        value[end:] = 0.0
    rows = []
    last_appraisal: tuple[float, float, pd.Timestamp] | None = None
    qs = _quarters_in(m, entry, end)
    for i, q in enumerate(qs):
        walt = max(walt0 - 0.25 * i, 1.0)
        c = cap_rate(P.cap_rate, ptype, m.y_real[q], occupancy, walt) + cap_noise
        noi_fwd = gav[q] * c
        as_of = m.close(int(q))
        if pd.Timestamp(m.days[q]).month == 12 or last_appraisal is None:
            recent = gav[qs[max(0, i - 3) : i + 1]]
            appraised = float(np.mean(recent)) * np.exp(
                rp.appraisal_bias_sd * rng.standard_normal()
            )
            last_appraisal = (appraised, noi_fwd / appraised, as_of.normalize())
        rows.append(
            {
                "company_id": company_id,
                "property_type": ptype,
                "noi_ltm": 0.98 * noi_fwd * np.exp(0.02 * rng.standard_normal()),
                "noi_forward": noi_fwd * np.exp(0.02 * rng.standard_normal()),
                "occupancy": occupancy,
                "walt_years": walt,
                "indexed_lease_share": indexed,
                "appraised_value": last_appraisal[0],
                "appraisal_cap_rate": last_appraisal[1],
                "appraisal_date": last_appraisal[2],
                "mortgage_balance": debt_amount,
                "mortgage_rate": mortgage_rate,
                "mortgage_maturity": (
                    m.close(0) + pd.Timedelta(days=round(maturity_true * DT * 365.25))
                ).normalize(),
                "capex_reserve": 0.0,
                "currency": currency,
                "as_of": as_of,
                "known_at": ctx.known_lag(as_of, P.reporting.financials_lag_days),
                "source": "synth",
                "_cap_rate": c,
            }
        )
    return Holding(
        company_id=company_id,
        strategy=S.REAL_ESTATE,
        sector="real_estate",
        currency=currency,
        entry=entry,
        end=end,
        exit_type=exit_type,
        value=_finish(value, entry, end),
        cost=amount,
        proceeds=0.0 if exit_type == "default" else float(value[end]),
        ownership=ownership,
        instrument="property",
        ev=gav,
        debt=debt,
        rows={"real_estate_assets": rows},
        truth={
            "reit_loading": loading,
            "property_type": ptype,
            "cap_noise": cap_noise,
            "ltv_entry": rp.ltv,
        },
    )
