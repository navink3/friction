"""One fund's life: investments, fees, exits, the waterfall, true and reported NAV."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from pe_model.contract.enums import Strategy
from pe_model.synth.assets import (
    ExitDraw,
    Holding,
    SimContext,
    sim_infrastructure,
    sim_loan,
    sim_operating_company,
    sim_property,
    sim_venture,
)
from pe_model.synth.markets import DT, Markets
from pe_model.synth.params import STRATEGIES, Planted
from pe_model.synth.waterfall import WholeFundState, deal_by_deal_carry, split_whole_fund

S = Strategy


@dataclass
class Manager:
    manager_id: str
    strategy: str
    theta: tuple[float, float, float]  # smoothing weights on this and the two prior quarters
    bias: float  # log level bias of marks (negative = conservative)


@dataclass
class FundSpec:
    fund_id: str
    manager: Manager
    strategy: str
    vintage: int
    currency: str
    commitments: float
    carry_type: str
    sector_pool: tuple[str, ...]


@dataclass
class FundSim:
    spec: FundSpec
    first_close: int
    ip_end: int
    horizon_true: int  # end of term plus extensions (may lie beyond the data)
    holdings: list[Holding]
    conv: list[np.ndarray]  # per holding: fund-currency units per local unit, per day
    terms: dict[str, Any]
    flows: list[dict[str, Any]]
    gross: np.ndarray
    lp_net: np.ndarray
    cum_calls: np.ndarray
    cum_lp_dist: np.ndarray
    reports: list[dict[str, Any]]  # one per reported quarter
    holding_marks: list[dict[str, Any]]  # one per holding per reported quarter
    carry_paid: float
    truth_quarters: list[dict[str, Any]] = field(default_factory=list)

    @property
    def fund_id(self) -> str:
        return self.spec.fund_id

    @property
    def strategy(self) -> str:
        return self.spec.strategy

    @property
    def unfunded(self) -> np.ndarray:
        return np.maximum(self.spec.commitments - self.cum_calls, 0.0)


def make_draw_exit(m: Markets, rng: np.random.Generator) -> ExitDraw:
    def draw(entry: int, earliest: int, horizon: int, base: float) -> int:
        if earliest >= horizon:
            return horizon
        hz = base * m.exit_intensity[earliest : horizon + 1] * DT
        hits = np.nonzero(rng.random(len(hz)) < hz)[0]
        return earliest + int(hits[0]) if len(hits) else horizon

    return draw


def _ts_minus(ts: pd.Timestamp, days: int) -> pd.Timestamp:
    return ts - pd.Timedelta(days=days)


def simulate_fund(
    spec: FundSpec,
    m: Markets,
    planted: Planted,
    rng: np.random.Generator,
    foreign_share: float,
) -> FundSim | None:
    sp = STRATEGIES[spec.strategy]
    n = m.n
    start = int(np.searchsorted(m.days.values, np.datetime64(f"{spec.vintage}-01-02")))
    first_close = start + int(rng.integers(0, 120))
    if first_close >= n - 260:
        return None
    ip_end = first_close + int(sp.investment_period * 252)
    horizon_true = first_close + int((sp.term + sp.extension) * 252)
    horizon = min(horizon_true, n - 1)
    ctx = SimContext(m, planted, rng, make_draw_exit(m, rng))

    k = sp.n_holdings
    if spec.strategy == S.PRIVATE_CREDIT:
        span = (first_close + 20, first_close + (3 * 252))
    else:
        span = (first_close + 20, ip_end - 60)
    entries = np.sort(rng.integers(span[0], span[1], size=k))
    weights = rng.uniform(0.5, 1.5, size=k)
    amounts = sp.deploy_share * spec.commitments * weights / weights.sum()

    holdings: list[Holding] = []
    convs: list[np.ndarray] = []
    for i, (entry, amount) in enumerate(zip(entries, amounts, strict=True)):
        entry = int(entry)
        if entry >= n - 5:
            continue
        local = spec.currency
        if rng.random() < foreign_share:
            local = "USD" if spec.currency != "USD" else "EUR"
        conv = m.conv(local, spec.currency)
        local_amount = float(amount / conv[entry])
        hid = f"{spec.fund_id}-C{i + 1:02d}"
        sector = str(rng.choice(spec.sector_pool))
        h_horizon = horizon
        if spec.strategy in (S.BUYOUT, S.GROWTH):
            h = sim_operating_company(
                ctx, hid, spec.strategy, sector, local, entry, h_horizon, local_amount
            )
        elif spec.strategy == S.VENTURE:
            h = sim_venture(ctx, hid, sector, local, entry, h_horizon, local_amount)
        elif spec.strategy == S.PRIVATE_CREDIT:
            h = sim_loan(ctx, hid, f"{hid}-L1", sector, local, entry, h_horizon, local_amount)
        elif spec.strategy == S.INFRASTRUCTURE:
            h = sim_infrastructure(ctx, hid, local, entry, h_horizon, local_amount)
        else:
            h = sim_property(ctx, hid, local, entry, h_horizon, local_amount)
        holdings.append(h)
        convs.append(conv)
    if not holdings:
        return None

    def alive_at_end(h: Holding) -> bool:
        return h.end >= n - 1 and h.exit_type == "horizon" and horizon_true > n - 1

    # --------------------------------------------------------------- flows and waterfall
    terms = {
        "mgmt_fee_rate_ip": sp.mgmt_fee_ip,
        "mgmt_fee_basis_ip": "committed",
        "mgmt_fee_rate_post": sp.mgmt_fee_post,
        "mgmt_fee_basis_post": "invested",
        "fee_offset_share": 1.0,
        "hurdle_rate": sp.hurdle,
        "hurdle_compounding": "compound",
        "catch_up_share": 1.0,
        "carry_rate": sp.carry,
        "carry_type": spec.carry_type,
        "gp_commitment_share": 0.0,
        "clawback": True,
        "transfer_consent_required": bool(rng.random() < 0.9),
        "rofr": bool(rng.random() < 0.5),
        "transfer_fee_share": 0.0,
    }
    events: list[tuple[int, int, str, float, str | None]] = []  # day, order, kind, amount, cid
    for h, conv in zip(holdings, convs, strict=True):
        events.append((h.entry, 0, "capital_call", h.cost * conv[h.entry], h.company_id))
        if not alive_at_end(h) and h.proceeds > 0:
            events.append((h.end, 1, "exit", h.proceeds * conv[h.end], h.company_id))
        for day, amount in h.income:
            if day < n and day < h.end:
                events.append((day, 1, "income", amount * conv[day], h.company_id))
    last_end = max(n - 1 if alive_at_end(h) else h.end for h in holdings)
    fee_stop = min(max(last_end, ip_end), horizon)
    costs = np.array([h.cost * c[h.entry] for h, c in zip(holdings, convs, strict=True)])
    for q in m.quarter_ends:
        day = int(q) + 1
        if day < first_close or day > fee_stop or day >= n:
            continue
        if day < ip_end:
            fee = sp.mgmt_fee_ip * spec.commitments / 4.0
        else:
            live = np.array([h.entry <= day and (day < h.end or alive_at_end(h)) for h in holdings])
            fee = sp.mgmt_fee_post * float(costs[live].sum()) / 4.0
        if fee > 0:
            events.append((day, 0, "management_fee", fee, None))
    events.sort(key=lambda e: (e[0], e[1]))

    state = WholeFundState(hurdle=sp.hurdle, carry=sp.carry)
    flows: list[dict[str, Any]] = []
    ev_days: list[int] = []
    ev_hb: list[float] = []
    ev_years: list[float] = []
    ev_c: list[float] = []
    ev_lp: list[float] = []
    ev_gp: list[float] = []
    cum_calls_ev: list[float] = []
    cum_lp_ev: list[float] = []
    calls_total = lp_total = carry_paid = 0.0
    holding_by_id = {h.company_id: (h, c) for h, c in zip(holdings, convs, strict=True)}
    for k_ev, (day, _, kind, amount, cid) in enumerate(events):
        yrs = float(m.years[day])
        as_of = m.close(day)
        if kind in ("capital_call", "management_fee"):
            state.contribute(amount, yrs)
            calls_total += amount
            flow_type, lp_amount = kind, amount
            known = _ts_minus(as_of, planted.reporting.call_notice_days)
        else:
            if spec.carry_type == "whole_fund":
                lp_amount, gp = state.distribute(amount, yrs)
            else:
                gp = 0.0
                if kind == "exit" and cid is not None:
                    h, conv = holding_by_id[cid]
                    gp = float(
                        deal_by_deal_carry(
                            amount,
                            h.cost * conv[h.entry],
                            m.years[h.end] - m.years[h.entry],
                            sp.hurdle,
                            sp.carry,
                        )
                    )
                lp_amount = amount - gp
                state.accrue(yrs)
                state.hurdle_balance -= lp_amount
                state.lp_received += lp_amount
                state.gp_received += gp
            carry_paid += gp
            lp_total += lp_amount
            flow_type = "distribution"
            known = _ts_minus(as_of, 2)
        flows.append(
            {
                "flow_id": f"{spec.fund_id}-FL{k_ev + 1:04d}",
                "fund_id": spec.fund_id,
                "flow_type": flow_type,
                "amount": lp_amount,
                "currency": spec.currency,
                "company_id": cid if kind != "management_fee" else None,
                "recallable": False if flow_type == "distribution" else None,
                "as_of": as_of,
                "known_at": known,
                "source": "synth",
                "_day": day,
                "_kind": kind,
                "_gross": amount,
            }
        )
        if ev_days and ev_days[-1] == day:
            ev_days.pop(), ev_hb.pop(), ev_years.pop(), ev_c.pop(), ev_lp.pop(), ev_gp.pop()
            cum_calls_ev.pop(), cum_lp_ev.pop()
        ev_days.append(day)
        ev_hb.append(state.hurdle_balance)
        ev_years.append(state.last_years)
        ev_c.append(state.contributed)
        ev_lp.append(state.lp_received)
        ev_gp.append(state.gp_received)
        cum_calls_ev.append(calls_total)
        cum_lp_ev.append(lp_total)

    days = np.arange(n)
    pos = np.searchsorted(np.array(ev_days), days, side="right") - 1
    has = pos >= 0
    pos_c = np.maximum(pos, 0)

    def daily(arr: list[float]) -> np.ndarray:
        return np.where(has, np.array(arr)[pos_c], 0.0)

    growth = (1.0 + sp.hurdle) ** (m.years - daily(ev_years))
    hb = daily(ev_hb) * growth
    contributed, lp_rec, gp_rec = daily(ev_c), daily(ev_lp), daily(ev_gp)
    cum_calls, cum_lp = daily(cum_calls_ev), daily(cum_lp_ev)

    # ------------------------------------------------------------- true daily values
    gross = np.zeros(n)
    dbd_carry = np.zeros(n)
    for h, conv in zip(holdings, convs, strict=True):
        stop = n if alive_at_end(h) else h.end
        span_days = slice(h.entry, stop)
        v = h.value[span_days] * conv[span_days]
        gross[span_days] += v
        if spec.carry_type == "deal_by_deal":
            held = m.years[span_days] - m.years[h.entry]
            dbd_carry[span_days] += deal_by_deal_carry(
                v, h.cost * conv[h.entry], held, sp.hurdle, sp.carry
            )
    if spec.carry_type == "whole_fund":
        _, gp_liq = split_whole_fund(gross, hb, contributed, lp_rec, gp_rec, sp.carry)
    else:
        gp_liq = dbd_carry
    lp_net = gross - gp_liq

    # ------------------------------------------------------- reported marks and NAV
    mp = planted.managers
    theta = np.array(spec.manager.theta)
    qe = m.quarter_ends
    reports: list[dict[str, Any]] = []
    marks_rows: list[dict[str, Any]] = []
    truth_q: list[dict[str, Any]] = []
    first_entry = min(h.entry for h in holdings)
    lag_lo, lag_hi = planted.reporting.nav_lag_days
    for qi, q in enumerate(qe):
        q = int(q)
        if q < first_entry or q > last_end or q >= n:
            continue
        active = [
            (h, c)
            for h, c in zip(holdings, convs, strict=True)
            if h.entry <= q and (q < h.end or alive_at_end(h))
        ]
        if not active:
            continue
        as_of = m.close(q)
        known = as_of.normalize() + pd.Timedelta(
            days=int(rng.integers(lag_lo, lag_hi + 1)), hours=14
        )
        total_marks = 0.0
        for h, conv in active:
            lags = [int(qe[qi - j]) if qi - j >= 0 else -1 for j in range(3)]
            local_cost = h.cost
            vals = np.array([h.value[d] if d >= h.entry else local_cost for d in lags])
            vals = np.where(np.array(lags) < 0, local_cost, vals)
            if spec.strategy == S.VENTURE and h.venture_post is not None:
                post = h.venture_post[q]
                if np.isnan(post):  # no round known yet: held at cost
                    post = h.cost / h.ownership * planted.venture.preference_overstatement
                mark_local = h.ownership * post * np.exp(spec.manager.bias)
                if h.value[q] < planted.venture.markdown_trigger * h.ownership * post / (
                    planted.venture.preference_overstatement
                ):
                    mark_local *= 0.5
            elif vals[0] <= 0:
                mark_local = 0.0
            else:
                logv = np.log(np.maximum(vals, 1e-9))
                mark_local = float(
                    np.exp(
                        theta @ logv + spec.manager.bias + mp.mark_noise_sd * rng.standard_normal()
                    )
                )
            mark = mark_local * conv[q]
            total_marks += mark
            marks_rows.append(
                {
                    "fund_id": spec.fund_id,
                    "company_id": h.company_id,
                    "mark": mark,
                    "cost": h.cost * conv[h.entry],
                    "ownership_share": h.ownership,
                    "instrument": h.instrument,
                    "status": "active",
                    "currency": spec.currency,
                    "as_of": as_of,
                    "known_at": known,
                    "source": "synth",
                    "_true_value": h.value[q] * conv[q],
                }
            )
        if spec.carry_type == "whole_fund":
            _, gp_rep = split_whole_fund(
                total_marks, hb[q], contributed[q], lp_rec[q], gp_rec[q], sp.carry
            )
            gp_rep_f = float(gp_rep)
        else:
            gp_rep_f = float(
                sum(
                    deal_by_deal_carry(
                        r["mark"],
                        r["cost"],
                        m.years[q] - m.years[holding_by_id[r["company_id"]][0].entry],
                        sp.hurdle,
                        sp.carry,
                    )
                    for r in marks_rows
                    if r["as_of"] == as_of
                )
            )
        nav = total_marks - gp_rep_f
        reports.append(
            {
                "fund_id": spec.fund_id,
                "nav": nav,
                "nav_type": "annual_audited" if m.days[q].month == 12 else "quarterly_unaudited",
                "currency": spec.currency,
                "total_commitments": spec.commitments,
                "paid_in_total": cum_calls[q],
                "distributed_total": cum_lp[q],
                "unfunded_total": max(spec.commitments - cum_calls[q], 0.0),
                "subscription_line_balance": 0.0,
                "nav_facility_balance": 0.0,
                "as_of": as_of,
                "known_at": known,
                "source": "synth",
                "_day": q,
            }
        )
        truth_q.append(
            {
                "fund_id": spec.fund_id,
                "as_of": as_of,
                "day": q,
                "true_gross": gross[q],
                "true_lp_net": lp_net[q],
                "reported_nav": nav,
                "cum_calls": cum_calls[q],
                "cum_lp_dist": cum_lp[q],
            }
        )

    return FundSim(
        spec=spec,
        first_close=first_close,
        ip_end=ip_end,
        horizon_true=horizon_true,
        holdings=holdings,
        conv=convs,
        terms=terms,
        flows=flows,
        gross=gross,
        lp_net=lp_net,
        cum_calls=cum_calls,
        cum_lp_dist=cum_lp,
        reports=reports,
        holding_marks=marks_rows,
        carry_paid=carry_paid,
        truth_quarters=truth_q,
    )
