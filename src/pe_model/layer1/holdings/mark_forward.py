"""Mark-forward valuation of each holding.

The manager's last mark keeps its private information; only what the market has changed
since the mark date is updated. One function per strategy, all returning a HoldingValue.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from pe_model import config
from pe_model.layer1.holdings.common import (
    HoldingValue,
    comparable_log_index,
    comparable_vol,
    conv,
    level,
    merton_equity,
    years,
)
from pe_model.store import Snapshot


def _cfg() -> dict[str, Any]:
    cfg: dict[str, Any] = config.load("layer1")["holdings"]
    return cfg


def _index_ratio(snap: Snapshot, set_id: str | None, since: pd.Timestamp) -> float:
    if not set_id:
        return float("nan")
    lv = comparable_log_index(snap, str(set_id), [since, snap.at])
    return float(np.exp(lv[1] - lv[0]))


def _log_var(
    snap: Snapshot, set_id: str | None, idio: float, dt: float, elasticity: float, mark_noise: float
) -> float:
    vol = comparable_vol(snap, str(set_id)) if set_id else float("nan")
    vol = 0.2 if not np.isfinite(vol) else vol
    return float(elasticity**2 * (vol**2 + idio**2) * max(dt, 1 / 52) + mark_noise**2)


def operating(
    snap: Snapshot,
    mark: Mapping[Any, Any],
    company: Mapping[Any, Any],
    fin: pd.DataFrame,
    fund_ccy: str,
    strategy: str,
) -> HoldingValue:
    """Buyout and growth: EV moves with comparables; equity = EV less net debt."""
    cfg = _cfg()
    m_at = pd.Timestamp(mark["as_of"])
    local = str(company.get("currency") or fund_ccy)
    imputed: list[str] = []
    fin = fin.sort_values("as_of")
    nd_now = fin["net_debt"].dropna()
    nd_t = float(nd_now.iloc[-1]) if len(nd_now) else 0.0
    if not len(nd_now):
        imputed.append("net_debt")
    before = fin[fin["as_of"] <= m_at]["net_debt"].dropna()
    nd_m = float(before.iloc[-1]) if len(before) else nd_t
    own = mark.get("ownership_share")
    if own is None or not np.isfinite(own) or own <= 0:
        own = cfg["default_ownership"][strategy]
        imputed.append("ownership_share")
    local_mark = float(mark["mark"]) / conv(snap, local, fund_ccy, m_at)
    ev_mark = local_mark / own + nd_m
    ratio = _index_ratio(snap, company.get("comparable_set_id"), m_at)
    if not np.isfinite(ratio):
        ratio, imputed = 1.0, [*imputed, "comparable_index"]
    ev_t = ev_mark * ratio
    dt = years(m_at, snap.at)
    idio = cfg["idio_vol"][strategy]
    vol = comparable_vol(snap, str(company.get("comparable_set_id") or ""))
    total_vol = float(np.hypot(vol if np.isfinite(vol) else 0.2, idio))
    equity = merton_equity(ev_t, nd_t, total_vol, horizon=max(dt, 1 / 52))
    fx = conv(snap, local, fund_ccy, snap.at)
    value = own * equity * fx
    elasticity = min(ev_t / max(equity, 1e-9), cfg["max_elasticity"])
    return HoldingValue(
        str(mark["fund_id"]),
        str(mark["company_id"]),
        "mark_forward",
        value,
        _log_var(
            snap, company.get("comparable_set_id"), idio, dt, elasticity, cfg["mark_noise_sd"]
        ),
        drivers={
            "comparables": float(np.log(ratio)) * elasticity,
            "fx": float(np.log(fx / conv(snap, local, fund_ccy, m_at))),
            "net_debt_change": (nd_m - nd_t) / max(equity, 1e-9),
        },
        imputed=imputed,
    )


def floating_price(ref: float, coupon_spread: float, market_spread: float, tau: float) -> float:
    """Price per unit principal of a floating-rate bullet loan (continuous approximation)."""
    k = max(ref + market_spread, 1e-6)
    tau = max(tau, 0.0)
    annuity = (1.0 - np.exp(-k * tau)) / k
    return float((ref + coupon_spread) * annuity + np.exp(-k * tau))


def credit(
    snap: Snapshot, pos: Mapping[Any, Any], first_seen: pd.Timestamp, fund_ccy: str, local: str
) -> HoldingValue:
    """Private credit: present value at today's spread for the loan's grade, which is the
    loan's own spread scaled by the move in high-yield spreads since it was first seen."""
    cfg = _cfg()["credit"]
    imputed: list[str] = []
    principal = float(pos["principal"])
    fx = conv(snap, local, fund_ccy, snap.at)
    if bool(pos.get("non_accrual")):
        rec = cfg["recovery"].get(str(pos.get("seniority")), cfg["recovery"]["default"])
        return HoldingValue(
            str(pos["fund_id"]),
            str(pos["company_id"]),
            "mark_forward",
            principal * rec * fx,
            cfg["non_accrual_log_var"],
            drivers={"recovery": rec},
            imputed=["recovery_rate"],
        )
    s0 = float(pos["spread_bps"]) / 1e4
    hy0 = level(snap, cfg["spread_index"], "level", first_seen)
    hy = level(snap, cfg["spread_index"], "level", snap.at)
    s_t = s0 * hy / hy0 if np.isfinite(hy0) and hy0 > 0 and np.isfinite(hy) else s0
    ref_id = f"RATE-{pos.get('reference_rate')}"
    ref = level(snap, ref_id, "level", snap.at)
    if not np.isfinite(ref):
        ref = max(level(snap, "RATE-UST10Y", "level", snap.at) + cfg["ref_rate_offset"], 0.0)
        imputed.append("reference_rate_series")
    tau = years(snap.at, pd.Timestamp(pos["maturity_date"]))
    price = floating_price(ref, s0, s_t, tau)
    log_var = (max(tau, 0.0) * cfg["spread_uncertainty"] * s_t) ** 2 + cfg["base_log_var"]
    return HoldingValue(
        str(pos["fund_id"]),
        str(pos["company_id"]),
        "mark_forward",
        principal * price * fx,
        log_var,
        drivers={"spread_change": float((s0 - s_t) * max(tau, 0.0))},
        imputed=imputed,
    )


def _pv(cash: np.ndarray, tau: np.ndarray, rate: float) -> float:
    keep = tau > 0
    return float(np.sum(cash[keep] * np.exp(-rate * tau[keep])))


def infrastructure(
    snap: Snapshot,
    mark: Mapping[Any, Any],
    proj_now: pd.DataFrame,
    proj_at_mark: pd.DataFrame,
    fund_ccy: str,
    local: str,
    fallback_premium: float,
) -> HoldingValue:
    """Discounted projected cash flows at today's rate plus the premium implied by the
    manager's last mark (or a pooled premium when the mark cannot be inverted)."""
    cfg = _cfg()["infrastructure"]
    m_at = pd.Timestamp(mark["as_of"])
    imputed: list[str] = []
    own = mark.get("ownership_share")
    local_mark = float(mark["mark"]) / conv(snap, local, fund_ccy, m_at)
    y_m = level(snap, cfg["rate_series"], "level", m_at)
    y_t = level(snap, cfg["rate_series"], "level", snap.at)

    def flows(proj: pd.DataFrame, at: pd.Timestamp) -> tuple[np.ndarray, np.ndarray]:
        tau = ((proj["period_end"] - at).dt.total_seconds() / 86400 / 365.25).to_numpy()
        return proj["cash_flow"].to_numpy(dtype=float), tau

    premium = fallback_premium
    if own is not None and np.isfinite(own) and own > 0 and len(proj_at_mark):
        c, t = flows(proj_at_mark, m_at)
        f = lambda p: own * _pv(c, t, y_m + p) - local_mark  # noqa: E731
        try:
            premium = float(brentq(f, -0.04, 0.40))
        except ValueError:
            imputed.append("implied_premium")
    else:
        imputed.append("implied_premium")
        own = own if own is not None and np.isfinite(own) and own > 0 else None
    c, t = flows(proj_now, snap.at)
    pv_now = _pv(c, t, y_t + premium)
    if own is None:
        c_m, t_m = flows(proj_at_mark if len(proj_at_mark) else proj_now, m_at)
        pv_m = _pv(c_m, t_m, y_m + premium)
        value_local = local_mark * pv_now / pv_m if pv_m > 0 else local_mark
    else:
        value_local = own * pv_now
    duration = float(
        np.sum(c[t > 0] * t[t > 0] * np.exp(-(y_t + premium) * t[t > 0])) / max(pv_now, 1e-9)
    )
    dt = years(m_at, snap.at)
    log_var = (duration * cfg["rate_uncertainty"]) ** 2 + cfg["idio_vol"] ** 2 * max(dt, 1 / 52)
    fx = conv(snap, local, fund_ccy, snap.at)
    return HoldingValue(
        str(mark["fund_id"]),
        str(mark["company_id"]),
        "mark_forward",
        value_local * fx,
        log_var,
        drivers={"rates": float(-duration * (y_t - y_m)), "premium": premium},
        imputed=imputed,
    )


def real_estate(
    snap: Snapshot,
    mark: Mapping[Any, Any],
    asset: Mapping[Any, Any],
    company: Mapping[Any, Any],
    fund_ccy: str,
) -> HoldingValue:
    """Gross value moves with unlevered listed REITs; equity = value less the mortgage."""
    cfg = _cfg()
    m_at = pd.Timestamp(mark["as_of"])
    local = str(company.get("currency") or fund_ccy)
    imputed: list[str] = []
    own = mark.get("ownership_share")
    if own is None or not np.isfinite(own) or own <= 0:
        own, imputed = cfg["default_ownership"]["real_estate"], ["ownership_share"]
    debt = float(asset.get("mortgage_balance") or 0.0)
    local_mark = float(mark["mark"]) / conv(snap, local, fund_ccy, m_at)
    gav_m = local_mark / own + debt
    ratio = _index_ratio(snap, company.get("comparable_set_id"), m_at)
    if not np.isfinite(ratio):
        ratio, imputed = 1.0, [*imputed, "comparable_index"]
    gav_t = gav_m * ratio
    dt = years(m_at, snap.at)
    idio = cfg["idio_vol"]["real_estate"]
    vol = comparable_vol(snap, str(company.get("comparable_set_id") or ""))
    total_vol = float(np.hypot(vol if np.isfinite(vol) else 0.15, idio))
    equity = merton_equity(gav_t, debt, total_vol, horizon=max(dt, 1 / 52))
    fx = conv(snap, local, fund_ccy, snap.at)
    elasticity = min(gav_t / max(equity, 1e-9), cfg["max_elasticity"])
    return HoldingValue(
        str(mark["fund_id"]),
        str(mark["company_id"]),
        "mark_forward",
        own * equity * fx,
        _log_var(
            snap, company.get("comparable_set_id"), idio, dt, elasticity, cfg["mark_noise_sd"]
        ),
        drivers={"reits": float(np.log(ratio)) * elasticity},
        imputed=imputed,
    )


def venture(
    snap: Snapshot,
    mark: Mapping[Any, Any],
    last_round: Mapping[Any, Any] | None,
    company: Mapping[Any, Any],
    fund_ccy: str,
    haircut: float,
) -> HoldingValue:
    """Last-round value marked forward by the early-stage index, times a learned haircut
    for preferences and failure (headline rounds overstate common equity)."""
    cfg = _cfg()
    local = str(company.get("currency") or fund_ccy)
    imputed: list[str] = []
    own = mark.get("ownership_share")
    if last_round is None or own is None or not np.isfinite(own):
        base_at = pd.Timestamp(mark["as_of"])
        base = float(mark["mark"]) / conv(snap, local, fund_ccy, base_at)
        imputed.append("last_round" if last_round is None else "ownership_share")
    else:
        base_at = pd.Timestamp(last_round["as_of"])
        base = float(own) * float(last_round["post_money"])
    ratio = _index_ratio(snap, company.get("comparable_set_id"), base_at)
    if not np.isfinite(ratio):
        ratio, imputed = 1.0, [*imputed, "comparable_index"]
    fx = conv(snap, local, fund_ccy, snap.at)
    dt = years(base_at, snap.at)
    return HoldingValue(
        str(mark["fund_id"]),
        str(mark["company_id"]),
        "mark_forward",
        haircut * base * ratio * fx,
        _log_var(
            snap,
            company.get("comparable_set_id"),
            cfg["idio_vol"]["venture"],
            dt,
            1.0,
            cfg["mark_noise_sd"],
        ),
        drivers={"early_stage_index": float(np.log(ratio)), "haircut": float(np.log(haircut))},
        imputed=imputed,
    )
