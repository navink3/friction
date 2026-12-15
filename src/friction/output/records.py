"""Assemble the output record for each stake: fair value, price, discounts,
attribution, tier and status. Attribution always sums exactly to the change in fair value
since the last report; what the named drivers do not explain is the residual."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd

from friction.contract import ValuationRecord
from friction.contract.enums import AttributionComponent as A
from friction.contract.enums import DataTier, Status
from friction.controls.breakers import status as breaker_status
from friction.layer1.holdings.common import conv
from friction.store import Snapshot


def attribution(
    fv_now: float,
    nav_local: float,
    fx_nav: float,
    fx_now: float,
    flows: float,
    fees: float,
    comps: dict[str, float],
) -> tuple[float, dict[A, float], dict[str, float]]:
    """(fv at the last report, components, filter signals). All amounts in reporting ccy.

    nav_local: stake's last reported NAV (fund currency); flows, fees: since that date, in
    fund currency; comps: Layer 1 log components (market, catch_up, holdings)."""
    fv_prev = nav_local * fx_nav
    fx_part = nav_local * (fx_now - fx_nav)
    base = nav_local * fx_now
    l_mkt = comps.get("market", 0.0) + comps.get("catch_up", 0.0)
    l_hold = comps.get("holdings", 0.0)
    public = base * (np.exp(l_mkt) - 1.0)
    holdings = base * np.exp(l_mkt) * (np.exp(l_hold) - 1.0)
    out = {
        A.CASH_FLOWS: flows * fx_now,
        A.PUBLIC_MARKETS: float(public),
        A.HOLDINGS_NEWS: float(holdings),
        A.FX: float(fx_part),
        A.FEES_CARRY: -fees * fx_now,
    }
    out[A.RESIDUAL] = float(fv_now - fv_prev - sum(out.values()))
    return fv_prev, out, {k: float(v) for k, v in comps.items()}


def build(
    snap: Snapshot,
    stake_id: str,
    stake: dict[Any, Any],
    quote: dict[Any, Any],
    rollforward: dict[Any, Any],
    comps: dict[str, float],
    context: dict[str, Any],
    model_version: str,
    spec_hash: str,
) -> ValuationRecord:
    """One record. `stake`: a row of layer1.stake_values; `quote`: a row of Layer2.quote;
    `rollforward`: the fund's B1 roll-forward row (nav_as_of, calls, distributions, fees);
    `context`: tier, staleness_days, proxy move and vol, median band width, flags."""
    fx_now = float(stake["fx"])
    share = float(stake["share"])
    fv = float(stake["point"])
    p10, p90 = float(stake["p10"]), float(stake["p90"])
    nav_at = stake.get("nav_as_of")
    has_nav = (
        nav_at is not None and pd.notna(nav_at) and np.isfinite(stake.get("nav_reported", np.nan))
    )
    fund_ccy, ccy = str(stake["fund_currency"]), str(stake["currency"])
    if has_nav:
        nav_local = float(stake["nav_reported"]) / fx_now
        fx_nav = conv(snap, fund_ccy, ccy, pd.Timestamp(cast(Any, nav_at)))
        flows = share * float(rollforward["calls"] - rollforward["distributions"])
        fees = share * float(rollforward["fees_accrued"])
        fv_prev, comp, signals = attribution(fv, nav_local, fx_nav, fx_now, flows, fees, comps)
        since = pd.Timestamp(cast(Any, nav_at))
    else:  # Tier 3: no report to measure from; the whole value is residual against zero
        flows = fees = 0.0
        fv_prev, since = 0.0, snap.at
        comp = {c: 0.0 for c in A}
        comp[A.RESIDUAL] = fv
        signals = {}
    mid, bid, ask = float(quote["price_mid"]), float(quote["price_bid"]), float(quote["price_ask"])
    tier = int(context["tier"])
    breaker = breaker_status(
        float(context.get("staleness_days", np.nan)),
        float(context.get("proxy_move", np.nan)),
        float(context.get("proxy_quarterly_vol", np.nan)),
        (p90 - p10) / fv if fv > 0 else np.nan,
        float(context.get("median_band_width", np.nan)),
        tier,
        quote.get("required_return_source") == "fallback",
    )
    rec: dict[str, Any] = {
        "stake_id": stake_id,
        "fund_id": str(stake["fund_id"]),
        "valued_at": snap.at,
        "currency": ccy,
        "model_version": model_version,
        "spec_hash": spec_hash,
        "nav_rollforward": (nav_local * fx_now + (flows - fees) * fx_now) if has_nav else None,
        "fv_point": fv,
        "fv_p10": min(p10, fv),
        "fv_p90": max(p90, fv),
        "required_return": float(quote["required_return"]),
        "price_bid": bid,
        "price_mid": mid,
        "price_ask": ask,
        "price_bid_pct_fv": 100 * bid / fv,
        "price_mid_pct_fv": 100 * mid / fv,
        "price_ask_pct_fv": 100 * ask / fv,
        "discount_fv": 100 * (1 - mid / fv),
        "unfunded": max(float(stake.get("unfunded", 0.0) or 0.0), 0.0),
        "attribution": {
            "since": since,
            "fv_previous": fv_prev,
            "components": comp,
            "filter_signals": signals,
        },
        "data_tier": DataTier(tier),
        "tier_mix": context.get("tier_mix", {}),
        "staleness_days": max(float(context.get("staleness_days", 0.0) or 0.0), 0.0),
        "status": breaker.status if breaker.status else Status.TRADEABLE,
        "flags": tuple(context.get("flags", ())) + tuple(breaker.reasons),
    }
    if has_nav:
        nav_rep = float(stake["nav_reported"])
        calls_rep = share * float(rollforward["calls"]) * fx_now
        dists_rep = share * float(rollforward["distributions"]) * fx_now
        disc = 100 * (1 - (mid - calls_rep + dists_rep) / nav_rep) if nav_rep > 0 else 0.0
        rec.update(
            {
                "nav_reported": {
                    "amount": nav_rep,
                    "as_of": pd.Timestamp(cast(Any, nav_at)),
                    "known_at": pd.Timestamp(cast(Any, stake["nav_known_at"])),
                },
                "reference_nav_date": pd.Timestamp(cast(Any, nav_at)),
                "calls_since_reference": calls_rep,
                "distributions_since_reference": dists_rep,
                "discount_reported": disc,
                "discount_split": {
                    "asset_value_change": disc - 100 * (fv - mid) / nav_rep,
                    "liquidity": 100 * (fv - mid) / nav_rep,
                },
            }
        )
    else:
        rec.update(
            {
                "nav_reported": None,
                "reference_nav_date": None,
                "discount_reported": None,
                "discount_split": None,
            }
        )
    return ValuationRecord(**rec)
