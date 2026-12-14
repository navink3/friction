"""Training labels for the required return.

Primary label: the return each buyer implicitly required, found by inverting the price
equation through the model's own cash-flow projection. Secondary label: price over Layer 1
fair value on the trade date. Never price over reported NAV: part of that headline
discount is only the NAV being stale.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd

from pe_model import config
from pe_model.backtest.harness import walk_forward
from pe_model.backtest.interface import POINT, FundValuer
from pe_model.layer2.features import market_features, stake_features
from pe_model.layer2.pacing import Pacing, fit_pacing
from pe_model.layer2.solver import implied_return
from pe_model.store import PointInTimeStore

END_OF_TIME = pd.Timestamp("2200-01-01", tz="UTC")


def cash_price(trade: dict[Any, Any], flows: pd.DataFrame, share: float) -> float:
    """The closing adjustment: % of reference NAV, plus calls and less
    distributions since the reference date (stake's share of the fund's flows)."""
    since = flows[
        (flows["fund_id"] == trade["fund_id"])
        & (flows["as_of"] > trade["reference_nav_date"])
        & (flows["as_of"] <= trade["as_of"])
    ]
    calls = float(since.loc[since["flow_type"] == "capital_call", "amount"].sum())
    dists = float(since.loc[since["flow_type"] == "distribution", "amount"].sum())
    return float(trade["price_pct_nav"]) * float(trade["reference_nav"]) + share * (calls - dists)


def trade_labels(
    store: PointInTimeStore, layer1: FundValuer, require_nav: bool = True
) -> pd.DataFrame:
    """One row per trade with a usable price: labels, features, and when it became known.

    With `require_nav` (the pipeline's setting), only trades in funds with a reported NAV
    known at the trade are labelled. Without one, Layer 1 values the fund from its cohort
    (Tier 3, never tradeable), and a required return implied from that value is mostly the
    cohort's error: on the large synthetic profile those 16% of trades had a mean fair-value
    error of 60% against 15% for the rest (D-23). Tests that value funds at their planted
    truth turn it off, since the reason does not apply to them.
    """
    all_known = store.as_known(END_OF_TIME)
    trades = all_known.latest("secondary_trades")
    trades = trades[trades["reference_nav"].notna() & (trades["deal_type"] != "portfolio")]
    if require_nav:
        first_nav = all_known.latest("fund_nav").groupby("fund_id")["known_at"].min()
        trades = trades[trades["as_of"] >= trades["fund_id"].map(first_nav)]
    if trades.empty:
        return pd.DataFrame()
    events = pd.DataFrame({"fund_id": trades["fund_id"], "as_of": trades["as_of"], "truth": np.nan})
    fv = walk_forward(layer1, store, events, allow_test=True)
    fv = fv.drop_duplicates(subset=["fund_id", "as_of"]).set_index(["fund_id", "as_of"])
    fvd: dict[Any, dict[Any, Any]] = fv.to_dict("index")
    defaults = config.load("layer2")["pacing"]["defaults"]
    stakes = all_known.latest("stakes").set_index("stake_id")
    funds = all_known.latest("funds").set_index("fund_id")
    commitment: dict[Any, Any] = stakes["commitment"].to_dict()
    fund_size: dict[Any, Any] = funds["fund_size"].to_dict()
    fund_strategy: dict[Any, Any] = funds["strategy"].to_dict()
    rows = []
    pacing_cache: dict[tuple[str, pd.Timestamp], Pacing] = {}
    for at, group in trades.groupby("as_of"):
        snap = store.as_known(pd.Timestamp(cast(Any, at)))
        flows = snap.table("fund_cashflows")
        market = market_features(snap)
        for t in group.to_dict("records"):
            fid = str(t["fund_id"])
            key = (fid, pd.Timestamp(cast(Any, at)))
            if key not in fvd or not np.isfinite(fvd[key][POINT]):
                continue
            sid = t.get("stake_id")
            size = fund_size.get(fid)
            if sid in commitment and size and size > 0:
                share = float(commitment[sid]) / float(size)
            else:
                continue
            strategy = str(fund_strategy[fid])
            year = pd.Timestamp(cast(Any, at)).normalize().replace(month=1, day=1)
            pkey = (strategy, year)
            if pkey not in pacing_cache:  # refit pacing once a year on what was known
                pacing_cache[pkey] = fit_pacing(snap, strategy, defaults)
            pace = pacing_cache[pkey]
            stake_fv = share * float(fvd[key][POINT])
            p10, p90 = fvd[key].get("p10"), fvd[key].get("p90")
            log_sd = (
                float(np.log(p90 / p10)) / (2 * 1.2815515655446004)
                if pd.notna(p10) and pd.notna(p90) and p10 > 0 and p90 > 0
                else np.nan
            )
            unfunded = float(t["unfunded"]) if pd.notna(t.get("unfunded")) else np.nan
            if not np.isfinite(unfunded):
                nav = snap.latest("fund_nav")
                last = nav[nav["fund_id"] == fid].sort_values("as_of")
                unfunded = share * float(last["unfunded_total"].iloc[-1]) if len(last) else 0.0
            paid = cash_price(t, flows, share)
            feats = stake_features(snap, fid, stake_fv, unfunded, log_sd, pace.life, market)
            dist, calls = pace.project(stake_fv, unfunded, float(feats["age"] or 0.0))
            rows.append(
                {
                    "trade_id": t["trade_id"],
                    "fund_id": fid,
                    "as_of": at,
                    "known_at": t["known_at"],
                    "price": paid,
                    "fv": stake_fv,
                    "unfunded": unfunded,
                    "implied_return": implied_return(dist, calls, paid),
                    "price_over_fv": paid / stake_fv if stake_fv > 0 else np.nan,
                    **feats,
                }
            )
    out = pd.DataFrame(rows)
    return out[np.isfinite(out["implied_return"])].reset_index(drop=True) if len(out) else out


def listed_labels(
    store: PointInTimeStore,
    growth: dict[str, float],
    duration_years: float,
    until: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Month-end observations from listed private-equity vehicles (listed funds
    as training data): implied return = strategy growth + annualised discount over an
    assumed duration. A related market, not the same one: pooled with its own effect, never
    used to price an LP stake directly, and models are validated on LP trades only."""
    from pe_model.layer2.features import market_features

    snap_all = store.as_known(until or END_OF_TIME)
    vehicles = snap_all.latest("listed_vehicles").set_index("instrument_id")
    if vehicles.empty:
        return pd.DataFrame()
    prices = {i: snap_all.series(str(i), "price") for i in vehicles.index}
    first = min(p.index.min() for p in prices.values() if len(p))
    last = max(p.index.max() for p in prices.values() if len(p))
    rows = []
    for month_end in pd.date_range(first, last, freq="ME"):
        at = month_end.normalize() + pd.Timedelta(hours=23)
        snap = store.as_known(at)
        navs = snap.latest("listed_vehicle_navs")
        if navs.empty:
            continue
        market = market_features(snap)
        navs = navs.sort_values("as_of").groupby("instrument_id").tail(1)
        for _, n in navs.iterrows():
            iid = n["instrument_id"]
            px = snap.series(str(iid), "price")
            strategy = str(vehicles.at[iid, "primary_strategy"])
            if px.empty or n["nav_per_share"] <= 0 or strategy not in growth:
                continue
            ratio = float(px.iloc[-1]) / float(n["nav_per_share"])
            rows.append(
                {
                    "as_of": at,
                    "known_at": at,
                    "strategy": strategy,
                    "vintage": np.nan,
                    "implied_return": growth[strategy] - np.log(ratio) / duration_years,
                    "staleness_days": float((at - pd.Timestamp(n["as_of"])).days),
                    "listed": 1.0,
                    **market,
                }
            )
    return pd.DataFrame(rows)
