"""Build a synthetic dataset: contract tables (what the model may see) and truth (what it
must recover). Deterministic in (profile, seed).

Each component draws from its own named random stream, so adding a component or a fund
does not change the draws of the others.
"""

from __future__ import annotations

import hashlib
import json
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pe_model.contract import coerce, validate
from pe_model.contract.tables import TABLES
from pe_model.synth.assets import Holding
from pe_model.synth.config import SynthConfig, load_config
from pe_model.synth.funds import FundSim, FundSpec, Manager, simulate_fund
from pe_model.synth.listed import simulate_listed
from pe_model.synth.markets import Markets, simulate_markets
from pe_model.synth.params import STRATEGIES, Planted
from pe_model.synth.trades import Stake, simulate_trades

GEOGRAPHY = {"USD": "North America", "EUR": "Europe", "GBP": "United Kingdom"}
EXIT_TYPES = {
    "default": "write_off",
    "failure": "write_off",
    "maturity": "repayment",
    "prepayment": "repayment",
    "horizon": "asset_sale",
}
DETAIL_TABLES = {
    "buyout": "company_financials",
    "growth": "company_financials",
    "venture": "venture_rounds",
    "private_credit": "credit_positions",
    "infrastructure": "infra_cashflows",
    "real_estate": "real_estate_assets",
}


@dataclass
class SynthData:
    tables: dict[str, pd.DataFrame]
    truth: dict[str, pd.DataFrame]
    planted: dict[str, Any]
    config: SynthConfig
    seed: int


class Streams:
    def __init__(self, seed: int) -> None:
        self.seed = seed

    def __call__(self, name: str) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence([self.seed, zlib.crc32(name.encode())]))


def _strip_private(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    return df[[c for c in df.columns if not c.startswith("_")]] if len(df) else df


def _choice(rng: np.random.Generator, weights: dict[Any, float]) -> Any:
    keys = list(weights)
    p = np.array([weights[k] for k in keys], dtype=float)
    return keys[int(rng.choice(len(keys), p=p / p.sum()))]


# ------------------------------------------------------------------------- generate


def generate(cfg: SynthConfig, seed: int, planted: Planted | None = None) -> SynthData:
    P = planted or Planted()
    rs = Streams(seed)
    m = simulate_markets(cfg, P, rs("markets"))
    managers = _managers(cfg, P, rs("managers"))
    specs = _fund_specs(cfg, managers, rs("specs"))
    funds = [
        f
        for f in (
            simulate_fund(s, m, P, rs(f"fund/{s.fund_id}"), cfg.foreign_holding_share)
            for s in specs
        )
        if f is not None
    ]
    stakes = _stakes(cfg, funds, rs("stakes"))
    tiers, look_through = _tiers(cfg, funds, rs("tiers"))
    trade_rows, trade_truth = simulate_trades(funds, stakes, m, P, rs("trades"))
    instruments_lv, vehicles, lv_prices, lv_navs = simulate_listed(
        funds, cfg.n_listed_vehicles, m, P, rs("listed")
    )

    raw = _contract_rows(
        cfg,
        m,
        managers,
        funds,
        stakes,
        tiers,
        look_through,
        trade_rows,
        instruments_lv,
        vehicles,
        lv_prices,
        lv_navs,
        rs("private_deals"),
    )
    raw, missing = _blank_fields(cfg, raw, rs("missing"))
    tables = {name: validate(name, coerce(name, df)) for name, df in raw.items()}
    truth = _truth(
        m, managers, funds, stakes, tiers, look_through, trade_truth, lv_prices, vehicles, missing
    )
    return SynthData(tables=tables, truth=truth, planted=P.to_dict(), config=cfg, seed=seed)


def _managers(cfg: SynthConfig, P: Planted, rng: np.random.Generator) -> list[Manager]:
    mp = P.managers
    strategies = list(cfg.strategy_weights)
    counts = {s: 1 for s in strategies}
    for _ in range(max(cfg.n_managers - len(strategies), 0)):
        counts[_choice(rng, cfg.strategy_weights)] += 1
    out = []
    i = 0
    for s in strategies:
        for _ in range(counts[s]):
            i += 1
            lo, hi = mp.credit_theta0_range if s == "private_credit" else mp.theta0_range
            t0 = rng.uniform(lo, hi)
            t1 = (1 - t0) * rng.uniform(*mp.theta1_share_range)
            mean = mp.venture_bias_mean if s == "venture" else mp.bias_mean
            out.append(
                Manager(f"M{i:03d}", s, (t0, t1, 1 - t0 - t1), float(rng.normal(mean, mp.bias_sd)))
            )
    return out


def _fund_specs(
    cfg: SynthConfig, managers: list[Manager], rng: np.random.Generator
) -> list[FundSpec]:
    specs = []
    strategies = list(cfg.strategy_weights)
    for i in range(cfg.n_funds):
        # Every strategy appears at least once; the rest follow the weights.
        strategy = strategies[i] if i < len(strategies) else _choice(rng, cfg.strategy_weights)
        pool = [mg for mg in managers if mg.strategy == strategy]
        manager = pool[int(rng.integers(len(pool)))]
        size = STRATEGIES[strategy].size_median * float(np.exp(rng.normal(0, 0.4)))
        carry_type = (
            "deal_by_deal" if strategy == "buyout" and rng.random() < 0.25 else "whole_fund"
        )
        specs.append(
            FundSpec(
                fund_id=f"F{i + 1:04d}",
                manager=manager,
                strategy=strategy,
                vintage=int(rng.integers(cfg.start_year, cfg.end_year - 1)),
                currency=_choice(rng, cfg.currency_weights),
                commitments=size,
                carry_type=carry_type,
                sector_pool=cfg.sectors,
            )
        )
    return specs


def _stakes(
    cfg: SynthConfig, funds: list[FundSim], rng: np.random.Generator
) -> dict[str, list[Stake]]:
    out: dict[str, list[Stake]] = {}
    for f in funds:
        k = int(rng.integers(cfg.stakes_per_fund[0], cfg.stakes_per_fund[1] + 1))
        rows = []
        for j in range(k):
            ccy = f.spec.currency
            if rng.random() < cfg.foreign_reporting_share:
                ccy = str(rng.choice([c for c in cfg.currency_weights if c != f.spec.currency]))
            rows.append(
                Stake(
                    f"S{f.fund_id[1:]}-{j + 1}",
                    f.fund_id,
                    float(rng.uniform(*cfg.stake_share_range)),
                    ccy,
                )
            )
        out[f.fund_id] = rows
    return out


def _tiers(
    cfg: SynthConfig, funds: list[FundSim], rng: np.random.Generator
) -> tuple[dict[str, int], dict[str, set[str]]]:
    """Tiers are assigned within each strategy, so every strategy has a Tier 1 fund."""
    tiers: dict[str, int] = {}
    look: dict[str, set[str]] = {}
    shares = np.array([cfg.tier_shares[t] for t in (1, 2, 3)], dtype=float)
    shares = np.cumsum(shares) / shares.sum()
    by_strategy: dict[str, list[FundSim]] = {}
    for f in funds:
        by_strategy.setdefault(f.strategy, []).append(f)
    assigned: list[tuple[FundSim, int]] = []
    for group in by_strategy.values():
        order = rng.permutation(len(group))
        cuts = np.maximum(np.round(shares * len(group)).astype(int), [1, 0, 0])
        for rank, idx in enumerate(order):
            tier = 1 if rank < cuts[0] else (2 if rank < cuts[1] else 3)
            assigned.append((group[int(idx)], tier))
    for f, tier in assigned:
        tiers[f.fund_id] = tier
        if tier == 1:
            share = rng.uniform(*cfg.look_through_range)
            ids = [h.company_id for h in f.holdings]
            keep = rng.random(len(ids)) < share
            if not keep.any():
                keep[0] = True
            look[f.fund_id] = {c for c, k in zip(ids, keep, strict=True) if k}
        else:
            look[f.fund_id] = set()
    return tiers, look


# --------------------------------------------------------------------- contract rows


def _contract_rows(
    cfg: SynthConfig,
    m: Markets,
    managers: list[Manager],
    funds: list[FundSim],
    stakes: dict[str, list[Stake]],
    tiers: dict[str, int],
    look: dict[str, set[str]],
    trade_rows: list[dict[str, Any]],
    instruments_lv: list[dict[str, Any]],
    vehicles: list[dict[str, Any]],
    lv_prices: list[dict[str, Any]],
    lv_navs: list[dict[str, Any]],
    rng: np.random.Generator,
) -> dict[str, pd.DataFrame]:
    t0 = m.close(0)
    rows: dict[str, list[dict[str, Any]]] = {name: [] for name in TABLES}

    for mg in managers:
        rows["managers"].append(
            {
                "manager_id": mg.manager_id,
                "name": f"Manager {mg.manager_id}",
                "hq_geography": "North America",
                "as_of": t0,
                "known_at": t0,
                "source": "synth",
            }
        )
    for f in funds:
        sp = STRATEGIES[f.strategy]
        closed = m.close(f.first_close)
        tier = tiers[f.fund_id]
        rows["funds"].append(
            {
                "fund_id": f.fund_id,
                "manager_id": f.spec.manager.manager_id,
                "name": f"Synthetic {f.strategy} fund {f.fund_id}",
                "strategy": f.strategy,
                "vintage_year": f.spec.vintage,
                "geography": GEOGRAPHY[f.spec.currency],
                "currency": f.spec.currency,
                "fund_size": f.spec.commitments,
                "first_close": closed,
                "final_close": closed + pd.Timedelta(days=365),
                "investment_period_years": sp.investment_period,
                "term_years": sp.term,
                "extension_years": sp.extension,
                "as_of": closed,
                "known_at": closed,
                "source": "synth",
            }
        )
        for s in stakes[f.fund_id]:
            rows["stakes"].append(
                {
                    "stake_id": s.stake_id,
                    "fund_id": f.fund_id,
                    "commitment": s.share * f.spec.commitments,
                    "reporting_currency": s.reporting_currency,
                    "currency": f.spec.currency,
                    "as_of": closed,
                    "known_at": closed,
                    "source": "synth",
                }
            )
        if tier == 3:
            continue
        rows["fund_terms"].append(
            {
                "fund_id": f.fund_id,
                **f.terms,
                "as_of": closed,
                "known_at": closed,
                "source": "synth",
            }
        )
        rows["fund_nav"].extend(f.reports)
        for fl in f.flows:
            row = dict(fl)
            if tier == 2:
                row["company_id"] = None
            rows["fund_cashflows"].append(row)
        for r in f.reports:
            q = r["_day"]
            for s in stakes[f.fund_id]:
                rows["stake_accounts"].append(
                    {
                        "stake_id": s.stake_id,
                        "commitment": s.share * f.spec.commitments,
                        "paid_in": s.share * f.cum_calls[q],
                        "distributed": s.share * f.cum_lp_dist[q],
                        "unfunded": s.share * f.unfunded[q],
                        "nav": s.share * r["nav"],
                        "currency": f.spec.currency,
                        "as_of": r["as_of"],
                        "known_at": r["known_at"],
                        "source": "synth",
                    }
                )
        if tier != 1:
            continue
        rows["holdings"].extend(f.holding_marks)
        for h, conv in zip(f.holdings, f.conv, strict=True):
            rows["companies"].append(_company_row(h, t0))
            if h.end < m.n - 1 or h.exit_type != "horizon":
                if not (h.end >= m.n - 1 and h.exit_type == "horizon"):
                    rows["realisations"].append(_realisation_row(f, h, conv, m, rng))
            if h.company_id not in look[f.fund_id]:
                continue
            if h.entry_row is not None:
                rows["holding_entries"].append({"fund_id": f.fund_id, **h.entry_row})
            table = DETAIL_TABLES[f.strategy]
            for r in h.rows.get(table, []):
                if table == "company_financials" and rng.random() < cfg.missing_quarter_rate:
                    continue
                row = dict(r)
                if table == "credit_positions":
                    row["fund_id"] = f.fund_id
                rows[table].append(row)
        _private_deal_rows(f, rows["private_deals"], m, rng)

    rows["secondary_trades"] = trade_rows
    rows["instruments"], rows["comparable_members"], market = _market_rows(cfg, m)
    rows["instruments"] += instruments_lv
    rows["listed_vehicles"] = vehicles
    rows["listed_vehicle_navs"] = lv_navs
    rows["listed_company_fundamentals"] = [
        {str(k): v for k, v in r.items()} for r in m.listed_fundamentals.to_dict("records")
    ]
    lv_frames = [
        _series_frame(m, p["instrument_id"], "price", p["price"], "ccy", "USD") for p in lv_prices
    ]
    frames = {name: _strip_private(r) for name, r in rows.items()}
    frames["market_series"] = pd.concat([market, *lv_frames], ignore_index=True)
    return frames


def _company_row(h: Holding, t0: pd.Timestamp) -> dict[str, Any]:
    if h.strategy == "real_estate":
        cs = "CS-REIT"
    elif h.strategy == "infrastructure":
        cs = "CS-INFRA"
    elif h.strategy == "venture":
        cs = "CS-VC"
    elif h.strategy == "private_credit":
        cs = None
    else:
        cs = f"CS-{h.sector}"
    return {
        "company_id": h.company_id,
        "name": f"Company {h.company_id}",
        "sector": h.sector,
        "geography": GEOGRAPHY.get(h.currency, "Other"),
        "currency": h.currency,
        "comparable_set_id": cs,
        "as_of": t0,
        "known_at": t0,
        "source": "synth",
    }


def _realisation_row(
    f: FundSim, h: Holding, conv: np.ndarray, m: Markets, rng: np.random.Generator
) -> dict[str, Any]:
    kind = EXIT_TYPES.get(h.exit_type)
    if kind is None:
        kind = str(rng.choice(["trade_sale", "secondary_buyout", "ipo"]))
    as_of = m.close(h.end)
    return {
        "fund_id": f.fund_id,
        "company_id": h.company_id,
        "proceeds": h.proceeds * conv[h.end],
        "share_sold": 1.0,
        "exit_type": kind,
        "currency": f.spec.currency,
        "as_of": as_of,
        "known_at": as_of + pd.Timedelta(days=1),
        "source": "synth",
    }


def _private_deal_rows(
    f: FundSim, out: list[dict[str, Any]], m: Markets, rng: np.random.Generator
) -> None:
    if f.strategy not in ("buyout", "growth"):
        return
    for h in f.holdings:
        fin = h.rows.get("company_financials", [])
        if h.exit_type != "exit" or not fin:
            continue
        last = fin[-1]
        as_of = m.close(h.end)
        out.append(
            {
                "deal_id": f"D-{h.company_id}",
                "company_id": h.company_id,
                "sector": h.sector,
                "geography": GEOGRAPHY.get(h.currency, "Other"),
                "enterprise_value": float(h.ev[h.end]),
                "revenue": last["revenue"],
                "ebitda": last["ebitda"],
                "revenue_growth": last["_growth"],
                "currency": h.currency,
                "as_of": as_of,
                "known_at": as_of + pd.Timedelta(days=int(rng.integers(30, 91))),
                "source": "synth",
            }
        )


def _series_frame(
    m: Markets, iid: str, field: str, values: np.ndarray, unit: str, currency: str | None
) -> pd.DataFrame:
    ts = m.closes(np.arange(m.n))
    return pd.DataFrame(
        {
            "instrument_id": iid,
            "field": field,
            "value": values,
            "unit": unit,
            "currency": currency,
            "as_of": ts,
            "known_at": ts,
            "source": "synth",
        }
    )


def _loan_returns(m: Markets) -> np.ndarray:
    """Daily log total return of a leveraged-loan index: carry less spread-duration moves."""
    ref = np.maximum(m.y10 - 0.01, 0.0)
    carry = (ref + m.loan_spread) / 252.0
    r = carry - 3.0 * np.diff(m.loan_spread, prepend=m.loan_spread[0])
    r[0] = 0.0
    return r


def _market_rows(
    cfg: SynthConfig, m: Markets
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], pd.DataFrame]:
    def tri(r: np.ndarray) -> np.ndarray:
        return 100.0 * np.exp(np.cumsum(r))

    series: list[tuple[str, str, str, np.ndarray, str, str | None, dict[str, Any]]] = [
        ("EQ-MKT", "equity_index", "total_return_index", tri(m.r_mkt), "index", "USD", {}),
        ("FAC-SIZE", "factor", "total_return_index", tri(m.r_size), "index", None, {}),
        ("IDX-VC", "equity_index", "total_return_index", tri(m.r_vc), "index", "USD", {}),
        ("IDX-REIT", "reit", "total_return_index", tri(m.r_reit), "index", "USD", {}),
        ("IDX-INFRA", "equity_index", "total_return_index", tri(m.r_infra), "index", "USD", {}),
        ("IDX-LL", "debt_index", "total_return_index", tri(_loan_returns(m)), "index", "USD", {}),
        ("RATE-UST10Y", "rate", "level", m.y10, "decimal", None, {"tenor_years": 10.0}),
        ("RATE-REAL10Y", "rate", "level", m.y_real, "decimal", None, {"tenor_years": 10.0}),
        (
            "SWAP-INFL10Y",
            "inflation_swap",
            "level",
            m.breakeven,
            "decimal",
            None,
            {"tenor_years": 10.0},
        ),
        ("SPRD-HY", "credit_spread", "level", m.hy, "decimal", None, {"rating": "HY"}),
        (
            "SPRD-LL",
            "credit_spread",
            "level",
            m.loan_spread,
            "decimal",
            None,
            {"rating": "leveraged_loan"},
        ),
        ("VOL-VIX", "volatility_index", "level", m.vix, "index", None, {}),
        ("FX-EURUSD", "fx", "fx_rate", m.fx["EUR"], "USD per EUR", "USD", {}),
        ("FX-GBPUSD", "fx", "fx_rate", m.fx["GBP"], "USD per GBP", "USD", {}),
    ]
    for s in cfg.sectors:
        series.append(
            (
                f"SEC-{s}",
                "factor",
                "total_return_index",
                tri(m.r_sector[s]),
                "index",
                None,
                {"sector": s},
            )
        )
    instruments, frames = [], []
    for iid, kind, field, values, unit, ccy, extra in series:
        instruments.append(
            {"instrument_id": iid, "kind": kind, "name": iid, "currency": ccy, **extra}
        )
        frames.append(_series_frame(m, iid, field, values, unit, ccy))
    t0 = m.close(0)
    members = []
    for k, comp in enumerate(m.comps.to_dict("records")):
        iid = comp["instrument_id"]
        instruments.append(
            {
                "instrument_id": iid,
                "kind": "equity",
                "name": iid,
                "currency": "USD",
                "sector": comp["sector"],
            }
        )
        frames.append(_series_frame(m, iid, "price", m.comp_price[k], "ccy", "USD"))
        frames.append(_series_frame(m, iid, "enterprise_value", m.comp_ev[k], "ccy", "USD"))
        members.append(
            {
                "comparable_set_id": f"CS-{comp['sector']}",
                "instrument_id": iid,
                "weight": 1.0 / cfg.comps_per_sector,
                "matched_on": "sector",
            }
        )
    for cs, iid in (("CS-REIT", "IDX-REIT"), ("CS-INFRA", "IDX-INFRA"), ("CS-VC", "IDX-VC")):
        members.append(
            {
                "comparable_set_id": cs,
                "instrument_id": iid,
                "weight": 1.0,
                "matched_on": "strategy index",
            }
        )
    for r in instruments:
        r.update({"as_of": t0, "known_at": t0, "source": "synth"})
    for r in members:
        r.update({"as_of": t0, "known_at": t0, "source": "synth"})
    return instruments, members, pd.concat(frames, ignore_index=True)


def _blank_fields(
    cfg: SynthConfig, frames: dict[str, pd.DataFrame], rng: np.random.Generator
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    log = []
    for spec, rate in sorted(cfg.missing_rates.items()):
        table, column = spec.split(".")
        df = frames.get(table)
        if df is None or column not in df.columns or not len(df):
            continue
        hit = rng.random(len(df)) < rate
        if not hit.any():
            continue
        key = list(TABLES[table].key)
        for _, r in df.loc[hit, [c for c in key if c in df.columns]].iterrows():
            log.append(
                {
                    "table": table,
                    "column": column,
                    "row_key": json.dumps({k: str(v) for k, v in r.items()}),
                }
            )
        df = df.copy()
        df[column] = df[column].astype(object)
        df.loc[hit, column] = None
        frames[table] = df
    return frames, pd.DataFrame(log, columns=["table", "column", "row_key"])


# ---------------------------------------------------------------------------- truth


def _truth(
    m: Markets,
    managers: list[Manager],
    funds: list[FundSim],
    stakes: dict[str, list[Stake]],
    tiers: dict[str, int],
    look: dict[str, set[str]],
    trade_truth: list[dict[str, Any]],
    lv_prices: list[dict[str, Any]],
    vehicles: list[dict[str, Any]],
    missing: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    markets = pd.DataFrame(
        {
            "date": m.days,
            "stress": m.stress,
            "window": m.window.astype(str),
            "r_mkt": m.r_mkt,
            "r_size": m.r_size,
            "r_vc": m.r_vc,
            "r_reit": m.r_reit,
            "r_infra": m.r_infra,
            "y10": m.y10,
            "y_real": m.y_real,
            "breakeven": m.breakeven,
            "hy": m.hy,
            "vix": m.vix,
            "exit_intensity": m.exit_intensity,
            **{f"r_sector_{s}": v for s, v in m.r_sector.items()},
            **{f"sector_log_index_{s}": v for s, v in m.sector_log_index.items()},
        }
    )
    fund_rows, daily, quarterly, holding_rows, holding_q = [], [], [], [], []
    for f in funds:
        last = int(np.max(np.nonzero(f.gross > 0)[0])) if (f.gross > 0).any() else f.first_close
        span = np.arange(f.first_close, min(last + 1, m.n))
        daily.append(
            pd.DataFrame(
                {
                    "fund_id": f.fund_id,
                    "date": m.days[span],
                    "gross": f.gross[span],
                    "lp_net": f.lp_net[span],
                    "cum_calls": f.cum_calls[span],
                    "cum_lp_dist": f.cum_lp_dist[span],
                }
            )
        )
        q = pd.DataFrame(f.truth_quarters)
        if len(q):
            q["tier"] = tiers[f.fund_id]
            quarterly.append(q)
        fund_rows.append(
            {
                "fund_id": f.fund_id,
                "strategy": f.strategy,
                "tier": tiers[f.fund_id],
                "manager_id": f.spec.manager.manager_id,
                "vintage": f.spec.vintage,
                "currency": f.spec.currency,
                "commitments": f.spec.commitments,
                "carry_type": f.spec.carry_type,
                "first_close": m.days[f.first_close],
                "ip_end_day": f.ip_end,
                "horizon_true_day": f.horizon_true,
                "carry_paid": f.carry_paid,
                "look_through_share": len(look[f.fund_id]) / max(len(f.holdings), 1),
            }
        )
        for h, conv in zip(f.holdings, f.conv, strict=True):
            holding_rows.append(
                {
                    "fund_id": f.fund_id,
                    "company_id": h.company_id,
                    "strategy": h.strategy,
                    "sector": h.sector,
                    "currency": h.currency,
                    "entry_day": h.entry,
                    "end_day": h.end,
                    "exit_type": h.exit_type,
                    "cost_fund_ccy": h.cost * conv[h.entry],
                    "proceeds_fund_ccy": h.proceeds * conv[h.end],
                    "ownership": h.ownership,
                    "look_through": h.company_id in look[f.fund_id],
                    **{f"p_{k}": v for k, v in h.truth.items() if np.isscalar(v) or v is None},
                }
            )
            qs = m.quarter_ends[(m.quarter_ends >= h.entry) & (m.quarter_ends <= h.end)]
            holding_q.append(
                pd.DataFrame(
                    {
                        "fund_id": f.fund_id,
                        "company_id": h.company_id,
                        "day": qs,
                        "date": m.days[qs],
                        "value_fund_ccy": h.value[qs] * conv[qs],
                        "value_local": h.value[qs],
                        "ev": h.ev[qs],
                        "debt": h.debt[qs],
                    }
                )
            )
    stake_rows = [asdict(s) for v in stakes.values() for s in v]
    lv = []
    for p in lv_prices:
        lv.append(
            pd.DataFrame(
                {
                    "instrument_id": p["instrument_id"],
                    "date": m.days,
                    "price": p["price"],
                    "true_nav": p["true_nav"],
                    "discount": p["discount"],
                }
            )
        )
    managers_df = pd.DataFrame(
        [
            {
                "manager_id": mg.manager_id,
                "strategy": mg.strategy,
                "theta0": mg.theta[0],
                "theta1": mg.theta[1],
                "theta2": mg.theta[2],
                "bias": mg.bias,
            }
            for mg in managers
        ]
    )
    comps = m.comps.copy()
    lf = m.listed_fundamentals[["instrument_id", "as_of", "_growth", "_margin", "_log_ev_revenue"]]
    vehicle_funds = pd.DataFrame(
        [
            {"instrument_id": v["instrument_id"], "fund_id": fid}
            for v in vehicles
            for fid in v["_funds"]
        ]
    )
    return {
        "markets": markets,
        "managers": managers_df,
        "funds": pd.DataFrame(fund_rows),
        "fund_daily": pd.concat(daily, ignore_index=True),
        "fund_quarterly": pd.concat(quarterly, ignore_index=True),
        "holdings": pd.DataFrame(holding_rows),
        "holding_quarterly": pd.concat(holding_q, ignore_index=True),
        "stakes": pd.DataFrame(stake_rows),
        "trades": pd.DataFrame(trade_truth),
        "listed_daily": pd.concat(lv, ignore_index=True) if lv else pd.DataFrame(),
        "listed_baskets": vehicle_funds,
        "comps": comps,
        "listed_fundamentals": lf.rename(columns=lambda c: c.lstrip("_")),
        "missing": missing,
    }


# ------------------------------------------------------------------------- storage


def default_dir(profile: str, seed: int) -> Path:
    return Path("data/synth") / f"{profile}-seed{seed}"


def write(data: SynthData, out: Path) -> dict[str, Any]:
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "truth").mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    for kind, frames in (("tables", data.tables), ("truth", data.truth)):
        for name, df in frames.items():
            path = out / kind / f"{name}.parquet"
            df.to_parquet(path, index=False)
            files[f"{kind}/{name}.parquet"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (out / "truth" / "planted.json").write_text(json.dumps(data.planted, indent=2, default=str))
    manifest = {
        "profile": data.config.profile,
        "seed": data.seed,
        "config": asdict(data.config),
        "rows": {k: len(v) for k, v in data.tables.items()},
        "sha256": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    return manifest


def read_tables(path: Path) -> dict[str, pd.DataFrame]:
    """Contract tables of a written dataset, validated again on the way in."""
    return {
        name: validate(name, pd.read_parquet(path / "tables" / f"{name}.parquet"))
        for name in TABLES
    }


def generate_profile(profile: str, seed: int) -> SynthData:
    return generate(load_config(profile), seed)
