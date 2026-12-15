"""Synthetic public markets: factors, rates, spreads, FX, listed comparables."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from friction.synth.config import SynthConfig
from friction.synth.params import STRESS_WINDOWS, Planted
from friction.synth.valuation import log_ev_revenue

DT = 1.0 / 252.0
MARKET_CLOSE_HOUR = 21  # observations stamped 21:00 UTC


@dataclass
class Markets:
    days: pd.DatetimeIndex
    years: np.ndarray  # years since the first day
    stress: np.ndarray
    window: np.ndarray  # name of the stress window per day ("" when calm)
    r_mkt: np.ndarray
    r_size: np.ndarray
    r_sector: dict[str, np.ndarray]
    r_vc: np.ndarray
    r_reit: np.ndarray
    r_infra: np.ndarray
    y10: np.ndarray
    breakeven: np.ndarray
    y_real: np.ndarray
    hy: np.ndarray
    loan_spread: np.ndarray
    vix: np.ndarray
    fx: dict[str, np.ndarray]  # USD per one unit of the currency; USD = 1
    comps: pd.DataFrame  # instrument_id, sector, beta, size_loading, ev0, price0
    comp_ev: np.ndarray  # n_comps x T
    comp_price: np.ndarray
    sector_log_index: dict[str, np.ndarray]  # log EV index of each sector's comparables
    exit_intensity: np.ndarray  # multiplies a base exit hazard (hot markets exit more)
    quarter_ends: np.ndarray  # day positions of the last business day of each quarter
    listed_fundamentals: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def n(self) -> int:
        return len(self.days)

    def close(self, i: int) -> pd.Timestamp:
        return pd.Timestamp(self.days[i]).tz_localize("UTC") + pd.Timedelta(hours=MARKET_CLOSE_HOUR)

    def closes(self, idx: np.ndarray) -> pd.DatetimeIndex:
        return self.days[idx].tz_localize("UTC") + pd.Timedelta(hours=MARKET_CLOSE_HOUR)

    def day_of(self, ts: pd.Timestamp) -> int:
        """Position of the last business day on or before `ts`."""
        d = pd.Timestamp(ts).tz_convert(None).normalize() if pd.Timestamp(ts).tzinfo else ts
        return int(np.searchsorted(self.days.values, np.datetime64(d), side="right") - 1)

    def conv(self, local: str, fund: str) -> np.ndarray:
        """Fund-currency units per one unit of local currency, per day."""
        return self.fx[local] / self.fx[fund]


def _pin_window(noise: np.ndarray, mask: np.ndarray, total: float) -> np.ndarray:
    """Within a window, force the log returns to sum to `total`, keeping their volatility."""
    out = noise.copy()
    n = int(mask.sum())
    out[mask] = total / n + (noise[mask] - noise[mask].mean())
    return out


def _ou(
    rng: np.random.Generator, n: int, mean: np.ndarray, kappa: float, vol: float, start: float
) -> np.ndarray:
    x = np.empty(n)
    x[0] = start
    z = rng.standard_normal(n)
    for t in range(1, n):
        x[t] = x[t - 1] + kappa * (mean[t] - x[t - 1]) * DT + vol * np.sqrt(DT) * z[t]
    return x


def simulate_markets(cfg: SynthConfig, planted: Planted, rng: np.random.Generator) -> Markets:
    p = planted.market
    days = pd.bdate_range(cfg.start, cfg.end)
    n = len(days)
    years = np.arange(n) * DT
    sq = np.sqrt(DT)

    stress = np.zeros(n, dtype=bool)
    window = np.full(n, "", dtype=object)
    vol = np.full(n, p.calm_vol)
    hy_target = np.full(n, p.hy_calm)
    rate_drift = np.zeros(n)
    windows = []
    for w in STRESS_WINDOWS:
        mask = (days >= pd.Timestamp(w.start)) & (days <= pd.Timestamp(w.end))
        if mask.sum() < 5:
            continue
        stress |= mask
        window[mask] = w.name
        vol[mask] = w.market_vol
        hy_target[mask] = w.hy_target
        rate_drift[mask] = w.rate_change / (mask.sum() * DT)
        windows.append((mask, w))

    r_mkt = p.calm_drift * DT + vol * sq * rng.standard_normal(n)
    for mask, w in windows:
        r_mkt = _pin_window(r_mkt, mask, w.market_log_return)
    r_mkt[0] = 0.0

    r_size = p.size_stress_drift * stress * DT + p.size_vol * sq * rng.standard_normal(n)
    r_sector = {s: p.sector_vol * sq * rng.standard_normal(n) for s in cfg.sectors}

    y10 = np.maximum(
        p.rate_start + np.cumsum(rate_drift * DT + p.rate_vol * sq * rng.standard_normal(n)),
        p.rate_floor,
    )
    be_mean = np.where(stress, p.breakeven_mean - 0.008, p.breakeven_mean)
    breakeven = _ou(rng, n, be_mean, 1.0, p.breakeven_vol, p.breakeven_mean)
    y_real = y10 - breakeven

    log_hy = np.empty(n)
    log_hy[0] = np.log(p.hy_calm)
    z = rng.standard_normal(n)
    kappa = np.where(stress, p.hy_kappa_stress, p.hy_kappa_calm)
    shock = r_mkt - np.where(stress, 0.0, p.calm_drift * DT)
    for t in range(1, n):
        log_hy[t] = (
            log_hy[t - 1]
            + kappa[t] * (np.log(hy_target[t]) - log_hy[t - 1]) * DT
            + p.hy_vol * sq * z[t]
            + p.hy_market_loading * shock[t]
        )
    hy = np.clip(np.exp(log_hy), 0.02, 0.25)
    loan_spread = p.loan_spread_ratio * hy

    smooth_stress = pd.Series(stress.astype(float)).ewm(span=20).mean().to_numpy()
    ar = _ou(rng, n, np.zeros(n), 20.0, 8.0, 0.0)
    vix = np.clip(14.0 + 28.0 * smooth_stress + ar - 200.0 * r_mkt, 9.0, 90.0)

    fx = {"USD": np.ones(n)}
    for ccy, start in p.fx_start.items():
        steps = p.fx_stress_drift * stress * DT + p.fx_vol * sq * rng.standard_normal(n)
        steps[0] = 0.0
        fx[ccy] = start * np.exp(np.cumsum(steps))

    dy_real = np.diff(y_real, prepend=y_real[0])
    r_vc = p.vc_market_beta * r_mkt + p.vc_vol * sq * rng.standard_normal(n)
    r_reit = (
        p.reit_market_beta * r_mkt
        - p.reit_real_rate_duration * dy_real
        + p.reit_vol * sq * rng.standard_normal(n)
    )
    r_infra = (
        p.infra_market_beta * r_mkt
        - p.infra_real_rate_duration * dy_real
        + p.infra_vol * sq * rng.standard_normal(n)
    )
    for arr in (r_size, r_vc, r_reit, r_infra, *r_sector.values()):
        arr[0] = 0.0

    comps_rows = []
    ev_paths, price_paths = [], []
    sector_log_index = {}
    for s in cfg.sectors:
        ev_rets = []
        for j in range(cfg.comps_per_sector):
            beta = rng.uniform(*p.comp_beta_range)
            size_loading = rng.uniform(-0.5, 1.0)
            eq = beta * r_mkt + r_sector[s] + size_loading * r_size
            eq = eq + p.comp_idio_vol * sq * rng.standard_normal(n)
            eq[0] = 0.0
            ev_ret = p.comp_ev_to_equity * eq
            ev0 = float(np.exp(rng.normal(np.log(5e9), 0.6)))
            price0 = float(rng.uniform(20, 200))
            ev_paths.append(ev0 * np.exp(np.cumsum(ev_ret)))
            price_paths.append(price0 * np.exp(np.cumsum(eq)))
            ev_rets.append(ev_ret)
            comps_rows.append(
                {
                    "instrument_id": f"CMP-{s[:4].upper()}-{j + 1:02d}",
                    "sector": s,
                    "beta": beta,
                    "size_loading": size_loading,
                    "ev0": ev0,
                    "price0": price0,
                }
            )
        sector_log_index[s] = np.cumsum(np.mean(ev_rets, axis=0))

    trailing = pd.Series(r_mkt).rolling(252, min_periods=1).sum().to_numpy()
    exit_intensity = np.exp(2.0 * trailing) * np.where(stress, 0.3, 1.0)

    by_quarter = pd.Series(np.arange(n), index=days).groupby(days.to_period("Q")).last()
    quarter_ends = by_quarter.to_numpy()

    m = Markets(
        days=days,
        years=years,
        stress=stress,
        window=window,
        r_mkt=r_mkt,
        r_size=r_size,
        r_sector=r_sector,
        r_vc=r_vc,
        r_reit=r_reit,
        r_infra=r_infra,
        y10=y10,
        breakeven=breakeven,
        y_real=y_real,
        hy=hy,
        loan_spread=loan_spread,
        vix=vix,
        fx=fx,
        comps=pd.DataFrame(comps_rows),
        comp_ev=np.array(ev_paths),
        comp_price=np.array(price_paths),
        sector_log_index=sector_log_index,
        exit_intensity=exit_intensity,
        quarter_ends=quarter_ends,
    )
    m.listed_fundamentals = _listed_fundamentals(m, planted, rng)
    return m


def _listed_fundamentals(m: Markets, planted: Planted, rng: np.random.Generator) -> pd.DataFrame:
    """Quarterly fundamentals of the listed comparables, consistent with the planted multiple."""
    rows = []
    lag_lo, lag_hi = planted.market.comp_fundamentals_lag_days
    for k, comp in enumerate(m.comps.to_dict("records")):
        mu_g = rng.uniform(0.0, 0.2)
        mu_m = rng.uniform(0.10, 0.35)
        g, mg = mu_g, mu_m
        recurring = rng.uniform(0.3, 0.9)
        for q in m.quarter_ends:
            g = mu_g + 0.7 * (g - mu_g) + 0.03 * rng.standard_normal() - 0.05 * m.stress[q]
            mg = mu_m + 0.8 * (mg - mu_m) + 0.01 * rng.standard_normal()
            ev = m.comp_ev[k, q]
            log_r = (
                log_ev_revenue(planted.multiple, comp["sector"], g, mg, m.y10[q], private=False)
                + planted.multiple.noise_sd * rng.standard_normal()
            )
            revenue = ev / np.exp(log_r)
            ebitda = revenue * mg
            as_of = m.close(int(q))
            rows.append(
                {
                    "instrument_id": comp["instrument_id"],
                    "period_type": "ltm",
                    "revenue": revenue,
                    "ebitda": ebitda,
                    "ebit": 0.8 * ebitda,
                    "net_debt": 0.25 * ev,
                    "cash": 0.05 * ev,
                    "interest_expense": 0.25 * ev * (m.y10[q] + 0.02),
                    "operating_cash_flow": 0.7 * ebitda,
                    "recurring_revenue_share": recurring,
                    "currency": "USD",
                    "as_of": as_of,
                    "known_at": as_of
                    + pd.Timedelta(days=int(rng.integers(lag_lo, lag_hi + 1)), hours=1),
                    "source": "synth",
                    # truth only (dropped before the contract table is built)
                    "_growth": g,
                    "_margin": mg,
                    "_log_ev_revenue": log_r,
                }
            )
    return pd.DataFrame(rows)
