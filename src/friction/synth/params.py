"""Planted parameters of the synthetic world.

Everything the later recovery tests must find is defined here, once, and written to
`truth/planted.json` with every generated dataset. The generator uses these values; the
model never imports this module (a test enforces that model code does not read truth).

Units: rates and returns are decimals per year unless stated; vols are annualised.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from friction.contract.enums import Strategy

S = Strategy

# ---------------------------------------------------------------------------- markets


@dataclass(frozen=True)
class StressWindow:
    """A planted stress episode: market falls by `market_log_return` over the window."""

    name: str
    start: str
    end: str
    market_log_return: float
    market_vol: float
    hy_target: float
    rate_change: float


STRESS_WINDOWS: tuple[StressWindow, ...] = (
    StressWindow("gfc", "2008-07-01", "2009-03-09", -0.65, 0.45, 0.15, -0.015),
    StressWindow("covid", "2020-02-20", "2020-03-23", -0.40, 0.80, 0.10, -0.012),
    StressWindow("rates_2022", "2022-01-03", "2022-10-12", -0.28, 0.25, 0.052, 0.025),
)


@dataclass(frozen=True)
class MarketParams:
    calm_drift: float = 0.09
    calm_vol: float = 0.15
    size_vol: float = 0.08
    size_stress_drift: float = -0.05
    sector_vol: float = 0.10
    rate_start: float = 0.045
    rate_vol: float = 0.008
    rate_floor: float = 0.002
    breakeven_mean: float = 0.022
    breakeven_vol: float = 0.004
    hy_calm: float = 0.038
    hy_kappa_calm: float = 3.0
    hy_kappa_stress: float = 6.0
    hy_vol: float = 0.25
    hy_market_loading: float = -0.6  # log-spread move per unit market log return
    loan_spread_ratio: float = 0.8
    fx_vol: float = 0.08
    fx_stress_drift: float = -0.15  # foreign currency vs USD, per year, in stress
    fx_start: dict[str, float] = field(default_factory=lambda: {"EUR": 1.25, "GBP": 1.80})
    vc_market_beta: float = 1.4
    vc_vol: float = 0.25
    reit_market_beta: float = 0.5
    reit_real_rate_duration: float = 4.0
    reit_vol: float = 0.08
    infra_market_beta: float = 0.4
    infra_real_rate_duration: float = 6.0
    infra_vol: float = 0.07
    comp_beta_range: tuple[float, float] = (0.8, 1.3)
    comp_idio_vol: float = 0.25
    comp_ev_to_equity: float = 0.75  # EV log return = this x equity log return
    comp_fundamentals_lag_days: tuple[int, int] = (25, 45)


# --------------------------------------------------------------- valuation functions


@dataclass(frozen=True)
class MultipleFunction:
    """Planted EV/revenue multiple: log R = base[sector] + coefficients . features + noise.

    EV/EBITDA follows as R / margin. Private companies carry `private_discount` (log).
    """

    sector_base: dict[str, float] = field(
        default_factory=lambda: {
            "technology": 1.386,  # log 4.0
            "healthcare": 1.099,  # log 3.0
            "services": 0.693,  # log 2.0
            "industrials": 0.405,  # log 1.5
            "consumer": 0.405,
            "energy": 0.182,  # log 1.2
        }
    )
    growth: float = 4.0
    margin: float = 2.0  # applied to (margin - 0.20)
    rate: float = -6.0  # applied to (10y yield - 0.04)
    growth_kink: float = 3.0  # applied to max(growth - 0.15, 0)
    kink_at: float = 0.15
    noise_sd: float = 0.10
    private_discount: float = -0.15


@dataclass(frozen=True)
class CapRateFunction:
    """Planted real estate cap rate: c = base[type] + slopes . features + noise."""

    type_base: dict[str, float] = field(
        default_factory=lambda: {
            "office": 0.055,
            "industrial": 0.045,
            "residential": 0.040,
            "retail": 0.060,
            "hotel": 0.070,
        }
    )
    real_yield: float = 0.8  # applied to (real yield - 0.01)
    occupancy: float = -0.02  # applied to (occupancy - 0.90)
    walt: float = -0.004  # applied to (walt - 5)
    noise_sd: float = 0.003
    floor: float = 0.025


@dataclass(frozen=True)
class RequiredReturnFunction:
    """Planted buyer required return for secondary trades (all slopes have the sign the
    model's constraints demand: r rises with duration, unfunded share, staleness, stress)."""

    growth: dict[str, float] = field(
        default_factory=lambda: {
            S.BUYOUT: 0.10,
            S.GROWTH: 0.11,
            S.VENTURE: 0.12,
            S.PRIVATE_CREDIT: 0.07,
            S.REAL_ESTATE: 0.07,
            S.INFRASTRUCTURE: 0.08,
        }
    )
    gap: dict[str, float] = field(
        default_factory=lambda: {
            S.BUYOUT: 0.020,
            S.GROWTH: 0.040,
            S.VENTURE: 0.050,
            S.PRIVATE_CREDIT: 0.035,
            S.REAL_ESTATE: 0.045,
            S.INFRASTRUCTURE: 0.020,
        }
    )
    remaining_life: float = 0.004  # per year beyond 4
    unfunded_share: float = 0.03
    staleness_days: float = 0.00004
    hy_excess: float = 1.1  # applied to max(HY - 0.035, 0)
    hy_calm: float = 0.035
    noise_sd: float = 0.012
    portfolio_deal_noise_sd: float = 0.03  # extra noise on price_pct_nav for portfolio deals


@dataclass(frozen=True)
class SelectionModel:
    """Which funds trade in a quarter (latent index > 0); its error correlates with the
    required-return error, so funds that trade are not a random sample (Heckman)."""

    intercept: float = -1.6
    age_years: float = 0.06
    stress: float = -0.5
    log_size: float = 0.15
    rho: float = 0.5


# ------------------------------------------------------------------ strategies


@dataclass(frozen=True)
class StrategyParams:
    n_holdings: int
    deploy_share: float
    investment_period: float
    term: float
    extension: float
    min_hold_years: float
    exit_hazard: float
    mgmt_fee_ip: float
    mgmt_fee_post: float
    hurdle: float
    carry: float
    size_median: float  # commitments, fund currency
    idio_vol: float


STRATEGIES: dict[str, StrategyParams] = {
    S.BUYOUT: StrategyParams(12, 0.85, 5, 10, 2, 2.0, 0.30, 0.020, 0.015, 0.08, 0.20, 1.0e9, 0.20),
    S.GROWTH: StrategyParams(14, 0.85, 5, 10, 2, 2.0, 0.25, 0.020, 0.015, 0.08, 0.20, 6.0e8, 0.30),
    S.VENTURE: StrategyParams(25, 0.85, 5, 10, 2, 3.0, 0.20, 0.025, 0.020, 0.00, 0.20, 3.0e8, 0.45),
    S.PRIVATE_CREDIT: StrategyParams(
        40, 0.95, 3, 7, 1, 0.0, 0.15, 0.0125, 0.0125, 0.06, 0.15, 8.0e8, 0.0
    ),
    S.REAL_ESTATE: StrategyParams(
        10, 0.85, 4, 8, 2, 3.0, 0.25, 0.015, 0.015, 0.08, 0.20, 6.0e8, 0.06
    ),
    S.INFRASTRUCTURE: StrategyParams(
        6, 0.85, 5, 15, 2, 7.0, 0.15, 0.015, 0.0125, 0.07, 0.15, 1.0e9, 0.05
    ),
}

# Equity growth drift of holdings (value creation), per year.
VALUE_DRIFT: dict[str, float] = {
    S.BUYOUT: 0.04,
    S.GROWTH: 0.05,
    S.VENTURE: 0.05,
    S.PRIVATE_CREDIT: 0.0,
    S.REAL_ESTATE: 0.01,
    S.INFRASTRUCTURE: 0.0,
}


@dataclass(frozen=True)
class CreditParams:
    grade_probs: dict[str, float] = field(
        default_factory=lambda: {"BB": 0.20, "B": 0.65, "CCC": 0.15}
    )
    spread_multiple: dict[str, float] = field(
        default_factory=lambda: {"BB": 0.55, "B": 0.85, "CCC": 1.6}
    )
    base_default: dict[str, float] = field(
        default_factory=lambda: {"BB": 0.01, "B": 0.03, "CCC": 0.10}
    )
    default_spread_power: float = 1.5
    default_spread_ref: float = 0.04
    recovery: float = 0.65
    workout_years: float = 1.0
    maturity_years: float = 5.0
    prepay_hazard: float = 0.15
    ref_rate_offset: float = -0.01  # floating reference = 10y yield + offset, floored at 0


@dataclass(frozen=True)
class VentureParams:
    preference_overstatement: float = 1.30  # headline post-money / value of common
    round_interval_years: tuple[float, float] = (1.0, 2.0)
    failure_hazard: float = 0.08
    failure_stress_multiple: float = 3.0
    failure_down_multiple: float = 2.0
    exit_multiple_trigger: float = 2.0
    ownership_range: tuple[float, float] = (0.08, 0.20)
    markdown_after_months: int = 18
    markdown_trigger: float = 0.5


@dataclass(frozen=True)
class BuyoutParams:
    leverage_range: tuple[float, float] = (4.0, 6.0)  # net debt / EBITDA at entry
    debt_paydown: float = 0.05
    ownership_range: tuple[float, float] = (0.5, 0.9)
    comps_loading_range: tuple[float, float] = (0.8, 1.2)
    growth_comps_loading_range: tuple[float, float] = (1.0, 1.5)
    growth_rate_duration: float = 3.0
    growth_failure_hazard: float = 0.05


@dataclass(frozen=True)
class InfraParams:
    years: int = 25
    discount_premium: float = 0.045
    market_beta: float = 0.25
    idio_vol: float = 0.05
    contracted_share: float = 0.8
    pass_through: float = 0.9
    projection_noise_sd: float = 0.03


@dataclass(frozen=True)
class RealEstateParams:
    reit_loading_range: tuple[float, float] = (0.8, 1.2)
    ltv: float = 0.55
    mortgage_spread: float = 0.02
    mortgage_years: float = 7.0
    foreclosure_ltv: float = 1.0 / 0.9
    appraisal_bias_sd: float = 0.03


@dataclass(frozen=True)
class ManagerParams:
    theta0_range: tuple[float, float] = (0.35, 0.70)
    theta1_share_range: tuple[float, float] = (0.5, 0.8)
    credit_theta0_range: tuple[float, float] = (0.75, 0.90)
    bias_mean: float = -0.02
    bias_sd: float = 0.04
    venture_bias_mean: float = 0.05
    mark_noise_sd: float = 0.02


@dataclass(frozen=True)
class ReportingParams:
    nav_lag_days: tuple[int, int] = (45, 90)
    financials_lag_days: tuple[int, int] = (60, 100)
    call_notice_days: int = 10
    trade_report_lag_days: tuple[int, int] = (5, 45)
    round_report_lag_days: tuple[int, int] = (10, 40)
    listed_nav_lag_days: tuple[int, int] = (60, 90)


@dataclass(frozen=True)
class ListedVehicleParams:
    calm_discount: float = 0.08
    hy_loading: float = 0.9
    discount_noise_sd: float = 0.03
    discount_persistence: float = 0.995
    basket_size: int = 15


@dataclass(frozen=True)
class Planted:
    market: MarketParams = field(default_factory=MarketParams)
    multiple: MultipleFunction = field(default_factory=MultipleFunction)
    cap_rate: CapRateFunction = field(default_factory=CapRateFunction)
    required_return: RequiredReturnFunction = field(default_factory=RequiredReturnFunction)
    selection: SelectionModel = field(default_factory=SelectionModel)
    credit: CreditParams = field(default_factory=CreditParams)
    venture: VentureParams = field(default_factory=VentureParams)
    buyout: BuyoutParams = field(default_factory=BuyoutParams)
    infra: InfraParams = field(default_factory=InfraParams)
    real_estate: RealEstateParams = field(default_factory=RealEstateParams)
    managers: ManagerParams = field(default_factory=ManagerParams)
    reporting: ReportingParams = field(default_factory=ReportingParams)
    listed: ListedVehicleParams = field(default_factory=ListedVehicleParams)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["stress_windows"] = [asdict(w) for w in STRESS_WINDOWS]
        out["strategies"] = {str(k): asdict(v) for k, v in STRATEGIES.items()}
        out["value_drift"] = {str(k): v for k, v in VALUE_DRIFT.items()}
        return _stringify_keys(out)


def _stringify_keys(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _stringify_keys(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_stringify_keys(v) for v in obj]
    return obj
