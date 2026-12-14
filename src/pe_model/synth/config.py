"""Size and coverage of a synthetic dataset (config/synth/<profile>.yaml)."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[3] / "config" / "synth"


@dataclass(frozen=True)
class SynthConfig:
    profile: str = "small"
    start: str = "2006-01-02"
    end: str = "2024-12-31"
    n_funds: int = 30
    n_managers: int = 12
    sectors: tuple[str, ...] = ("technology", "industrials", "healthcare")
    comps_per_sector: int = 4
    n_listed_vehicles: int = 2
    strategy_weights: dict[str, float] = field(
        default_factory=lambda: {
            "buyout": 0.30,
            "growth": 0.15,
            "venture": 0.15,
            "private_credit": 0.15,
            "real_estate": 0.15,
            "infrastructure": 0.10,
        }
    )
    currency_weights: dict[str, float] = field(
        default_factory=lambda: {"USD": 0.6, "EUR": 0.25, "GBP": 0.15}
    )
    foreign_holding_share: float = 0.2
    stakes_per_fund: tuple[int, int] = (1, 3)
    stake_share_range: tuple[float, float] = (0.02, 0.08)
    foreign_reporting_share: float = 0.3
    # Data tiers: share of funds at each tier.
    tier_shares: dict[int, float] = field(default_factory=lambda: {1: 0.40, 2: 0.45, 3: 0.15})
    # Share of a Tier 1 fund's holdings that come with company data.
    look_through_range: tuple[float, float] = (0.6, 1.0)
    # Probability that a filled field is blanked, by table.column.
    missing_rates: dict[str, float] = field(
        default_factory=lambda: {
            "fund_terms.hurdle_rate": 0.10,
            "fund_terms.carry_type": 0.05,
            "company_financials.ebitda": 0.10,
            "company_financials.net_debt": 0.05,
            "company_financials.recurring_revenue_share": 0.30,
            "holdings.ownership_share": 0.10,
            "holdings.mark": 0.03,
            "venture_rounds.share_class": 0.20,
            "credit_positions.grade": 0.15,
            "real_estate_assets.walt_years": 0.20,
            "real_estate_assets.occupancy": 0.10,
            "secondary_trades.buyer_type": 0.30,
            "secondary_trades.unfunded": 0.10,
        }
    )
    # Probability that a whole quarter of company financials is not delivered.
    missing_quarter_rate: float = 0.05

    @property
    def start_year(self) -> int:
        return int(self.start[:4])

    @property
    def end_year(self) -> int:
        return int(self.end[:4])


def load_config(profile: str) -> SynthConfig:
    path = CONFIG_DIR / f"{profile}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"no synthetic profile {profile!r} at {path}")
    raw: dict[str, Any] = yaml.safe_load(path.read_text()) or {}
    known = {f.name for f in fields(SynthConfig)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"{path.name}: unknown keys {sorted(unknown)}")
    for key in ("sectors", "stakes_per_fund", "stake_share_range", "look_through_range"):
        if key in raw:
            raw[key] = tuple(raw[key])
    if "tier_shares" in raw:
        raw["tier_shares"] = {int(k): float(v) for k, v in raw["tier_shares"].items()}
    return SynthConfig(profile=profile, **raw)
