"""The output record: one per stake each time the model revalues.

Percentages are in percent (8.0 = 8%), as discount_fv is; every other rate is a decimal.
A record that lacks attribution, tier or status cannot be built.
"""

from __future__ import annotations

import math
from datetime import datetime

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from pe_model.contract.enums import AttributionComponent, DataTier, Status

# Money fields are checked to this relative tolerance (rounding in the solver and filter).
REL_TOL = 1e-6


def _close(a: float, b: float, scale: float) -> bool:
    return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=REL_TOL * max(abs(scale), 1.0))


class NavReported(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    amount: float = Field(ge=0, description="Stake's share of the last reported fund NAV.")
    as_of: AwareDatetime = Field(description="NAV date.")
    known_at: AwareDatetime = Field(description="When the NAV was received.")

    @model_validator(mode="after")
    def _received_after_nav_date(self) -> NavReported:
        if self.known_at < self.as_of:
            raise ValueError("NAV cannot be received before its as-of date")
        return self


class Attribution(BaseModel):
    """Change in fair value since the last report, split by driver (sums to the change)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    since: AwareDatetime = Field(description="Valuation time of the record the change is from.")
    fv_previous: float = Field(description="fv_point at `since`.")
    components: dict[AttributionComponent, float]
    shap: dict[str, dict[str, float]] = Field(
        default_factory=dict,
        description="Per model (tree or network): feature -> SHAP value for this prediction.",
    )
    filter_signals: dict[str, float] = Field(
        default_factory=dict,
        description="State-space model's split of the latest update across its signals.",
    )

    @model_validator(mode="after")
    def _all_components_present(self) -> Attribution:
        missing = set(AttributionComponent) - set(self.components)
        if missing:
            raise ValueError(f"attribution lacks components: {sorted(m.value for m in missing)}")
        return self

    @property
    def total(self) -> float:
        return float(sum(self.components.values()))


class DiscountSplit(BaseModel):
    """The market-style quote's discount, split for presentation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    asset_value_change: float = Field(description="Percent of reference NAV: NAV vs fair value.")
    liquidity: float = Field(description="Percent of reference NAV: fair value vs price_mid.")


class ValuationRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    stake_id: str
    fund_id: str
    valued_at: AwareDatetime
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    model_version: str
    spec_hash: str

    nav_reported: NavReported | None = Field(description="None only at Tier 3 with no NAV.")
    nav_rollforward: float | None

    fv_point: float = Field(ge=0)
    fv_p10: float = Field(ge=0)
    fv_p90: float = Field(ge=0)

    required_return: float = Field(gt=-1)
    price_bid: float
    price_mid: float
    price_ask: float
    price_bid_pct_fv: float
    price_mid_pct_fv: float
    price_ask_pct_fv: float
    discount_fv: float = Field(description="Percent: (1 - price_mid / fv_point) x 100.")

    reference_nav_date: datetime | None
    calls_since_reference: float = Field(ge=0, default=0.0)
    distributions_since_reference: float = Field(ge=0, default=0.0)
    discount_reported: float | None = Field(
        description="Percent: 1 - (price_mid - calls + distributions) / reference NAV."
    )
    discount_split: DiscountSplit | None

    unfunded: float = Field(ge=0)
    attribution: Attribution
    data_tier: DataTier
    tier_mix: dict[DataTier, float] = Field(
        default_factory=dict, description="Share of NAV valued at each tier (sums to 1)."
    )
    staleness_days: float = Field(ge=0)
    status: Status
    flags: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> ValuationRecord:
        fv = self.fv_point
        if not self.fv_p10 <= fv <= self.fv_p90:
            raise ValueError("fair value must satisfy fv_p10 <= fv_point <= fv_p90")
        if not self.price_bid <= self.price_mid <= self.price_ask:
            raise ValueError("price must satisfy bid <= mid <= ask")
        if fv > 0:
            for name in ("bid", "mid", "ask"):
                price = getattr(self, f"price_{name}")
                pct = getattr(self, f"price_{name}_pct_fv")
                if not _close(pct, 100 * price / fv, 100):
                    raise ValueError(f"price_{name}_pct_fv must equal 100 x price_{name} / fv")
            if not _close(self.discount_fv, 100 * (1 - self.price_mid / fv), 100):
                raise ValueError("discount_fv must equal 100 x (1 - price_mid / fv_point)")
        change = fv - self.attribution.fv_previous
        if not _close(self.attribution.total, change, max(fv, 1.0)):
            raise ValueError(
                f"attribution sums to {self.attribution.total:.6g}, "
                f"but fair value changed by {change:.6g}"
            )
        if self.tier_mix and not _close(sum(self.tier_mix.values()), 1.0, 1.0):
            raise ValueError("tier_mix shares must sum to 1")
        self._check_reported_discount()
        return self

    def _check_reported_discount(self) -> None:
        quoted = (self.discount_reported, self.reference_nav_date, self.discount_split)
        if self.nav_reported is None:
            if any(v is not None for v in quoted):
                raise ValueError("a reported discount needs a reported NAV")
            return
        if any(v is None for v in quoted):
            raise ValueError("with a reported NAV, give discount_reported, its date and split")
        nav = self.nav_reported.amount
        if nav <= 0:
            return
        flows = self.calls_since_reference - self.distributions_since_reference
        expected = 100 * (1 - (self.price_mid - flows) / nav)
        assert self.discount_reported is not None and self.discount_split is not None
        if not _close(self.discount_reported, expected, 100):
            raise ValueError("discount_reported must follow the closing adjustment")
        split = self.discount_split
        if not _close(split.asset_value_change + split.liquidity, self.discount_reported, 100):
            raise ValueError("discount_split must sum to discount_reported")
        if not _close(split.liquidity, 100 * (self.fv_point - self.price_mid) / nav, 100):
            raise ValueError("discount_split.liquidity must equal (fv_point - price_mid) / NAV")
