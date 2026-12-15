"""Circuit breakers and the flow signal.

Status moves to `wide_band` or `halt` when staleness, the public-market move since the last
private data point, or band width breaches its threshold (config/cutoffs.yaml). Tier 3 and
fallback prices are never better than `wide_band`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from friction import config
from friction.contract.enums import Status

ORDER = {Status.TRADEABLE: 0, Status.WIDE_BAND: 1, Status.HALT: 2}


@dataclass
class Check:
    status: Status = Status.TRADEABLE
    reasons: list[str] = field(default_factory=list)

    def raise_to(self, status: Status, reason: str) -> None:
        self.reasons.append(f"{status.value}: {reason}")
        if ORDER[status] > ORDER[self.status]:
            self.status = status


def status(
    staleness_days: float,
    proxy_move: float,
    proxy_quarterly_vol: float,
    band_width: float,
    median_band_width: float,
    tier: int,
    fallback_price: bool,
) -> Check:
    """`proxy_move`: log move of the strategy's public proxy since the last private data
    point; `band_width`: (fv_p90 - fv_p10) / fv_point."""
    cb = config.load("cutoffs")["circuit_breakers"]
    c = Check()
    for level in (Status.WIDE_BAND, Status.HALT):
        key = level.value
        if np.isfinite(staleness_days) and staleness_days > cb["staleness_days"][key]:
            c.raise_to(level, f"staleness {staleness_days:.0f} days")
        if np.isfinite(proxy_move) and proxy_quarterly_vol > 0:
            units = abs(proxy_move) / proxy_quarterly_vol
            if units > cb["proxy_move_vol_units"][key]:
                c.raise_to(level, f"market moved {units:.1f} quarterly vols since last report")
        if np.isfinite(band_width) and median_band_width > 0:
            ratio = band_width / median_band_width
            if ratio > cb["band_width_vs_median"][key]:
                c.raise_to(level, f"band {ratio:.1f}x the median for its strategy and tier")
    if tier == 3:
        c.raise_to(Status(cb["tier3_status"]), "tier 3")
    if fallback_price:
        c.raise_to(Status(cb["fallback_status"]), "fallback required return")
    return c


def one_way_flow(net_units: float, units_outstanding: float) -> bool:
    """Flag when net buying or selling in one dealing window is large against the stake
    units outstanding on the venue (gating is a venue decision; the model supplies this)."""
    share = config.load("cutoffs")["flow_signal"]["one_way_share_of_units"]
    return bool(units_outstanding > 0 and abs(net_units) / units_outstanding > share)
