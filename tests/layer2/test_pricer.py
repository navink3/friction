"""Prices, spreads and the fallback behave as the spec requires."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pe_model.layer2.pacing import Pacing
from pe_model.layer2.pricer import quote
from pe_model.layer2.required_return import Fallback

PACE = Pacing(rc=0.3, rc_post=0.05, growth=0.10, life=10.0, bow=2.0, market=0.0, ip_years=5.0)


def test_spread_widens_with_layer1_uncertainty() -> None:
    """D-04: bid-ask width scales with the fair-value interval by construction."""
    narrow = quote(PACE, {"point": 100.0, "p10": 95.0, "p90": 105.0}, 10.0, 6.0, 0.14, 0.01)
    wide = quote(PACE, {"point": 100.0, "p10": 75.0, "p90": 130.0}, 10.0, 6.0, 0.14, 0.01)
    width = lambda q: q["price_ask"] - q["price_bid"]  # noqa: E731
    assert width(wide) > 2 * width(narrow)
    assert narrow["price_bid"] <= narrow["price_mid"] <= narrow["price_ask"]


def test_spread_widens_with_required_return_uncertainty() -> None:
    a = quote(PACE, {"point": 100.0, "p10": 95.0, "p90": 105.0}, 10.0, 6.0, 0.14, 0.005)
    b = quote(PACE, {"point": 100.0, "p10": 95.0, "p90": 105.0}, 10.0, 6.0, 0.14, 0.05)
    assert b["price_ask"] - b["price_bid"] > a["price_ask"] - a["price_bid"]


def test_near_liquidation_prices_near_fair_value_and_long_lived_lower() -> None:
    """A fund about to liquidate prices near fair value; a long-lived one lower."""
    fv = {"point": 100.0, "p10": 99.0, "p90": 101.0}
    old = quote(PACE, fv, 0.0, 9.8, 0.16, 0.001)["price_mid"]
    young = quote(PACE, fv, 0.0, 2.0, 0.16, 0.001)["price_mid"]
    assert old / 100 > 0.95 > young / 100


def test_premium_when_assets_outgrow_the_required_return() -> None:
    fv = {"point": 100.0, "p10": 99.0, "p90": 101.0}
    assert quote(PACE, fv, 0.0, 5.0, 0.06, 0.001)["price_mid"] > 100.0


def test_fallback_prices_a_fund_that_has_never_traded() -> None:
    rows = pd.DataFrame(
        {
            "strategy": ["buyout", "venture"],
            "hy": [0.035, 0.18],
            "listed_discount": [np.nan, np.nan],
        }
    )
    r, sd = Fallback().predict(rows, pd.Series([0.10, 0.12]))
    assert r[0] == pytest.approx(0.10 + 0.0241)
    assert r[1] == pytest.approx(0.12 + 0.0509 + 1.08 * (0.18 - 0.035))
    q = quote(PACE, {"point": 100.0, "p10": 90.0, "p90": 110.0}, 20.0, 4.0, r[0], sd[0])
    assert np.isfinite(q["price_mid"]) and q["price_mid"] < 100.0
