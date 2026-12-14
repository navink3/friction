"""Stakes take their share of fund value, in their own reporting currency."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pe_model.backtest.interface import POINT
from pe_model.layer1.holdings.common import conv
from pe_model.layer1.stake import stake_values
from pe_model.store import PointInTimeStore
from pe_model.synth.generate import generate_profile


def test_stake_values_follow_share_and_live_fx() -> None:
    d = generate_profile("small", 7)
    snap = PointInTimeStore(d.tables).as_known("2018-06-29 21:00+00:00")
    stakes = d.tables["stakes"]
    funds = d.tables["funds"].set_index("fund_id")
    fv = pd.DataFrame(
        {POINT: 1000.0, "p10": 900.0, "p90": 1100.0}, index=pd.Index(funds.index, name="fund_id")
    )
    out = stake_values(snap, fv)
    known = snap.latest("stakes")
    assert set(out.index) == set(known.stake_id)
    foreign = out[out.currency != out.fund_currency]
    assert len(foreign) > 0
    row = foreign.iloc[0]
    fx = conv(snap, row.fund_currency, row.currency, snap.at)
    assert row[POINT] == pytest.approx(1000.0 * row.share * fx)
    truth_share = d.truth["stakes"].set_index("stake_id")["share"]
    by_account = out[out.share_source == "capital_account"]
    np.testing.assert_allclose(
        by_account.share.to_numpy(),
        (
            truth_share.reindex(by_account.index)
            * funds.fund_size.reindex(by_account.fund_id).to_numpy()
            / funds.fund_size.reindex(by_account.fund_id).to_numpy()
        ).to_numpy(),
        rtol=1e-6,
    )
    assert (out["unfunded"].dropna() >= 0).all()
    del stakes
