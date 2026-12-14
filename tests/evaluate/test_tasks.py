"""D-38: the exit classifier's exit-prospect features match hand counts and use
only what was known at each row's moment."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from pe_model.evaluate import tasks as K
from pe_model.store import assert_no_lookahead
from pe_model.synth.generate import generate_profile


def _t(day: str) -> pd.Timestamp:
    return pd.Timestamp(day, tz="UTC")


class _Snap:
    """Two managers. M1 (funds F1, F2) reports three holdings and sells two; M2 (F3)
    reports one and writes it off."""

    def latest(self, name: str) -> pd.DataFrame:
        if name == "funds":
            return pd.DataFrame({"fund_id": ["F1", "F2", "F3"], "manager_id": ["M1", "M1", "M2"]})
        assert name == "realisations"
        return pd.DataFrame(
            {
                "fund_id": ["F1", "F1", "F2", "F3"],
                "company_id": ["a", "b", "c", "d"],
                "known_at": [
                    _t("2020-06-30"),
                    _t("2020-09-30"),
                    _t("2021-03-31"),
                    _t("2020-06-30"),
                ],
                "share_sold": [1.0, 0.4, np.nan, 1.0],  # b is a partial sale
                "exit_type": ["trade_sale", "trade_sale", "ipo", "write_off"],
            }
        )


def _rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "fund_id": ["F1", "F1", "F2", "F1", "F2", "F3"],
            "company_id": ["a", "b", "c", "b", "c", "d"],
            "t": [
                _t("2020-03-31"),
                _t("2020-03-31"),
                _t("2020-06-30"),
                _t("2020-12-31"),
                _t("2021-09-30"),
                _t("2020-03-31"),
            ],
        }
    )


def test_exit_record_by_hand() -> None:
    r = K._exit_record(_Snap(), _rows())  # type: ignore[arg-type]
    # M1: reported a and b by March 2020, c by June; sold a (June 2020) and c (March 2021).
    assert r["sponsor_exit_rate"].tolist() == pytest.approx([0.0, 0.0, 1 / 3, 1 / 3, 2 / 3, 0.0])
    # Full exits known in the year before, any manager, write-offs and partial sales left out.
    assert np.expm1(r["exit_volume_1y"]).tolist() == pytest.approx([0, 0, 1, 1, 1, 0])


def test_exit_features_never_look_ahead() -> None:
    small = generate_profile("small", 7)

    def run(snap: Any) -> pd.DataFrame:
        task = K.exit_task(snap)
        assert isinstance(task, K.Task)
        out = task.x[K.EXIT_PROSPECTS].copy()
        out["company"] = task.groups.to_numpy()
        out["t"] = task.as_of.to_numpy()
        return out

    assert_no_lookahead(run, small.tables, [pd.Timestamp("2018-01-15", tz="UTC")])
