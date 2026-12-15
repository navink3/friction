"""Holdings-level tests, exits as truth and ablations, against hand-computed
values on small fixtures."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from friction.contract.tables import coerce
from friction.layer1 import unsmooth as U
from friction.run.ablations import NoPooling, NoUnsmoothing, loss_table
from friction.run.holdings import (
    cumulative_difference,
    exit_events,
    exit_summary,
    multiples_walk,
    oos_r2,
    split_errors,
    truncated_sd,
)
from friction.store import PointInTimeStore
from friction.synth.generate import generate_profile


def ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


def test_oos_r2_against_the_benchmark() -> None:
    y = np.array([1.0, 2.0, 3.0])
    assert oos_r2(y, np.array([1.0, 2.0, 4.0]), np.array([2.0, 2.0, 2.0])) == pytest.approx(0.5)
    assert oos_r2(y, y, np.array([2.0, 2.0, 2.0])) == 1.0


def test_cumulative_difference_sums_the_gain_by_date() -> None:
    e = pd.DataFrame(
        {
            "as_of": [ts("2020-03-31"), ts("2020-03-31"), ts("2020-06-30")],
            "model": [0.1, -0.2, 0.5],
            "benchmark": [0.3, 0.3, -0.1],
        }
    )
    cum = cumulative_difference(e)
    # 2020Q1: (0.3 - 0.1) + (0.3 - 0.2) = 0.3; 2020Q2: 0.1 - 0.5 = -0.4, running -0.1.
    assert cum.tolist() == pytest.approx([0.3, -0.1])


def test_truncated_sd_drops_both_tails() -> None:
    e = np.array([-10.0, 1, 2, 3, 4, 5, 10])
    # Quantiles 0.2 and 0.8 of seven values: 1.2 and 4.8, so the core is 2, 3, 4.
    assert truncated_sd(e, 0.2) == pytest.approx(1.0)
    assert truncated_sd(e, 0.0) == pytest.approx(float(np.std(e, ddof=1)))


def test_split_errors_by_group() -> None:
    df = pd.DataFrame(
        {
            "model": [0.1, -0.2, 0.3, -0.4, 0.5, -0.6],
            "benchmark": [0.2] * 6,
            "log_revenue": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "sector": ["a", "a", "b", "b", "b", "b"],
            "margin": [0.1, -0.1, 0.1, 0.1, -0.2, 0.3],
            "seen": [True, True, False, True, False, True],
        }
    )
    s = split_errors(df)
    assert s["sector"]["a"]["model"] == pytest.approx(0.15)
    assert s["profit"]["loss-making"]["model"] == pytest.approx(0.35)  # |-0.2| and |0.5|
    assert s["company"]["unseen"]["n"] == 2 and s["size"]["small"]["n"] == 2


def test_exits_imply_the_whole_position_and_score_by_lag() -> None:
    real = coerce(
        "realisations",
        pd.DataFrame(
            {
                "fund_id": ["F1", "F1"],
                "company_id": ["C1", "C2"],
                "proceeds": [50.0, 80.0],
                "share_sold": [0.5, None],
                "currency": ["USD", "USD"],
                "as_of": [ts("2020-06-30"), ts("2020-09-30")],
                "known_at": [ts("2020-07-15"), ts("2020-10-15")],
            }
        ),
    )
    ev = exit_events(PointInTimeStore({"realisations": real}), ts("2021-01-01"))
    assert ev.set_index("company_id")["implied_value"].to_dict() == {"C1": 100.0, "C2": 80.0}
    scores = pd.DataFrame(
        {
            "fund_id": ["F1"] * 4,
            "company_id": ["C1", "C1", "C2", "C2"],
            "exit_at": [ts("2020-06-30")] * 2 + [ts("2020-09-30")] * 2,
            "lag": [1] * 4,
            "method": ["model", "mark", "model", "mark"],
            "log_error": [0.1, -0.3, -0.2, -0.5],
        }
    )
    s = exit_summary(scores)["lag 1"]
    assert s["mae_model"] == pytest.approx(0.15) and s["mae_mark"] == pytest.approx(0.4)
    assert s["mean_mark"] == pytest.approx(-0.4)


def test_loss_table_compares_on_common_events() -> None:
    keys = {"fund_id": ["A", "B", "C"], "as_of": [ts("2020-03-31")] * 3, "segment": ["test"] * 3}
    base = pd.DataFrame({**keys, "abs_err": [0.1, 0.2, 0.3]})
    variant = pd.DataFrame({**keys, "abs_err": [0.2, 0.4, 0.6]}).iloc[:2]
    t = loss_table(base, {"no-x": variant}).iloc[0]
    assert t["n"] == 2 and t["loss"] == pytest.approx(0.15)


@pytest.fixture(scope="module")
def store() -> PointInTimeStore:
    return PointInTimeStore(generate_profile("small", 7).tables)


@pytest.mark.slow
def test_each_ablation_switches_off_its_signal(store: PointInTimeStore) -> None:
    snap = store.as_known(ts("2018-06-30 21:00"))
    plain = NoUnsmoothing()
    plain.fit(snap, None)
    assert plain.top.smoothing and all(m == U.IDENTITY for m in plain.top.smoothing.values())
    assert all(np.allclose(w, [1, 0, 0]) for w in plain.obs_weights.values())
    alone = NoPooling()
    alone.fit(snap, None)
    assert alone.top.betas is not None and alone.top.betas.strategy_coef == {}
    assert len(alone.top.betas.coef) > 0, "funds with their own history keep their betas"


@pytest.mark.slow
def test_the_multiples_walk_scores_new_rows_out_of_sample(store: PointInTimeStore) -> None:
    """Rows first known in the quarter after each fit: listed results, which arrive weeks
    after the period they describe, and private deals."""
    e = multiples_walk(store, ts("2016-12-31 21:00"), ts("2017-06-30 21:00"))
    assert set(e["private"]) == {0.0, 1.0}
    assert np.isfinite(e[["model", "benchmark"]].to_numpy()).all()
    assert e.loc[e["private"] == 0, "seen"].all(), "listed companies were seen before"
    known = store.as_known(ts("2016-12-31 21:00")).latest("listed_company_fundamentals")
    assert not e.loc[e["private"] == 0, "as_of"].isin(set(known["as_of"])).all()


@pytest.mark.slow
def test_exits_are_scored_against_model_and_mark(store: PointInTimeStore) -> None:
    from friction.run.holdings import exit_scores

    ev = exit_events(store, ts("2016-01-01"))
    ev = ev[ev["as_of"] >= ts("2014-01-01")].head(6)
    s = exit_scores(store, ev, lags=(1,))
    assert set(s["method"]) == {"model", "mark"}
    assert (s["valued_at"] < s["exit_at"]).all()
    assert s.groupby("method")["log_error"].apply(lambda x: x.notna().mean()).min() > 0.5
    assert "lag 1" in exit_summary(s)
