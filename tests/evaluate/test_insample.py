"""In-sample against out-of-sample. A model that memorises is flagged; a
well-specified one is not; every model type runs end to end on synthetic data."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

from pe_model.backtest.interface import POINT
from pe_model.evaluate import insample as I
from pe_model.evaluate.datasets import LadderData, Windows, windows
from pe_model.store import PointInTimeStore
from pe_model.synth.generate import generate_profile

sys.path.insert(0, str(Path(__file__).parents[1] / "layer2"))

T0 = pd.Timestamp("2015-01-01", tz="UTC")
W = Windows(
    pd.Timestamp("2018-01-01", tz="UTC"),
    pd.Timestamp("2020-01-01", tz="UTC"),
    pd.Timestamp("2020-04-01", tz="UTC"),
)


def _linear(n: int = 400, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray, pd.Series]:
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    y = 2 * x["a"].to_numpy() - x["b"].to_numpy() + rng.normal(0, 1.0, n)
    return x, y, pd.Series(rng.integers(0, 40, n).astype(str))


def test_overfit_flag() -> None:
    assert I.overfit(0.5, 1.0) is True
    assert I.overfit(0.9, 1.0) is False
    assert I.overfit(float("nan"), 1.0) is None


def test_a_memorising_model_is_flagged_and_a_sound_one_is_not() -> None:
    x, y, g = _linear()
    tree = I.in_out(lambda: DecisionTreeRegressor(min_samples_leaf=1), x, y, g, ["a", "b"])
    assert tree["in_sample"]["mae"] < 1e-9  # it has learned every training row by heart
    assert tree["cross_validated"]["mae"] > 0.8
    assert tree["overfit"] is True
    ols = I.in_out(LinearRegression, x, y, g, ["a", "b"])
    assert ols["overfit"] is False
    assert abs(ols["gap"]) < 0.05
    assert len(ols["folds"]) == 5 and np.isfinite(ols["cv_mae_sd"])


def test_validation_rows_are_scored_by_the_model_fitted_on_all_training_rows() -> None:
    x, y, g = _linear()
    xv, yv, _ = _linear(100, seed=1)
    r = I.in_out(LinearRegression, x, y, g, ["a", "b"], x_val=xv, y_val=yv)
    assert r["validation"]["n"] == 100
    assert r["validation"]["mae"] == pytest.approx(0.8, abs=0.15)  # noise sd 1: MAE ~ 0.8


def test_ladder_in_out_scores_every_rung_by_window() -> None:
    rng = np.random.default_rng(3)
    n = 300
    x, y, g = _linear(n, seed=3)
    x["sector"], x["period"] = rng.choice(["s1", "s2"], n), 2016
    as_of = pd.Series(T0 + pd.to_timedelta(rng.integers(0, 365 * 5, n), unit="D"))
    data = LadderData("toy", x, y, g, ["a", "b"], ["sector", "period"], [1, -1], as_of)
    r = I.ladder_in_out(data, W)
    seg = W.label(as_of)
    assert r["n_train"] == int((seg == "train").sum())
    assert r["n_validation"] == int((seg == "validation").sum())
    assert list(r["rungs"])[:3] == ["median_rule", "ols", "ridge"]
    assert {"boosting", "forest", "tree"} <= set(r["rungs"])
    assert "network" not in r["rungs"]  # below the frozen row cut-off
    assert r["rungs"]["ols"]["validation"]["n"] == r["n_validation"]


class _Exact:
    """Values each fund at its reported NAV: perfect in sample."""

    def __init__(self, walk: pd.DataFrame) -> None:
        self.truth = walk.set_index(["fund_id", "as_of"])["reported_nav"]
        self.at: pd.Timestamp | None = None

    def value(self, snap: Any, ids: list[str]) -> pd.DataFrame:
        return pd.DataFrame({POINT: [self.truth[(f, snap)] for f in ids]}, index=ids)


class _Store:
    def as_known(self, at: pd.Timestamp) -> pd.Timestamp:
        return at


def test_fund_in_out_compares_the_replay_with_the_walk_forward() -> None:
    dates = pd.date_range("2016-03-31", periods=8, freq="QE", tz="UTC")
    rows = [(f, d) for f in ("F1", "F2") for d in dates]
    walk = pd.DataFrame(rows, columns=["fund_id", "as_of"])
    walk["reported_nav"] = 100.0
    walk["commitments"] = 100.0
    walk["segment"] = ["train"] * 6 + ["validation"] * 2 + ["train"] * 6 + ["validation"] * 2
    walk["layer1.point"] = 110.0  # the walk-forward is 10% high
    r = I.fund_in_out(_Store(), walk, W.lock, ["reported_nav"], fitted=_Exact(walk))  # type: ignore[arg-type]
    tr = r["reported_nav"]["train"]
    assert tr["n"] == 12
    assert tr["in_sample_mae"] == 0.0
    assert tr["walk_forward_mae"] == pytest.approx(0.10)
    assert tr["walk_forward_mean_signed"] == pytest.approx(0.10)
    assert tr["overfit"] is True


@pytest.fixture(scope="module")
def small() -> Any:
    return generate_profile("small", 7)


@pytest.mark.slow
def test_factor_in_out_on_synthetic_data(small: Any) -> None:
    store = PointInTimeStore(small.tables)
    w = windows(store)
    assert w.validation_start < w.test_start < w.lock
    r = I.factor_in_out(store.as_known(w.lock), w)
    assert {"buyout", "venture"} <= set(r)
    b = r["buyout"]
    assert b["in_sample"]["n"] > 100 and b["validation"]["n"] > 20
    assert b["diagnostics"]["stationarity"]["return"]["verdict"] in {
        "stationary",
        "unit root",
        "inconclusive",
        "too short",
    }
    assert set(b["diagnostics"]["vif"]) <= set(b["factors"])


@pytest.mark.slow
def test_layer2_in_out_on_synthetic_trades(small: Any) -> None:
    from truth_valuer import TruthValuer

    from pe_model.layer2.labels import trade_labels

    store = PointInTimeStore(small.tables)
    labels = trade_labels(store, TruthValuer(small.truth["fund_daily"]), require_nav=False)
    at = pd.Timestamp(labels["known_at"].max()) + pd.Timedelta(days=1)
    r = I.layer2_in_out(store.as_known(at), labels, None)
    assert r["n_train"] + r["n_validation"] == len(labels)
    assert {"fallback", "hierarchical"} <= set(r["models"])
    h = r["models"]["hierarchical"]
    assert h["in_sample"]["n"] == r["n_train"] and h["validation"]["n"] == r["n_validation"]


def test_layer2_without_trades_is_not_testable() -> None:
    assert I.layer2_in_out(None, pd.DataFrame(), None)["not_testable"]  # type: ignore[arg-type]
