"""Challengers to the frozen designs. A challenger with real information
is found eligible, one without is not, both are scored on the same rows, and the frozen
models are rebuilt exactly."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pe_model.evaluate import challengers as C
from pe_model.evaluate.datasets import LadderData, Windows, ladder_datasets, windows
from pe_model.evaluate.features import STAKE_EXTRA
from pe_model.ml.ladder import Rung
from pe_model.store import PointInTimeStore
from pe_model.synth.generate import generate_profile

W = Windows(
    pd.Timestamp("2016-01-01", tz="UTC"),
    pd.Timestamp("2018-01-01", tz="UTC"),
    pd.Timestamp("2018-04-01", tz="UTC"),
)


def light(monotone: Sequence[int], n_rows: int) -> list[Rung]:
    """Two quick rungs standing in for the frozen ladder."""
    return [
        Rung("ols", LinearRegression),
        Rung("ridge", lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=[0.01, 1.0]))),
    ]


@pytest.fixture(autouse=True)
def quick_ladder(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    if "slow" not in request.keywords:
        monkeypatch.setattr(C, "rungs", light)


def _dates(n: int, rng: np.random.Generator) -> pd.Series:
    train = pd.date_range("2010-03-31", "2015-12-31", freq="QE", tz="UTC")
    val = pd.date_range("2016-06-30", "2017-12-31", freq="QE", tz="UTC")
    pick = np.where(rng.random(n) < 0.75, rng.choice(train, n), rng.choice(val, n))
    return pd.Series(pd.DatetimeIndex(pick))


def _table(n: int = 480, seed: int = 0) -> tuple[LadderData, pd.DataFrame]:
    """A frozen design that sees `a` and `b`; the target also depends on `hidden`."""
    rng = np.random.default_rng(seed)
    d = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "hidden": rng.normal(size=n),
            "noise": rng.normal(size=n),
            "sector": rng.choice(["s1", "s2"], n),
        }
    )
    d["period"] = 0
    y = (d["a"] + 0.5 * d["b"] + 2.0 * d["hidden"] + rng.normal(0, 0.1, n)).to_numpy()
    groups = pd.Series(rng.integers(0, 60, n).astype(str))
    data = LadderData(
        "t", d[["a", "b", "sector", "period"]], y, groups, ["a", "b"], ["sector"], [0, 0],
        _dates(n, rng),
    )  # fmt: skip
    return data, d


def _alt(data: LadderData, d: pd.DataFrame, extra: str) -> LadderData:
    x = d[["a", "b", extra, "sector", "period"]]
    return LadderData(
        "alt", x, data.y, data.groups, ["a", "b", extra], ["sector"], [0, 0, 0], data.as_of
    )


def test_a_feature_with_information_makes_the_challenger_eligible() -> None:
    data, d = _table()
    base = C.frozen_fit(data, W)
    r = C.compare(base, _alt(data, d, "hidden"), C.imputed_rungs)
    assert r["n_train"] == int(base.train_mask.sum())
    assert r["n_validation"] == int(base.validation_mask.sum())
    assert r["cross_validated"]["challenger_beats_frozen"] is True
    assert r["validation"]["mae_challenger"] < 0.5 * r["validation"]["mae_frozen"]
    assert r["eligible"] is True


def test_a_feature_without_information_is_not_eligible() -> None:
    data, d = _table()
    r = C.compare(C.frozen_fit(data, W), _alt(data, d, "noise"), C.imputed_rungs)
    assert r["validation"]["challenger_beats_frozen"] is False
    assert r["eligible"] is False


def test_missing_values_in_a_challenger_feature_are_handled() -> None:
    data, d = _table()
    d = d.assign(hidden=d["hidden"].where(np.arange(len(d)) % 5 != 0))
    r = C.compare(C.frozen_fit(data, W), _alt(data, d, "hidden"), C.imputed_rungs)
    assert np.isfinite(r["validation"]["mae_challenger"])
    assert r["eligible"] is True


def test_a_challenger_on_some_rows_is_scored_against_the_same_rows() -> None:
    data, d = _table()
    base = C.frozen_fit(data, W)
    keep = (d["a"] > 0).to_numpy()
    rows = np.flatnonzero(keep)
    sub = data.subset(keep)
    alt = LadderData(
        "alt", d.loc[keep, ["a", "b", "hidden", "sector", "period"]].reset_index(drop=True),
        sub.y, sub.groups, ["a", "b", "hidden"], ["sector"], [0, 0, 0], sub.as_of,
    )  # fmt: skip
    r = C.compare(base, alt, C.imputed_rungs, rows)
    assert r["n_validation"] == int((base.validation_mask & keep).sum())
    frozen_err = base.validation_pred - base.validation.y
    on_rows = keep[base.validation_mask]
    assert r["validation"]["mae_frozen"] == pytest.approx(np.abs(frozen_err[on_rows]).mean())
    cv = np.abs(base.cv_errors[keep[base.train_mask]]).mean()
    assert r["cross_validated"]["mae_frozen"] == pytest.approx(cv)


def test_too_few_training_rows_are_not_testable() -> None:
    data, d = _table(n=60)
    with pytest.raises(ValueError, match="training rows"):
        C.frozen_fit(data.subset(np.arange(60) < 12), W)
    base = C.frozen_fit(data, W)
    few = np.flatnonzero(np.arange(60) < 12)
    sub = _alt(data, d, "hidden").subset(np.arange(60) < 12)
    assert "not_testable" in C.compare(base, sub, C.imputed_rungs, few)


def test_quantile_rungs_transform_the_levels_only() -> None:
    rng = np.random.default_rng(1)
    x = np.column_stack([np.exp(rng.normal(size=300) * 2), rng.normal(5, 3, 300)])
    made = {r.name: r.make for r in C.quantile_rungs([0], [0, 0], 300)}
    assert set(made) == {"ridge"}  # of the light ladder, only ridge is a scaled rung
    pipe = made["ridge"]().fit(x, x[:, 1])
    z = pipe.named_steps["scale"].transform(x)
    assert abs(stats.skew(z[:, 0])) < 0.5 < abs(stats.skew(x[:, 0]))  # the level, now normal
    assert stats.spearmanr(z[:, 0], x[:, 0])[0] == pytest.approx(1.0)  # order kept
    assert z[:, 1].mean() == pytest.approx(0, abs=1e-9)  # the ratio, standardised
    assert z[:, 1].std() == pytest.approx(1, abs=1e-9)
    assert np.corrcoef(z[:, 1], x[:, 1])[0, 1] == pytest.approx(1.0)


def test_quantile_levels_win_when_the_target_follows_the_rank() -> None:
    rng = np.random.default_rng(2)
    n = 480
    level = np.exp(rng.normal(size=n) * 2.5)
    ratio = rng.normal(size=n)
    y = stats.norm.ppf(stats.rankdata(level) / (n + 1)) + 0.3 * ratio + rng.normal(0, 0.1, n)
    x = pd.DataFrame({"log_revenue": level, "growth": ratio, "sector": "s", "period": 0})
    data = LadderData(
        "multiples", x, y, pd.Series(rng.integers(0, 60, n).astype(str)),
        ["log_revenue", "growth"], ["sector"], [0, 0], _dates(n, rng),
    )  # fmt: skip
    r = C.quantile_levels("multiples", C.frozen_fit(data, W))
    assert r["levels"] == ["log_revenue"]
    assert r["rungs"]["ridge"]["eligible"] is True
    assert "not_testable" in C.quantile_levels("no such table", C.frozen_fit(data, W))


def test_ev_ebitda_uses_profitable_rows_and_the_same_error_units() -> None:
    rng = np.random.default_rng(3)
    n = 600
    margin = rng.uniform(-0.1, 0.4, n)
    growth = rng.normal(0.1, 0.1, n)
    revenue = np.exp(rng.normal(4, 1, n))
    # EV/EBITDA is flat at 10, so EV/revenue = 10 x margin: easy for one, hard for the other.
    ebitda = margin * revenue
    ev = np.where(margin > 0, 10 * ebitda, 2 * revenue) * np.exp(rng.normal(0, 0.02, n))
    table = pd.DataFrame({"ebitda": ebitda, "ev": ev})
    x = pd.DataFrame({"growth": growth, "margin": margin, "sector": "s", "period": 0})
    data = LadderData(
        "multiples", x, np.log(ev / revenue), pd.Series(rng.integers(0, 80, n).astype(str)),
        ["growth", "margin"], ["sector"], [1, 1], _dates(n, rng),
    )  # fmt: skip
    base = C.frozen_fit(data, W)
    r = C.ev_ebitda(base, table)
    profitable = margin > 0
    assert r["n_train"] == int((base.train_mask & profitable).sum())
    assert r["validation"]["mae_challenger"] < 0.05  # log(10) is constant
    assert r["validation"]["mae_frozen"] > 2 * r["validation"]["mae_challenger"]
    assert r["eligible"] is True
    few = C.ev_ebitda(base, table.assign(ebitda=np.where(np.arange(n) < 50, 1.0, -1.0)))
    assert few == {"not_testable": "50 profitable company-periods; needs 200"}


def _trades(n: int = 200, seed: int = 0, signal: float = 0.0) -> pd.DataFrame:
    from pe_model.layer2.features import NUMERIC, STRATEGIES

    rng = np.random.default_rng(seed)
    d = pd.DataFrame({c: rng.normal(size=n) for c in NUMERIC})
    d["strategy"] = rng.choice(STRATEGIES, n)
    d["trade_id"] = [f"T{i}" for i in range(n)]
    d["fund_id"] = "F0"
    d["as_of"] = pd.date_range("2012-01-31", periods=n, freq="7D", tz="UTC")
    d["known_at"] = d["as_of"]
    d["extra"] = rng.normal(size=n)
    d["implied_return"] = 0.15 + 0.02 * d["hy"] + signal * d["extra"] + rng.normal(0, 0.01, n)
    return d


def test_the_ridge_baseline_is_rebuilt_exactly() -> None:
    from pe_model.layer2.features import NUMERIC
    from pe_model.layer2.required_return import Ridge

    d = _trades()
    tr, va = d.iloc[:150], d.iloc[150:]
    frozen = Ridge().fit(tr).predict(va)[0]
    assert np.allclose(C._ridge(tr, va, NUMERIC), frozen)


def test_stake_features_with_information_are_eligible(monkeypatch: pytest.MonkeyPatch) -> None:
    def extras(snap: Any, labels: pd.DataFrame) -> pd.DataFrame:
        x = pd.DataFrame(np.nan, index=labels.index, columns=STAKE_EXTRA)
        x["concentration"] = labels["extra"].to_numpy()
        return x

    monkeypatch.setattr(C, "stake_extras", extras)
    snap = type("Snap", (), {"at": pd.Timestamp("2030-01-01", tz="UTC")})()
    r = C.layer2_features(snap, _trades(signal=0.03))
    assert set(r["models"]) == {"ridge"}  # the boosted model joins only above its trade gate
    assert r["share_present"]["concentration"] == 1.0
    assert r["share_present"]["manager_tvpi"] == 0.0
    assert r["models"]["ridge"]["eligible"] is True and r["eligible"] is True
    none = C.layer2_features(snap, _trades(signal=0.0))
    assert none["eligible"] is False
    assert C.layer2_features(snap, _trades(n=20)) == {
        "not_testable": "20 labelled trades; needs 40"
    }
    assert C.layer2_features(snap, _trades().iloc[:0]) == {"not_testable": "no labelled trades"}


def test_only_trades_known_at_the_snapshot_are_used(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, int] = {}

    def extras(snap: Any, labels: pd.DataFrame) -> pd.DataFrame:
        seen["n"] = len(labels)
        return pd.DataFrame(np.nan, index=labels.index, columns=STAKE_EXTRA)

    monkeypatch.setattr(C, "stake_extras", extras)
    d = _trades()
    snap = type("Snap", (), {"at": pd.Timestamp(d["known_at"].iloc[119])})()
    r = C.layer2_features(snap, d)
    assert seen["n"] == 120 and r["n_train"] + r["n_validation"] == 120


@pytest.mark.slow
def test_the_challengers_run_on_synthetic_data() -> None:
    store = PointInTimeStore(generate_profile("small", 7).tables)
    w = windows(store)
    snap = store.as_known(w.lock)
    data = ladder_datasets(snap)["multiples"]
    r = C.company_challengers(snap, "multiples", data, w)
    assert set(r) == {"frozen", "quantile_levels", "full_features", "ev_ebitda"}
    assert r["frozen"]["chosen"] in r["frozen"]["cv_mae"]
    assert set(r["quantile_levels"]["rungs"]) == {"ridge", "lasso", "elastic_net"}
    full = r["full_features"]
    assert full["features"] > len(data.numeric)
    assert full["n_train"] == int((w.label(data.as_of) == "train").sum())
    assert 0 < full["share_present"]["leverage"] < 1  # private deals report no debt
    for part in (full, r["ev_ebitda"]):
        assert isinstance(part["eligible"], bool)
        assert np.isfinite(part["validation"]["mae_challenger"])
