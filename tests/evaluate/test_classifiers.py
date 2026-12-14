"""The classifiers. Each recovers a signal planted in toy data, the
benchmarks match hand calculations, resampling never sees a validation row, and a task
too thin to score says so instead of reporting a model."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from pe_model.evaluate import classifiers as C
from pe_model.evaluate.datasets import Windows, windows
from pe_model.evaluate.tasks import Task
from pe_model.store import PointInTimeStore
from pe_model.synth.generate import generate_profile

W = Windows(
    pd.Timestamp("2018-01-01", tz="UTC"),
    pd.Timestamp("2020-01-01", tz="UTC"),
    pd.Timestamp("2020-04-01", tz="UTC"),
)


def _planted(n: int = 2000, seed: int = 0, signal: float = 1.0) -> Task:
    """A rare outcome driven by `a` and `b`; `c` is noise. Dates run 2012 to 2019."""
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.normal(size=n)})
    z = -2.5 + signal * (2.0 * x["a"] - 1.5 * x["b"])
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(float).to_numpy()
    days = rng.integers(0, 8 * 365, n)
    as_of = pd.Series(pd.Timestamp("2012-01-01", tz="UTC") + pd.to_timedelta(days, "D"))
    groups = pd.Series(rng.integers(0, 300, n).astype(str))
    return Task("planted", "toy", x, ["a", "b", "c"], y, groups, as_of, "base_rate")


@pytest.mark.slow
def test_the_ladder_recovers_a_planted_signal() -> None:
    r = C.evaluate_task(_planted(), W)
    assert "not_testable" not in r
    assert r["chosen"] != "base_rate"
    chosen = r["models"][r["chosen"]]
    assert chosen["validation"]["roc_auc"] > 0.75
    assert chosen["cross_validated"]["brier_skill"] > 0.05
    assert r["eligible"] is True
    # The base rate forecasts its own threshold, so it calls nothing positive.
    base = r["models"]["base_rate"]["cross_validated"]["confusion"]
    assert base["tp"] + base["fp"] == 0


def test_without_signal_the_base_rate_stays(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(C, "RUNGS", ["base_rate", "logit"])
    r = C.evaluate_task(_planted(signal=0.0, seed=3), W)
    assert r["chosen"] == "base_rate"
    assert r["eligible"] is False


def test_a_thin_task_is_not_testable() -> None:
    t = _planted(n=150)
    r = C.evaluate_task(t, W)
    assert "models" not in r
    assert "needs 20 cases from 20 groups and 200 rows" in r["not_testable"]


def test_positives_from_too_few_companies_are_not_testable() -> None:
    t = _planted()
    i = np.arange(len(t.y))
    t.groups = pd.Series(np.where(t.y == 1, [f"g{k % 5}" for k in i], [f"n{k % 200}" for k in i]))
    r = C.evaluate_task(t, W)
    assert r["counts"]["train_positive_groups"] == 5
    assert "from 5 groups" in r["not_testable"]


# ------------------------------------------------------------------ benchmarks


def test_group_rate_by_hand() -> None:
    x = pd.DataFrame({"grade": ["A", "A", "A", "A", "B", "B"]})
    m = C.GroupRate("grade", prior_rows=2).fit(x, np.array([1, 0, 0, 0, 1, 1]))
    p = m.proba(pd.DataFrame({"grade": ["A", "B", "C"]}))
    # base 3/6; A (1 + 2 x 0.5) / (4 + 2); B (2 + 1) / (2 + 2); unseen C the base rate
    assert p == pytest.approx([1 / 3, 0.75, 0.5])


def test_column_probability_fills_gaps_with_the_base_rate() -> None:
    m = C.ColumnProbability("pd").fit(pd.DataFrame({"pd": [0.0] * 4}), np.array([1, 0, 0, 0]))
    p = m.proba(pd.DataFrame({"pd": [0.1, np.nan, 1.5]}))
    assert p == pytest.approx([0.1, 0.25, 1.0])


def test_selection_logit_is_the_frozen_first_step() -> None:
    from pe_model.layer2.required_return import selection_model

    rng = np.random.default_rng(1)
    x = pd.DataFrame(
        {"age": rng.uniform(1, 10, 300), "log_size": rng.normal(6, 1, 300), "hy": 0.04}
    )
    y = (rng.random(300) < 0.1 + 0.03 * x["age"]).astype(int).to_numpy()
    m = C.SelectionLogit().fit(x, y)
    ref = selection_model(x.assign(traded=y))
    assert ref is not None
    assert m.proba(x) == pytest.approx(ref.predict_proba(x)[:, 1])


def test_benchmark_choice_follows_the_task() -> None:
    t = _planted()
    for kind, cls in [
        ("structural", C.ColumnProbability),
        ("grade", C.GroupRate),
        ("selection_logit", C.SelectionLogit),
        ("base_rate", C.BaseRate),
    ]:
        t.benchmark = kind
        assert isinstance(C.benchmark_model(t)(), cls)


# ---------------------------------------------------------------- resampling


def test_smote_never_sees_a_validation_row(monkeypatch: pytest.MonkeyPatch) -> None:
    from imblearn.over_sampling import SMOTE

    seen: list[np.ndarray] = []
    original = SMOTE.fit_resample

    def spy(self: Any, x: Any, y: Any) -> Any:
        seen.append(np.asarray(x)[:, -1].copy())
        return original(self, x, y)

    monkeypatch.setattr(SMOTE, "fit_resample", spy)
    cfg = C._cfg()
    monkeypatch.setattr(C, "_cfg", lambda: {**cfg, "imbalance": "smote"})
    monkeypatch.setattr(C, "RUNGS", ["base_rate", "tree"])

    t = _planted()
    t.x["row_id"] = np.arange(len(t.y), dtype=float)  # last column: passes through untouched
    t.numeric = [*t.numeric, "row_id"]
    seg = W.label(t.as_of).to_numpy()
    held_out = set(t.x.loc[seg != "train", "row_id"])

    r = C.evaluate_task(t, W)
    assert r["models"]["tree"]["validation"]["n"] == int((seg == "validation").sum())
    assert seen, "SMOTE was configured but never ran"
    for ids in seen:
        assert not held_out & set(ids)
        assert len(set(ids)) == len(ids)  # the originals only; synthetic rows come after


def test_smote_pipeline_resamples_on_fit_only(monkeypatch: pytest.MonkeyPatch) -> None:
    from imblearn.over_sampling import SMOTE

    calls = {"n": 0}
    original = SMOTE.fit_resample

    def spy(self: Any, x: Any, y: Any) -> Any:
        calls["n"] += 1
        return original(self, x, y)

    monkeypatch.setattr(SMOTE, "fit_resample", spy)
    t = _planted()
    p = C.pipeline("logit", {**C._cfg(), "imbalance": "smote"}, int(t.y.sum()))
    p.fit(t.x.to_numpy(), t.y)
    assert calls["n"] == 1
    p.predict_proba(t.x.to_numpy())
    assert calls["n"] == 1


# ------------------------------------------------------------- end to end


@pytest.fixture(scope="module")
def small() -> Any:
    return generate_profile("small", 7)


@pytest.mark.slow
def test_every_task_runs_on_synthetic_data(small: Any) -> None:
    store = PointInTimeStore(small.tables)
    w = windows(store)
    out = C.evaluate_all(store.as_known(w.lock), w)
    assert set(out) == {"write_off", "exit", "non_accrual", "down_round", "fund_trades"}
    for name, r in out.items():
        if "not_testable" in r:
            assert isinstance(r["not_testable"], str) and r["not_testable"], name
            continue
        assert r["chosen"] in r["models"], name
        for m in r["models"].values():
            assert {"in_sample", "cross_validated", "validation", "calibration"} <= set(m)
            assert set(m["cross_validated"]["confusion"]) == {"tn", "fp", "fn", "tp"}


@pytest.mark.slow
def test_the_network_rung_fits_and_predicts() -> None:
    from pe_model.evaluate.nets import ClassifierEnsemble

    t = _planted(n=600)
    m = ClassifierEnsemble(hidden=(8,), epochs=20, seeds=2).fit(t.x.to_numpy(), t.y)
    p = m.predict_proba(t.x.to_numpy())
    assert p.shape == (600, 2)
    assert np.allclose(p.sum(axis=1), 1.0)
    assert set(np.unique(m.predict(t.x.to_numpy()))) <= {0, 1}


def test_the_network_joins_only_above_the_row_cut_off() -> None:
    t = _planted()
    assert "network" not in [n for n, _ in C.rungs(t, 9999)]
    assert [n for n, _ in C.rungs(t, 10000)][-1] == "network"
