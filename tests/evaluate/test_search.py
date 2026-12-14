"""The hyperparameter search finds a planted best setting, prefers the
simplest setting within one standard error, never lets the inner search see an outer
test fold, and gives identical output on two runs."""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import pytest

from pe_model.backtest.splits import grouped_folds
from pe_model.evaluate import search as S
from pe_model.evaluate.datasets import LadderData, Windows, ladder_datasets, windows
from pe_model.ml.ladder import rungs
from pe_model.store import PointInTimeStore
from pe_model.synth.generate import generate_profile


def _data(n: int = 300, seed: int = 0, slope: float = 3.0) -> LadderData:
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({"a": rng.normal(size=n), "id": np.arange(n, dtype=float)})
    y = slope * x["a"].to_numpy() + rng.normal(0, 0.1, n)
    groups = pd.Series(rng.integers(0, 60, n).astype(str))
    as_of = pd.Series(pd.Timestamp("2015-01-01", tz="UTC") + pd.to_timedelta(np.arange(n), "D"))
    return LadderData("toy", x, y, groups, ["a", "id"], [], [0, 0], as_of)


class Scale:
    """Predicts k times the first input: the planted best is k equal to the true slope."""

    def __init__(self, k: float) -> None:
        self.k = k

    def fit(self, x: np.ndarray, y: np.ndarray) -> Scale:
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.k * x[:, 0]


def scale_builder(name: str, settings: Mapping[str, Any], monotone: Sequence[int]) -> Scale:
    return Scale(settings.get("k", 1.0))


SPACE = {"k": [1.0, 2.0, 3.0, 4.0, 5.0]}


def test_the_search_finds_a_planted_best_setting() -> None:
    d = _data()
    r = S.search_rung("tree", d, _data(seed=1), space=SPACE, builder=scale_builder)
    assert r["tuned"] == {"k": 3.0}
    assert r["method"] == "grid" and r["settings_scored"] == 5
    assert all(f["chosen"] == {"k": 3.0} for f in r["nested"]["folds"])
    assert r["nested"]["tuned_beats_frozen"] is True  # the frozen setting is k = 1
    assert r["validation"]["tuned_beats_frozen"] is True
    assert r["eligible"] is True


def test_no_setting_is_eligible_when_the_frozen_one_is_already_best() -> None:
    d = _data(slope=1.0)
    r = S.search_rung("tree", d, _data(seed=1, slope=1.0), space=SPACE, builder=scale_builder)
    assert r["tuned"] == {"k": 1.0}
    assert r["eligible"] is False


def test_the_inner_search_never_sees_its_outer_test_fold(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[set[float]] = []
    original = S.score_settings

    def spy(name: str, settings: Any, space: Any, x: np.ndarray, *args: Any, **kw: Any) -> Any:
        seen.append(set(x[:, 1]))
        return original(name, settings, space, x, *args, **kw)

    monkeypatch.setattr(S, "score_settings", spy)
    d = _data()
    S.search_rung("tree", d, None, space=SPACE, builder=scale_builder)
    sc = S._cfg()["search"]
    outer = list(grouped_folds(d.groups, k=int(sc["outer_folds"]), seed=int(sc["seed"])))
    assert len(seen) == len(outer) + 1  # one inner search per outer fold, then all rows
    for ids, (_, te) in zip(seen, outer, strict=False):
        assert not ids & set(d.x["id"].iloc[te])
    assert seen[-1] == set(d.x["id"])


def test_the_one_standard_error_rule_by_hand() -> None:
    t = pd.DataFrame({"mae": [1.0, 1.05, 0.9], "se": [0.1, 0.1, 0.2], "complexity": [0, 1, 3]})
    assert S.one_se_choice(t) == 0  # all within 0.9 + 0.2; the simplest wins
    t = pd.DataFrame({"mae": [1.5, 0.9, 0.92], "se": [0.1, 0.05, 0.0], "complexity": [0, 2, 1]})
    assert S.one_se_choice(t) == 2  # 1.5 is outside 0.95; of the rest, complexity 1
    t = pd.DataFrame({"mae": [0.95, 0.9], "se": [0.0, 0.05], "complexity": [1, 1]})
    assert S.one_se_choice(t) == 1  # equal complexity: the lower error


def test_grid_and_random_settings() -> None:
    space = S._cfg()["search"]["space"]
    method, grid = S.candidates(space["tree"], 60, 40, 0)
    assert method == "grid" and len(grid) == 20
    expected = [
        dict(zip(space["tree"], v, strict=True)) for v in itertools.product(*space["tree"].values())
    ]
    assert grid == expected
    method, drawn = S.candidates(space["boosting"], 60, 40, 0)
    assert method == "random" and len(drawn) == 40
    assert len({tuple(d.values()) for d in drawn}) == 40
    assert S.candidates(space["boosting"], 60, 40, 0)[1] == drawn
    assert S.candidates(space["boosting"], 60, 40, 1)[1] != drawn


def test_complexity_is_the_total_position() -> None:
    space = {"a": [10, 5, 1], "h": [[8], [16, 8]]}
    assert S.complexity({"a": 10, "h": [8]}, space) == 0
    assert S.complexity({"a": 1, "h": (16, 8)}, space) == 3


def test_frozen_settings_build_the_ladders_own_models() -> None:
    rng = np.random.default_rng(4)
    x = rng.normal(size=(300, 3))
    y = x @ [1.0, -0.5, 0.2] + rng.normal(0, 0.3, 300)
    mono = [1, 0, -1]
    ladder = {r.name: r.make for r in rungs(mono, 300)}
    for name in ("tree", "bagging", "forest", "boosting"):
        mine = S.build(name, S.frozen(name), mono).fit(x, y).predict(x)
        theirs = ladder[name]().fit(x, y).predict(x)
        assert np.array_equal(mine, theirs), name


def test_frozen_network_settings_match_the_ladder() -> None:
    from pe_model.ml.network import FeedForwardEnsemble

    assert vars(S.build("network", S.frozen("network"), [0])) == vars(FeedForwardEnsemble())


def test_two_runs_give_identical_output() -> None:
    d = _data(n=240)
    space = {"min_samples_leaf": [50, 20, 5], "max_depth": [2, None]}
    a = S.search_rung("tree", d, _data(n=80, seed=2), space=space)
    b = S.search_rung("tree", d, _data(n=80, seed=2), space=space)
    assert a == b


def test_too_few_rows_is_not_testable() -> None:
    w = Windows(
        pd.Timestamp("2016-01-01", tz="UTC"),
        pd.Timestamp("2017-01-01", tz="UTC"),
        pd.Timestamp("2017-04-01", tz="UTC"),
    )
    r = S.search_ladder(_data(n=20), w)
    assert "training rows" in r["not_testable"]


@pytest.mark.slow
def test_search_runs_on_synthetic_ladder_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = S._cfg()
    small_space = {
        "tree": {"min_samples_leaf": [50, 20], "max_depth": [3, None]},
        "bagging": {"n_estimators": [10], "min_samples_leaf": [20, 10], "max_samples": [1.0]},
        "forest": {"n_estimators": [20], "min_samples_leaf": [10, 5], "max_features": [1.0]},
        "boosting": {
            "n_estimators": [50, 100],
            "learning_rate": [0.05],
            "num_leaves": [7],
            "min_child_samples": [20],
            "subsample": [1.0],
            "reg_lambda": [0.0],
        },
    }
    patched = {**cfg, "search": {**cfg["search"], "space": small_space}}
    monkeypatch.setattr(S, "_cfg", lambda: patched)
    store = PointInTimeStore(generate_profile("small", 7).tables)
    w = windows(store)
    data = ladder_datasets(store.as_known(w.lock))
    assert data, "the small synthetic profile has a ladder table"
    out = S.search_all(data, w)
    for name, r in out.items():
        if "not_testable" in r:
            continue
        assert set(r["rungs"]) == {"tree", "bagging", "forest", "boosting"}, name
        for rr in r["rungs"].values():
            assert rr["nested"]["mae_tuned"] > 0 and isinstance(rr["eligible"], bool)


def test_the_search_offers_the_network_a_huber_loss() -> None:
    """D-40: MAE as frozen, or Huber; nothing else about the network changes."""
    from pe_model.evaluate.nets import HuberEnsemble
    from pe_model.ml.network import FeedForwardEnsemble

    space = S._cfg()["search"]["space"]["network"]
    assert space["loss"] == ["mae", "huber"]  # the frozen loss is the simpler setting
    assert S.frozen("network")["loss"] == "mae"

    frozen = S.frozen("network")
    huber = S.build("network", {**frozen, "loss": "huber"}, [0])
    assert isinstance(huber, HuberEnsemble)
    same = vars(FeedForwardEnsemble())
    assert {k: v for k, v in vars(huber).items() if k != "delta"} == same
    assert huber.delta == S._cfg()["search"]["huber_delta"]
    with pytest.raises(ValueError, match="unknown network loss"):
        S.build("network", {**frozen, "loss": "squared"}, [0])


@pytest.mark.slow
def test_the_huber_network_trains_on_huber_loss() -> None:
    from pe_model.evaluate.nets import HuberEnsemble

    rng = np.random.default_rng(5)
    x = rng.normal(size=(200, 3))
    y = x @ [1.0, -0.5, 0.2] + rng.normal(0, 0.1, 200)
    m = HuberEnsemble(hidden=(8,), epochs=30, patience=30, seeds=2).fit(x, y)
    assert all(type(member.loss).__name__ == "Huber" for member in m.members)
    assert np.corrcoef(m.predict(x), y)[0, 1] > 0.8
