"""SHAP values plus the base value equal each prediction, for every tree
and network rung the ladder can choose."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from pe_model.evaluate import explain as E
from pe_model.evaluate.datasets import LadderData, Windows
from pe_model.ml.ladder import build, settings

FEATURES = ["a", "b", "c"]
MONO = [1, -1, 0]


def _xy(n: int = 300, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    y = 2 * x[:, 0] - x[:, 1] + 0.5 * x[:, 0] * x[:, 2] + rng.normal(0, 0.2, n)
    return x, y


@pytest.mark.parametrize("rung", ["tree", "bagging", "forest", "boosting"])
def test_tree_rungs_add_up_to_the_prediction(rung: str) -> None:
    x, y = _xy()
    model = build(rung, settings()[rung], MONO).fit(x, y)
    values, base = E.explain(rung, model, x[:25], x, FEATURES)
    assert list(values.columns) == FEATURES
    assert E.additivity_error(values, base, model.predict(x[:25])) < 1e-6


def test_the_strongest_feature_has_the_largest_values() -> None:
    x, y = _xy()
    model = build("forest", settings()["forest"], MONO).fit(x, y)
    values, _ = E.explain("forest", model, x, x, FEATURES)
    assert values.abs().mean().idxmax() == "a"


def test_a_boosting_fallback_is_all_base() -> None:
    x, y = _xy(n=10)
    model = build("boosting", settings()["boosting"], MONO).fit(x, y)
    assert model.fallback_
    values, base = E.explain("boosting", model, x, x, FEATURES)
    assert (values.to_numpy() == 0).all()
    assert E.additivity_error(values, base, model.predict(x)) < 1e-12


@pytest.mark.slow
def test_the_network_adds_up_to_the_prediction() -> None:
    x, y = _xy(n=200)
    net = {**settings()["network"], "hidden": [8], "epochs": 10, "seeds": 1}
    model = build("network", net, MONO).fit(x, y)
    values, base = E.explain("network", model, x[:5], x, FEATURES)
    assert E.additivity_error(values, base, model.predict(x[:5])) < 1e-4


def test_a_linear_rung_is_refused() -> None:
    with pytest.raises(ValueError, match="not a tree or network"):
        E.explain("ols", None, np.zeros((1, 3)), np.zeros((1, 3)), FEATURES)


def _ladder(n: int = 600) -> LadderData:
    x, y = _xy(n)
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(x, columns=FEATURES).assign(sector=rng.choice(["s1", "s2"], n))
    as_of = pd.Series(pd.Timestamp("2014-01-01", tz="UTC") + pd.to_timedelta(np.arange(n) * 5, "D"))
    groups = pd.Series(rng.integers(0, 120, n).astype(str))
    return LadderData("toy", frame, y, groups, FEATURES, ["sector"], MONO, as_of)


def test_explain_ladder_explains_the_chosen_rung(monkeypatch: pytest.MonkeyPatch) -> None:
    import pe_model.evaluate.explain as module

    real = module.climb

    def forest_wins(*a: Any, **kw: Any) -> Any:
        r = real(*a, **kw)
        r.chosen = "forest"
        return r

    monkeypatch.setattr(module, "climb", forest_wins)
    w = Windows(
        pd.Timestamp("2020-01-01", tz="UTC"),
        pd.Timestamp("2021-01-01", tz="UTC"),
        pd.Timestamp("2021-04-01", tz="UTC"),
    )
    r = E.explain_ladder(_ladder(), w)
    assert r["chosen"] == "forest" and r["explained"] is True
    assert r["rows"] == len(r["values"]) > 0
    assert r["additivity_error"] < 1e-6
    assert next(iter(r["mean_abs_shap"])) == "a"
    assert {"group", "as_of", "base", "prediction", "shap.a"} <= set(r["values"].columns)


def test_explain_ladder_says_when_the_choice_is_linear(monkeypatch: pytest.MonkeyPatch) -> None:
    import pe_model.evaluate.explain as module

    class Chosen:
        chosen = "ols"

    monkeypatch.setattr(module, "climb", lambda *a, **kw: Chosen())
    w = Windows(
        pd.Timestamp("2020-01-01", tz="UTC"),
        pd.Timestamp("2021-01-01", tz="UTC"),
        pd.Timestamp("2021-04-01", tz="UTC"),
    )
    r = E.explain_ladder(_ladder(), w)
    assert r == {"chosen": "ols", "explained": False, "reason": "not a tree or network rung"}
