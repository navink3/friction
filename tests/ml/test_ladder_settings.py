"""D-32: the ladder's settings move to config/ml.yaml without changing a single prediction.

`ladder-v2.npz` holds the out-of-sample predictions of every rung under the v2 freeze, on a
fixed input. It was written once, before the settings moved, and is
never rewritten: if this test fails, the ladder no longer reproduces spec-frozen-v2.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from friction.ml.ladder import climb, rungs
from friction.ml.network import FeedForwardEnsemble

FIXTURE = Path(__file__).parent / "fixtures" / "ladder-v2.npz"
NUMERIC = ["growth", "margin", "log_revenue", "y10", "private"]
MONOTONE = [1, 1, 0, -1, 0]


def ladder_inputs() -> tuple[pd.DataFrame, np.ndarray, pd.Series]:
    rng = np.random.default_rng(20261205)
    n = 400
    x = pd.DataFrame(
        {
            "growth": rng.normal(0.1, 0.2, n),
            "margin": rng.normal(0.2, 0.1, n),
            "log_revenue": rng.normal(18.0, 1.0, n),
            "y10": rng.normal(0.03, 0.01, n),
            "private": (rng.random(n) < 0.2).astype(float),
            "sector": rng.choice(["a", "b", "c"], n),
            "period": rng.integers(2010, 2020, n),
        }
    )
    y = (
        1.0
        + 2.0 * x["growth"]
        + 3.0 * x["margin"]
        - 10.0 * x["y10"]
        + 0.1 * (x["log_revenue"] - 18.0)
        + 0.5 * np.tanh(4 * x["growth"]) * x["margin"]
        + rng.normal(0, 0.3, n)
    ).to_numpy()
    groups = pd.Series(rng.integers(0, 60, n).astype(str))
    return x, y, groups


def _run() -> dict[str, np.ndarray]:
    x, y, groups = ladder_inputs()
    res = climb(x, y, groups, NUMERIC, ["sector", "period"], MONOTONE)
    out = {c: res.oos[c].to_numpy() for c in res.oos.columns}
    out["_chosen"] = np.array(res.chosen)
    return out


def write_fixture() -> None:  # pragma: no cover - run once, before the settings moved
    FIXTURE.parent.mkdir(exist_ok=True)
    np.savez_compressed(FIXTURE, **_run())


def test_ladder_predictions_equal_the_v2_freeze() -> None:
    saved = np.load(FIXTURE)
    now = _run()
    assert sorted(now) == sorted(saved.files)
    assert str(now["_chosen"]) == str(saved["_chosen"])
    for name in saved.files:
        if name != "_chosen":
            np.testing.assert_allclose(now[name], saved[name], rtol=1e-12, atol=1e-12)


def test_network_rung_keeps_the_v2_settings() -> None:
    """The network rung only runs above 10,000 rows, so its settings are compared, not its
    predictions: the network the ladder builds is the one v2 built with its defaults."""
    net = [r for r in rungs([0], 10_000) if r.name == "network"]
    assert len(net) == 1
    built, default = net[0].make(), FeedForwardEnsemble()
    assert vars(built) == vars(default)


def test_the_ladder_reads_its_settings_from_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """A changed value in config/ml.yaml reaches the model the ladder builds."""
    from friction.ml import ladder

    real = ladder.settings()
    changed = {
        **real,
        "tree": {"min_samples_leaf": 7},
        "forest": {**real["forest"], "n_estimators": 11},
        "ridge_alphas": {"log10_from": 0, "log10_to": 1, "n": 2},
        "lasso_n_alphas": 4,
    }
    monkeypatch.setattr(ladder, "settings", lambda: changed)
    built = {r.name: r.make() for r in ladder.rungs([0], 100)}
    assert built["tree"].min_samples_leaf == 7
    assert built["forest"].n_estimators == 11
    assert list(built["ridge"][-1].alphas) == [1.0, 10.0]
    assert built["lasso"][-1].alphas == 4
