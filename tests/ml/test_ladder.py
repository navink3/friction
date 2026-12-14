"""The multiples ladder beats the practitioners' median rule out of sample."""

from __future__ import annotations

import numpy as np
import pytest

from pe_model.layer1.multiples import design, training_table
from pe_model.ml.ladder import MedianRule, beats, climb
from pe_model.store import PointInTimeStore
from pe_model.synth.generate import generate_profile


def test_median_rule_falls_back_to_coarser_groups() -> None:
    import pandas as pd

    x = pd.DataFrame({"sector": ["a", "a", "b"], "period": [1, 2, 1]})
    rule = MedianRule(["sector", "period"]).fit(x, np.array([1.0, 3.0, 5.0]))
    new = pd.DataFrame({"sector": ["a", "a", "c"], "period": [1, 9, 1]})
    np.testing.assert_allclose(rule.predict(new), [1.0, 2.0, 3.0])


def test_beats_needs_significance_and_size() -> None:
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1.0, 500)
    assert beats(base * 0.8, base)
    assert not beats(base * 0.995, base)
    assert not beats(base, base * 0.8)


@pytest.mark.slow
def test_ladder_beats_the_median_rule_on_synthetic_multiples() -> None:
    d = generate_profile("small", 7)
    snap = PointInTimeStore(d.tables).as_known("2024-12-31 23:00+00:00")
    t = training_table(snap)
    assert len(t) > 500 and t["private"].sum() > 10
    x, numeric, monotone = design(t, sorted(t["sector"].dropna().unique()))
    res = climb(x, t["target"].to_numpy(), t["group"], numeric, ["sector", "period"], monotone)
    assert res.chosen != "median_rule"
    oos = res.oos
    sse = lambda c: float(((oos[c] - oos["y"]) ** 2).sum())  # noqa: E731
    r2 = 1 - sse(res.chosen) / sse("median_rule")
    assert r2 > 0.2, r2


def test_stack_rung_only_when_errors_are_weakly_correlated(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rung 8 joins the ladder only if boosting's and the network's errors correlate < 0.7."""
    import pandas as pd

    from pe_model.ml import ladder

    rng = np.random.default_rng(0)
    n = 400
    x = pd.DataFrame({"a": rng.normal(size=n), "sector": "s", "period": 1})
    y = x["a"].to_numpy() + rng.normal(0, 0.1, n)

    class Noisy:
        def __init__(self, seed: int) -> None:
            self.seed = seed

        def fit(self, xt, yt):  # type: ignore[no-untyped-def]
            return self

        def predict(self, xs):  # type: ignore[no-untyped-def]
            r = np.random.default_rng(self.seed + len(xs))
            return xs[:, 0] + r.normal(0, 0.3, len(xs))

    def fake_rungs(monotone, n_rows):  # type: ignore[no-untyped-def]
        return [ladder.Rung("boosting", lambda: Noisy(1)), ladder.Rung("network", lambda: Noisy(2))]

    monkeypatch.setattr(ladder, "rungs", fake_rungs)
    res = ladder.climb(x, y, pd.Series(np.arange(n) % 20), ["a"], ["sector"], [0])
    assert "stack" in res.scores
    assert res.scores["stack"] < min(res.scores["boosting"], res.scores["network"])
