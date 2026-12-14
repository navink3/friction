"""Each statistical test on a case whose answer is known."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from pe_model.evaluate import stat_tests as T

RNG = np.random.default_rng(11)


def test_stationarity_tells_noise_from_a_random_walk() -> None:
    # ADF rejects a true unit root 5% of the time by design; these walks are typical ones.
    walks = [np.cumsum(np.random.default_rng(s).normal(size=300)) for s in range(1, 5)]
    noise = np.random.default_rng(1).normal(size=300)
    assert T.stationarity(noise)["verdict"] == "stationary"
    assert all(T.stationarity(w)["verdict"] == "unit root" for w in walks)
    assert T.stationarity(noise[:5])["verdict"] == "too short"


@pytest.mark.parametrize(
    ("adf_says", "kpss_says", "verdict"),
    [
        (True, True, "stationary"),
        (False, False, "unit root"),
        (True, False, "inconclusive"),
        (False, True, "inconclusive"),
    ],
)
def test_stationarity_verdicts(
    monkeypatch: pytest.MonkeyPatch, adf_says: bool, kpss_says: bool, verdict: str
) -> None:
    monkeypatch.setattr(T, "adf", lambda x: {"stationary": adf_says})
    monkeypatch.setattr(T, "kpss", lambda x: {"stationary": kpss_says})
    assert T.stationarity([0.0])["verdict"] == verdict


def test_jarque_bera() -> None:
    assert T.jarque_bera(RNG.normal(size=2000))["normal"] is True
    assert T.jarque_bera(RNG.standard_t(2, size=2000))["normal"] is False


def test_ljung_box() -> None:
    e = RNG.normal(size=500)
    ar = np.zeros(500)
    for t in range(1, 500):
        ar[t] = 0.8 * ar[t - 1] + e[t]
    assert T.ljung_box(e)["independent"] is True
    assert T.ljung_box(ar)["independent"] is False


def test_breusch_pagan() -> None:
    x = RNG.uniform(1, 10, 1000)
    assert T.breusch_pagan(RNG.normal(size=1000), x)["constant_variance"] is True
    assert T.breusch_pagan(x * RNG.normal(size=1000), x)["constant_variance"] is False


def test_vif_by_hand() -> None:
    orthogonal = pd.DataFrame({"a": [1, -1, 1, -1, 1, -1], "b": [1, 1, -1, -1, 1, 1]})
    assert T.vif(orthogonal) == pytest.approx({"a": 1.0, "b": 1.0})  # uncorrelated
    two = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [2, 1, 4, 3, 5]})
    r = np.corrcoef(two["a"], two["b"])[0, 1]  # with two inputs, VIF = 1 / (1 - r²)
    assert T.vif(two)["a"] == pytest.approx(1 / (1 - r**2))
    x1 = RNG.normal(size=200)
    close = pd.DataFrame(
        {"x1": x1, "x2": x1 + RNG.normal(0, 0.05, 200), "x3": RNG.normal(size=200)}
    )
    v = T.vif(close)
    assert v["x1"] > 10 and v["x3"] < 1.5


def test_kupiec_by_hand() -> None:
    exact = T.kupiec(np.r_[np.ones(20), np.zeros(80)], 0.2)
    assert exact["stat"] == pytest.approx(0.0) and exact["p"] == pytest.approx(1.0)
    r = T.kupiec(np.r_[np.ones(30), np.zeros(70)], 0.2)
    ll0 = 70 * math.log(0.8) + 30 * math.log(0.2)
    ll1 = 70 * math.log(0.7) + 30 * math.log(0.3)
    assert r["stat"] == pytest.approx(-2 * (ll0 - ll1))
    assert r["correct_rate"] is False


def test_christoffersen_by_hand() -> None:
    seq = [0, 0, 1, 1, 0, 0, 1, 1]  # n00 2, n01 2, n10 1, n11 2
    r = T.christoffersen(seq, 0.5)
    p01, p11, p1 = 2 / 4, 2 / 3, 4 / 7
    ll0 = 3 * math.log(1 - p1) + 4 * math.log(p1)
    ll1 = 2 * math.log(1 - p01) + 2 * math.log(p01) + 1 * math.log(1 - p11) + 2 * math.log(p11)
    assert r["transitions"] == 7
    assert r["stat"] == pytest.approx(-2 * (ll0 - ll1))


def test_christoffersen_counts_transitions_within_each_group_only() -> None:
    misses = [1, 1, 0, 0]
    assert T.christoffersen(misses, 0.5)["transitions"] == 3
    assert T.christoffersen(misses, 0.5, groups=["a", "a", "b", "b"])["transitions"] == 2


def test_diebold_mariano_agrees_with_the_frozen_rule() -> None:
    base = np.abs(RNG.normal(size=500))
    better = T.diebold_mariano(0.8 * base, base)
    assert better["beats"] and better["p"] < 0.01
    assert better["relative_gain"] == pytest.approx(0.2)
    assert not T.diebold_mariano(base, 0.8 * base)["beats"]


def test_holm_by_hand() -> None:
    adj = T.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": float("nan")})
    assert adj["a"] == pytest.approx(0.03)
    assert adj["c"] == pytest.approx(0.06)
    assert adj["b"] == pytest.approx(0.06)  # never below the step before it
    assert math.isnan(adj["d"])
