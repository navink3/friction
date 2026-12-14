"""The particle filter agrees with Kalman when shocks are Gaussian-like, and the
Gaussian check flags heavy tails."""

from __future__ import annotations

import numpy as np
import pytest

from pe_model.layer1 import filter as KF
from pe_model.layer1.particle import gaussian_check, needs_particles, particle_index

QS = [0.1, 0.25, 0.5, 0.75, 0.9]


def _kalman(steps, w, q, r, rd, rq, bu):  # type: ignore[no-untyped-def]
    s = KF.initial(0.0, 0.15**2)
    for d, o in steps:
        s = KF.predict(s, d, 0.0, q)
        s, _ = KF.update(s, w, o, 0.0, r)
    s = KF.roll(s, rd, 0.0, rq)
    if bu:
        s, _ = KF.update(s, np.array([1.0, 0, 0]), bu[0], 0.0, bu[1])
    return float(s.mean[0]), float(np.sqrt(s.cov[0, 0]))


def test_particle_median_matches_kalman_with_light_tails() -> None:
    rng = np.random.default_rng(0)
    w = np.array([0.6, 0.3, 0.1])
    u = np.cumsum(rng.normal(0.02, 0.08, 30))
    lagged = np.c_[u, np.r_[0, u[:-1]], np.r_[0, 0, u[:-2]]]
    obs = lagged @ w + rng.normal(0, 0.02, 30)
    steps = [(0.02, o) for o in obs]
    m, sd = _kalman(steps, w, 0.08**2, 0.02**2, 0.01, 0.002, (u[-1] + 0.01, 0.05**2))
    q = particle_index(
        steps,
        w,
        0.08**2,
        0.02**2,
        0.01,
        0.002,
        (u[-1] + 0.01, 0.05**2),
        QS,
        n=20000,
        nu=200.0,
        init_sd=0.15,
        seed=1,
    )
    assert q[2] == pytest.approx(m, abs=0.01)
    assert (q[4] - q[0]) / (2 * 1.2816) == pytest.approx(sd, rel=0.15)


def test_particles_are_deterministic_for_a_seed() -> None:
    steps = [(0.0, 0.01 * k) for k in range(10)]
    w = np.array([1.0, 0, 0])
    a = particle_index(steps, w, 0.01, 0.001, 0.0, 0.001, None, QS, 500, 4.0, 0.1, 7)
    b = particle_index(steps, w, 0.01, 0.001, 0.0, 0.001, None, QS, 500, 4.0, 0.1, 7)
    np.testing.assert_array_equal(a, b)


def test_gaussian_check_flags_heavy_tails() -> None:
    rng = np.random.default_rng(0)
    assert not needs_particles(rng.normal(size=500), 0.01, 3.0)
    assert needs_particles(rng.standard_t(2.5, size=500), 0.01, 3.0)
    p, k = gaussian_check(rng.normal(size=10))
    assert np.isnan(p) and np.isnan(k)
