"""State-space reconciliation: a linear Gaussian Kalman filter.

State, on a quarterly grid: s_k = [x_k, x_{k-1}, x_{k-2}], with x the log of true gross
asset value. Between quarters x moves with the fund's factor-driven return plus its own
noise, and cash flows shift it (linearised around the filtered mean, so a large
distribution shrinks the variance it carries forward).

Observations:
- a reported NAV, inverted through the waterfall to gross, is read as
  θ0 x_k + θ1 x_{k-1} + θ2 x_{k-2} + b + noise: a smoothed, delayed, possibly biased
  reading of the state (θ from unsmoothing, b from the manager's marking effect);
- the bottom-up value of the holdings, at the valuation moment, read as x_now + noise.

At the valuation moment the state is rolled forward from the last quarter end with the
full factor sensitivity applied to the move so far, then turned into net value
by the fund's waterfall.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Gaussian:
    mean: np.ndarray
    cov: np.ndarray


@dataclass
class FilterTrace:
    """What each signal contributed: the state's change at every update (for attribution)."""

    steps: list[tuple[str, float]] = field(default_factory=list)

    def add(self, kind: str, delta: float) -> None:
        self.steps.append((kind, float(delta)))


def predict(state: Gaussian, drift: float, flow: float, q: float) -> Gaussian:
    """One quarter (or part of one): x' = log(e^x · e^drift + flow), shifting the lags.

    Linearised at the mean: dx'/dx = a = V e^drift / (V e^drift + flow).
    """
    x = float(state.mean[0])
    grown = np.exp(x + drift)
    after = max(grown + flow, 1e-9 * max(grown, 1.0))
    a = grown / after
    t = np.array([[a, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    mean = np.array([np.log(after), state.mean[0], state.mean[1]])
    cov = t @ state.cov @ t.T
    cov[0, 0] += q * a * a
    return Gaussian(mean, cov)


def roll(state: Gaussian, drift: float, flow: float, q: float) -> Gaussian:
    """Move only the current value (inside a quarter), keeping the quarter-end lags."""
    x = float(state.mean[0])
    grown = np.exp(x + drift)
    after = max(grown + flow, 1e-9 * max(grown, 1.0))
    a = grown / after
    t = np.diag([a, 1.0, 1.0])
    mean = state.mean.copy()
    mean[0] = np.log(after)
    cov = t @ state.cov @ t.T
    cov[0, 0] += q * a * a
    return Gaussian(mean, cov)


def update(
    state: Gaussian, h: np.ndarray, y: float, offset: float, r: float
) -> tuple[Gaussian, float]:
    """Kalman update with y = h·s + offset + N(0, r). Returns the posterior and the
    normalised innovation (for checking the Gaussian assumption)."""
    h = np.asarray(h, dtype=float)
    s = float(h @ state.cov @ h) + r
    k = state.cov @ h / s
    innovation = y - float(h @ state.mean) - offset
    mean = state.mean + k * innovation
    cov = state.cov - np.outer(k, h @ state.cov)
    cov = 0.5 * (cov + cov.T)
    return Gaussian(mean, cov), innovation / np.sqrt(s)


def initial(log_value: float, var: float) -> Gaussian:
    return Gaussian(np.full(3, log_value), np.full((3, 3), var) + np.eye(3) * 1e-9)
