"""Solve for price given a required return, and for the implied return given a price.
Quarterly cash flows; the first falls one quarter from now."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from pe_model import config


def present_value(dist: np.ndarray, calls: np.ndarray, r: float | np.ndarray) -> np.ndarray:
    """PV at annual rate(s) `r` of distributions less calls. Vectorised over `r`."""
    net = np.asarray(dist, dtype=float) - np.asarray(calls, dtype=float)
    t = (np.arange(len(net)) + 1) / 4.0
    rr = np.atleast_1d(np.asarray(r, dtype=float))
    return np.asarray((net[None, :] / (1.0 + rr[:, None]) ** t[None, :]).sum(axis=1))


def price(dist: np.ndarray, calls: np.ndarray, r: float) -> float:
    return float(present_value(dist, calls, r)[0])


def implied_return(dist: np.ndarray, calls: np.ndarray, paid: float) -> float:
    """The annual return at which the projected flows are worth exactly `paid` (Brent's
    method). NaN when no rate in the bracket reproduces the price."""
    lo, hi = config.load("layer2")["solver"]["bracket"]
    f = lambda r: price(dist, calls, r) - paid  # noqa: E731
    try:
        if f(lo) * f(hi) > 0:
            return float("nan")
        return float(brentq(f, lo, hi, xtol=1e-12))
    except ValueError:
        return float("nan")
