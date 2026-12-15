"""Conformal bands keep 80% coverage, even when the raw bands are wrong and
markets shift."""

from __future__ import annotations

import numpy as np
import pandas as pd

from friction import config
from friction.calibration.conformal import conformalize, coverage


def _stream(
    n_q: int = 60, per_q: int = 40, width: float = 0.05, shift_at: int | None = None, seed: int = 0
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for q in range(n_q):
        at = pd.Timestamp("2005-03-31", tz="UTC") + pd.DateOffset(months=3 * q)
        vol = 0.10 if shift_at is None or q < shift_at else 0.25
        for _ in range(per_q):
            point = 100.0
            truth = point * np.exp(rng.normal(0, vol))
            rows.append(
                {
                    "as_of": at,
                    "truth": truth,
                    "point": point,
                    "p10": point * np.exp(-width),
                    "p90": point * np.exp(width),
                    "truth_known_at": at + pd.Timedelta(days=75),
                }
            )
    return pd.DataFrame(rows)


def test_too_narrow_bands_are_widened_to_80_percent() -> None:
    lo, hi = config.load("thresholds")["layer1"]["coverage_80"]
    df = conformalize(_stream())
    raw = coverage(df, "p10", "p90")
    cal = coverage(df[df.as_of >= "2008-01-01"], "p10_c", "p90_c")
    assert raw < 0.5
    assert lo <= cal <= hi, cal


def test_coverage_recovers_after_a_volatility_shift() -> None:
    df = conformalize(_stream(n_q=80, shift_at=40))
    late = df[df.as_of >= "2019-01-01"]  # well after the shift at 2015
    assert 0.74 <= coverage(late, "p10_c", "p90_c") <= 0.86


def test_only_truths_known_by_then_are_used() -> None:
    df = _stream(n_q=20)
    df.loc[df.as_of == df.as_of.max(), "truth"] *= 100.0  # a wild last quarter
    a = conformalize(df)
    b = conformalize(df.iloc[: len(df) - 40])
    pd.testing.assert_series_equal(a["p90_c"].iloc[: len(b)], b["p90_c"], check_names=False)
