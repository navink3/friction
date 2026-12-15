"""Walk-forward scoring. Every model is scored here.

Truth arrives as *events*: moments at which a fund's value is observed. From the contract
data that is each reported NAV; in synthetic tests it
can also be the planted true value. For each event the harness asks the model for the
estimate that stood at that moment, using only what was known then.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import pandas as pd

from friction import config
from friction.backtest.interface import POINT, QUANTILES, FundValuer
from friction.backtest.splits import segments
from friction.store import PointInTimeStore

EVENT_COLUMNS = ["fund_id", "as_of", "truth"]
QUARTER = pd.DateOffset(months=3)
END_OF_TIME = pd.Timestamp("2200-01-01", tz="UTC")
TRIALS_LOG = Path(__file__).resolve().parents[3] / "logs" / "spec_trials.jsonl"


def nav_events(store: PointInTimeStore) -> pd.DataFrame:
    """Every reported NAV as a truth event: the value at `as_of`, learned later.

    The harness may read the whole store here because these are targets, not inputs.
    """
    nav = store.as_known(END_OF_TIME).latest("fund_nav")
    return pd.DataFrame(
        {
            "fund_id": nav["fund_id"],
            "as_of": nav["as_of"],
            "truth": nav["nav"],
            "commitments": nav["total_commitments"],
        }
    ).reset_index(drop=True)


def walk_forward(
    model: FundValuer,
    store: PointInTimeStore,
    events: pd.DataFrame,
    window: Literal["expanding", "rolling"] = "expanding",
    allow_test: bool = False,
) -> pd.DataFrame:
    """Estimates standing at each event, from a model refitted once a quarter.

    Returns the events with `point` (and any quantile columns), `fit_time`, `segment`.
    Test-segment events are scored only with `allow_test=True` (the test set is looked
    at once, in the final report).
    """
    missing = set(EVENT_COLUMNS) - set(events.columns)
    if missing:
        raise ValueError(f"events lack {sorted(missing)}")
    ev = events.copy()
    ev["segment"] = segments(ev["as_of"])
    keep = ev["segment"].ne("embargo") & (allow_test | ev["segment"].ne("test"))
    ev = ev[keep]
    rolling = config.load("backtest")["splits"]["rolling_window_quarters"]

    out = []
    # One fit per calendar quarter of events, made a quarter before the quarter's first
    # event. On a quarter-end grid that is one fit per event date; for events on many days
    # in a quarter (trades) they share the fit instead of refitting on each date (F-15).
    fitted_q: pd.Period | None = None
    fit_time = pd.Timestamp(0, tz="UTC")  # set by the first event's quarter
    for at, group in ev.groupby("as_of", sort=True):
        at = pd.Timestamp(cast(Any, at))
        q = pd.Period(at.tz_convert(None), freq="Q")
        if fitted_q != q:
            fit_time = at - QUARTER
            start = fit_time - rolling * QUARTER if window == "rolling" else None
            model.fit(store.as_known(fit_time), start)
            fitted_q = q
        est = model.value(store.as_known(at), list(group["fund_id"].unique()))
        wanted = [POINT, *QUANTILES.values(), *getattr(model, "extra_columns", [])]
        cols = [c for c in wanted if c in est.columns]
        merged = group.merge(est[cols], left_on="fund_id", right_index=True, how="left")
        merged["fit_time"] = fit_time
        out.append(merged)
    result = pd.concat(out, ignore_index=True) if out else ev.assign(**{POINT: float("nan")})
    result["model"] = model.name
    result["window"] = window
    return result


def record_trial(
    model: str, spec: dict[str, Any], scores: dict[str, float], path: Path = TRIALS_LOG
) -> None:
    """Append one specification tried on validation data (a count is kept)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = {"time": datetime.now(UTC).isoformat(), "model": model, "spec": spec, "scores": scores}
    with path.open("a") as f:
        f.write(json.dumps(line, default=str) + "\n")


def trial_count(path: Path = TRIALS_LOG) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text().splitlines() if line.strip())
