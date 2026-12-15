"""The amended Layer 1 against B2 rule (D-26) and the routing rules."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from friction.backtest.metrics import with_errors
from friction.backtest.ml_rules import layer1_kept
from friction.run.selection import Selection, select

N_DATES, N_FUNDS = 40, 12


def _events(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2010-03-31", periods=N_DATES, freq="QE", tz="UTC")
    market = pd.Series(rng.normal(0, 0.08, N_DATES), index=dates)
    other = ["market_1d", "market_5d", "market_1m", "strategy_1q", "hy_change_1q"]
    public = pd.DataFrame(rng.normal(0, 0.03, (N_DATES, len(other))), index=dates, columns=other)
    rows = [
        {
            "fund_id": f"F{i}",
            "as_of": t,
            "truth": 100.0,
            "market_1q": market[t],
            "strategy": "buyout",
            "segment": "validation",
            **public.loc[t].to_dict(),
        }
        for t in dates
        for i in range(N_FUNDS)
    ]
    return pd.DataFrame(rows)


def _scored(ev: pd.DataFrame, rel_err: np.ndarray) -> pd.DataFrame:
    return with_errors(ev.assign(point=ev["truth"] * (1 + rel_err)))


def _stale(ev: pd.DataFrame) -> np.ndarray:
    """Errors a stale price makes: too high after a fall, too low after a rise."""
    return -0.8 * ev["market_1q"].to_numpy()


def test_a_tie_in_error_is_settled_by_realised_leakage() -> None:
    ev = _events()
    stale = _stale(ev)
    signs = np.random.default_rng(1).choice([-1.0, 1.0], len(ev))
    honest = np.abs(stale) * signs  # the same absolute errors, unrelated to the market
    out = layer1_kept(_scored(ev, honest), _scored(ev, stale), "validation", "buyout")
    assert not out["beats_b2"] and not out["b2_beats"], "same absolute errors: a tie"
    assert out["leakage"] < out["leakage_b2"]
    assert out["kept"] and "lower realised leakage" in out["why"]
    flipped = layer1_kept(_scored(ev, stale), _scored(ev, honest), "validation", "buyout")
    assert not flipped["kept"] and flipped["why"] == "ties B2, leakage not lower"


def test_clear_wins_and_losses_on_error_decide_alone() -> None:
    ev = _events()
    rng = np.random.default_rng(2)
    small, large = rng.normal(0, 0.02, len(ev)), rng.normal(0, 0.2, len(ev))
    assert layer1_kept(_scored(ev, small), _scored(ev, large), "validation", "buyout")["why"] == (
        "beats B2"
    )
    lost = layer1_kept(_scored(ev, large), _scored(ev, small), "validation", "buyout")
    assert not lost["kept"] and lost["why"] == "B2 beats it"


def test_no_validation_events_keeps_nothing() -> None:
    ev = _events().assign(segment="train")
    e = np.zeros(len(ev)) + 0.01
    assert not layer1_kept(_scored(ev, e), _scored(ev, e), "validation", "buyout")["kept"]


def test_a_strategy_off_layer1_runs_on_b2_only_if_b2_beats_b1() -> None:
    ev = _events()
    rng = np.random.default_rng(3)
    good, bad = rng.normal(0, 0.02, len(ev)), rng.normal(0, 0.2, len(ev))
    scores = {
        "layer1": {"scored": _scored(ev, bad)},
        "layer1-corrected": {"scored": _scored(ev, bad)},
        "layer1-particle": {"scored": _scored(ev, bad)},
        "B2": {"scored": _scored(ev, good)},
        "B1": {"scored": _scored(ev, bad * 1.5)},
    }
    sel = select(scores, ["buyout"], {})
    assert sel.routes == {"buyout": "B2"}
    scores["B1"] = {"scored": _scored(ev, good * 0.5)}
    assert select(scores, ["buyout"], {}).routes == {"buyout": "B1"}
    assert any(e["rule"] == "B2 vs B1" for e in sel.log)


def test_selection_round_trips_through_json(tmp_path: pytest.TempPathFactory) -> None:
    sel = Selection({"buyout": "B2", "venture": "layer1-particle"}, True, [{"rule": "x"}])
    path = tmp_path / "s.json"  # type: ignore[operator]
    sel.save(path)
    back = Selection.load(path)
    assert back.routes == sel.routes and back.correction and back.route("growth") == "layer1"
