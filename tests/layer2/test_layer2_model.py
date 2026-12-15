"""Layer 2 quotes every stake, choosing learned or fallback by the frozen rule."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from truth_valuer import TruthValuer

from friction.backtest.interface import POINT
from friction.layer1.stake import stake_values
from friction.layer2.labels import trade_labels
from friction.layer2.model import Layer2
from friction.store import PointInTimeStore
from friction.synth.generate import generate_profile

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def setup():  # type: ignore[no-untyped-def]
    d = generate_profile("small", 7)
    store = PointInTimeStore(d.tables)
    labels = trade_labels(store, TruthValuer(d.truth["fund_daily"]))
    at = "2023-06-30 21:00+00:00"
    snap = store.as_known(at)
    funds = list(snap.latest("funds")["fund_id"])
    fv = TruthValuer(d.truth["fund_daily"]).value(snap, funds)
    stakes = stake_values(snap, fv)
    return snap, labels, stakes


def test_every_valued_stake_gets_an_ordered_quote(setup) -> None:  # type: ignore[no-untyped-def]
    snap, labels, stakes = setup
    l2 = Layer2().fit(snap, labels)
    q = l2.quote(snap, stakes)
    valued = stakes[np.isfinite(stakes[POINT])]
    assert len(q) == len(valued)
    assert (q["price_bid"] <= q["price_mid"]).all() and (q["price_mid"] <= q["price_ask"]).all()
    assert set(q["required_return_source"]) == {"fallback"}, "small profile: < 50 trades each"


def test_learned_model_used_once_a_strategy_has_enough_trades(setup) -> None:  # type: ignore[no-untyped-def]
    snap, labels, stakes = setup
    l2 = Layer2(learned="hierarchical", min_trades_per_strategy=10).fit(snap, labels)
    q = l2.quote(snap, stakes)
    assert "hierarchical" in set(q["required_return_source"])
    enough = {s for s, n in l2.counts.items() if n >= 10}
    learned = q[q.required_return_source == "hierarchical"]
    assert set(learned["strategy"]) <= enough


def test_labels_after_the_snapshot_are_not_used(setup) -> None:  # type: ignore[no-untyped-def]
    snap, labels, _ = setup
    l2 = Layer2().fit(snap, labels)
    known = labels[pd.to_datetime(labels["known_at"], utc=True) <= snap.at]
    assert sum(l2.counts.values()) == len(known) < len(labels)


def test_selection_rule_uses_learned_only_where_it_beat_the_fallback(setup) -> None:  # type: ignore[no-untyped-def]
    snap, labels, stakes = setup
    l2 = Layer2(min_trades_per_strategy=10).fit(snap, labels)
    log = l2.selection_log
    assert log["n_train"] > 0 and log["n_validation"] > 0
    assert "hierarchical_mae" in log and "fallback_mae" in log
    for st in l2.use_learned:  # every strategy on the learned model won its comparison
        won = [v for k, v in log.items() if k.startswith(f"{st}_learned_beats_fallback")]
        assert won == [True]
    q = l2.quote(snap, stakes)
    learned = q[q.required_return_source != "fallback"]
    assert set(learned["strategy"]) <= l2.use_learned
    refit = Layer2(min_trades_per_strategy=10).fit(snap, labels)
    assert refit.use_learned == l2.use_learned, "the rule is deterministic"
