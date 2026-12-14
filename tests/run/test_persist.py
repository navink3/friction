"""F-23: fitted components save and load, including the boosting rung's closure."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pe_model.layer1.holdings.independent import _fit_rung
from pe_model.ml.boosting import MonotoneQuantileBoost
from pe_model.run import persist


def test_the_boosting_rung_round_trips() -> None:
    """Plain pickle cannot save it (the loss is a closure); the saver rebuilds it."""
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(300, 3)), columns=["a", "b", "c"])
    y = x["a"].to_numpy() + rng.normal(0, 0.1, 300)
    rung = _fit_rung("boosting", x, y, ["a", "b", "c"], [], [1, 0, 0])
    with pytest.raises((pickle.PicklingError, AttributeError)):
        pickle.dumps(rung)
    back = pickle.loads(persist.dumps(rung))
    np.testing.assert_allclose(back.predict(x), rung.predict(x))
    model = MonotoneQuantileBoost(alpha=0.9, n_estimators=20).fit(x.to_numpy(), y)
    again = pickle.loads(persist.dumps(model))
    np.testing.assert_allclose(again.predict(x.to_numpy()), model.predict(x.to_numpy()))


def test_an_unknown_local_function_fails_at_once_by_name(tmp_path: Path) -> None:
    def make() -> object:
        k = 2

        def inner() -> int:
            return k

        return inner

    with pytest.raises(pickle.PicklingError, match="inner"):
        persist.dump({"f": make()}, tmp_path / "x.pkl")
    assert not (tmp_path / "x.pkl").exists(), "a failed save leaves no file"


@pytest.mark.slow
def test_a_fitted_component_set_round_trips(tmp_path: Path) -> None:
    from pe_model.run.components import ComponentSet
    from pe_model.store import PointInTimeStore
    from pe_model.synth.generate import generate_profile

    store = PointInTimeStore(generate_profile("small", 7).tables)
    at = pd.Timestamp("2018-06-29 21:00", tz="UTC")
    cs = ComponentSet(correction=False)
    cs.fit(store.as_known(at - pd.DateOffset(months=3)), None)
    persist.dump(cs, tmp_path / "cs.pkl")
    back = persist.load(tmp_path / "cs.pkl")
    funds = list(store.as_known(at).latest("funds")["fund_id"])
    pd.testing.assert_frame_equal(
        back.value(store.as_known(at), funds), cs.value(store.as_known(at), funds)
    )
