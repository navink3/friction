"""Required-return models learn the planted function despite selection, and never
break the economic sign constraints."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from truth_valuer import TruthValuer

from pe_model.layer2.features import SIGNS
from pe_model.layer2.labels import trade_labels
from pe_model.layer2.required_return import (
    Hierarchical,
    Ridge,
    SignedNetwork,
    inverse_mills,
    selection_model,
)
from pe_model.store import PointInTimeStore
from pe_model.synth.generate import generate_profile

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def labels() -> pd.DataFrame:
    """Labels at the planted true value, on every trade: these tests check that the
    required-return models recover the planted function, apart from Layer 1's errors."""
    d = generate_profile("small", 7)
    store = PointInTimeStore(d.tables)
    return trade_labels(store, TruthValuer(d.truth["fund_daily"]), require_nav=False)


def _split(lab: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    lab = lab.sort_values("as_of")
    cut = int(len(lab) * 0.7)
    return lab.iloc[:cut], lab.iloc[cut:]


def test_labels_are_usable(labels: pd.DataFrame) -> None:
    assert len(labels) > 80
    assert labels["implied_return"].between(-0.5, 3.0).all()
    assert labels["price_over_fv"].median() < 1.0, "buyers pay below fair value on average"
    assert (pd.to_datetime(labels["known_at"]) >= pd.to_datetime(labels["as_of"])).all()


def test_only_trades_in_funds_with_a_known_nav_are_labelled() -> None:
    """In the pipeline a fund with no NAV known at the trade is valued from its cohort, so
    its implied required return would mostly be the cohort's error (D-23)."""
    d = generate_profile("small", 7)
    labels = trade_labels(PointInTimeStore(d.tables), TruthValuer(d.truth["fund_daily"]))
    first_nav = d.tables["fund_nav"].groupby("fund_id")["known_at"].min()
    assert len(labels) > 0
    assert (labels["as_of"] >= labels["fund_id"].map(first_nav)).all()
    trades = d.tables["secondary_trades"]
    unreported = trades[~trades["fund_id"].isin(first_nav.index)]
    assert len(unreported), "the small profile has trades in a fund that never reports"
    assert not labels["fund_id"].isin(unreported["fund_id"]).any()


def test_hierarchical_beats_ridge_and_a_naive_mean_out_of_sample(labels: pd.DataFrame) -> None:
    tr, te = _split(labels)
    y = te["implied_return"].to_numpy()
    naive = np.abs(y - tr["implied_return"].mean()).mean()
    ridge = np.abs(Ridge().fit(tr).predict(te)[0] - y).mean()
    h = Hierarchical().fit(tr)
    hier = np.abs(h.predict(te)[0] - y).mean()
    assert hier < naive and hier < ridge


def test_hierarchical_slopes_keep_their_required_signs(labels: pd.DataFrame) -> None:
    h = Hierarchical().fit(labels)
    for col, beta in zip(h.cols, h.post["beta"].T, strict=True):
        if SIGNS.get(col, 0) > 0:
            assert (beta >= 0).all(), col


def test_network_cannot_lower_the_required_return_as_stress_rises(labels: pd.DataFrame) -> None:
    net = SignedNetwork().fit(labels, seeds=1)
    rows = labels.copy()
    base = net.predict(rows)[0]
    for col in ("hy", "staleness_days", "unfunded_share", "remaining_life"):
        stressed = rows.assign(**{col: rows[col].astype(float) * 1.5 + 1e-3})
        assert (net.predict(stressed)[0] >= base - 1e-9).all(), col


def test_inverse_mills_ratio_falls_as_trading_becomes_likely() -> None:
    rng = np.random.default_rng(0)
    sample = pd.DataFrame(
        {
            "age": rng.uniform(0, 12, 500),
            "log_size": rng.normal(20, 1, 500),
            "hy": rng.uniform(0.03, 0.1, 500),
        }
    )
    sample["traded"] = (rng.random(500) < 1 / (1 + np.exp(-(sample.age - 6)))).astype(int)
    sel = selection_model(sample)
    rows = pd.DataFrame({"age": [1.0, 11.0], "log_size": [20.0, 20.0], "hy": [0.05, 0.05]})
    imr = inverse_mills(sel, rows, sample[["age", "log_size", "hy"]].median().to_dict())
    assert imr[0] > imr[1] > 0


def test_listed_pretraining_keeps_signs_and_prices_lp_stakes_as_lp(labels: pd.DataFrame) -> None:
    """Pre-training on listed vehicles must not break a sign constraint, and
    LP rows are always priced with the listed indicator off."""
    rng = np.random.default_rng(3)
    listed = labels.sample(60, random_state=3).assign(
        implied_return=lambda t: t["implied_return"] + 0.05 + rng.normal(0, 0.01, len(t))
    )
    net = SignedNetwork().fit(labels, seeds=1, listed=listed)
    assert "listed_vehicle" in net.free and "listed_vehicle" not in net.signed
    base = net.predict(labels)[0]
    for col in ("hy", "staleness_days", "unfunded_share", "remaining_life"):
        stressed = labels.assign(**{col: labels[col].astype(float) * 1.5 + 1e-3})
        assert (net.predict(stressed)[0] >= base - 1e-9).all(), col
    with_flag = labels.assign(listed_vehicle=1.0)  # ignored: LP prices use the LP market
    np.testing.assert_allclose(net.predict(with_flag)[0], base)
