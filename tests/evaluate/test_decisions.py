"""Each confusion matrix matches counts made by hand."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from friction.evaluate import decisions as D
from friction.store import PointInTimeStore
from friction.synth.generate import generate_profile


def test_direction_labels() -> None:
    lab = D.direction_labels(pd.Series([99.5, 105, 90, np.nan]), pd.Series([100.0] * 4))
    assert lab.tolist() == ["flat", "up", "down", None]


def test_direction_matrix_by_hand() -> None:
    f = pd.DataFrame(
        {
            "truth": [105, 95, 100.5, 110],  # up, down, flat, up
            "B1.point": [100.0] * 4,
            "point": [104, 99, 100, 95],  # up, flat (-1% is the edge), flat, down
            "B2.point": [106, 94, 100, 111],  # up, down, flat, up: all right
        }
    )
    r = D.direction(f, {"model": "point", "B2": "B2.point", "absent": "nope"})
    m = r["model"]
    assert m["labels"] == ["down", "flat", "up"]
    assert m["matrix"] == [[0, 1, 0], [0, 1, 0], [1, 0, 1]]
    assert m["accuracy"] == pytest.approx(0.5)
    assert r["B2"]["accuracy"] == 1.0
    assert "absent" not in r


def _band_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "fund_id": ["A", "A", "A", "B", "B"],
            "as_of": pd.to_datetime(
                ["2019-03-31", "2019-06-30", "2020-03-31", "2019-03-31", "2019-06-30"], utc=True
            ),
            "strategy": ["buyout", "buyout", "buyout", "venture", "venture"],
            "tier": [2.0, 2.0, 2.0, 3.0, 3.0],
            "truth": [100, 80, 130, 100, 100],
            "point": [100] * 5,
            "p10": [90, 90, 90, 90, np.nan],
            "p90": [110, 110, 110, 110, 110],
        }
    )


def test_band_counts_by_hand() -> None:
    r = D.band(_band_frame())
    o = r["overall"]
    assert (o["n"], o["below"], o["inside"], o["above"]) == (4, 1, 2, 1)  # one has no band
    assert o["share_inside"] == 0.5
    assert o["kupiec"]["misses"] == 2
    assert r["expected"]["inside"] == pytest.approx(0.8)
    assert r["groups"]["strategy"]["venture"]["inside"] == 1
    assert r["groups"]["tier"]["2"]["n"] == 3
    assert r["groups"]["period"]["stress 2020"]["above"] == 1
    assert o["christoffersen"]["transitions"] == 2  # A: 3 events, 2 transitions; B: 1 event


def test_flags_matrix_by_hand(monkeypatch: pytest.MonkeyPatch) -> None:
    f = _band_frame().iloc[:4].reset_index(drop=True)

    def inputs(store: Any, frame: pd.DataFrame, at: Any) -> pd.DataFrame:
        return frame.assign(
            staleness_days=[10.0, 400.0, 250.0, 10.0],  # halt beyond 365, wide band beyond 200
            proxy_move=0.0,
            proxy_vol=0.1,
            width=0.2,
            median_width=0.2,
        )

    monkeypatch.setattr(D, "flag_inputs", inputs)
    r = D.flags(None, f, None)  # type: ignore[arg-type]
    # statuses: tradeable, halt, wide_band, wide_band (tier 3); misses: no, yes, yes, no
    assert r["matrix"]["tradeable"] == {"inside": 1, "miss": 0}
    assert r["matrix"]["halt"] == {"inside": 0, "miss": 1}
    assert r["matrix"]["wide_band"] == {"inside": 1, "miss": 1}
    det = r["flag_as_miss_detector"]
    assert det["confusion"] == {"tn": 1, "fp": 1, "fn": 0, "tp": 2}
    assert r["by_status"]["halt"]["mae"] == pytest.approx(0.25)  # 100 against a truth of 80


def test_regime_by_hand(monkeypatch: pytest.MonkeyPatch) -> None:
    probs = {"2008-09-30": 0.9, "2009-03-31": 0.3, "2015-03-31": 0.1, "2016-03-31": 0.7}
    import friction.layer2.regime as R

    monkeypatch.setattr(R, "stress_probability", lambda snap: probs[str(snap.date())])

    class _Store:
        def as_known(self, t: pd.Timestamp) -> pd.Timestamp:
            return t

    r = D.regime(_Store(), [pd.Timestamp(d, tz="UTC") for d in probs])  # type: ignore[arg-type]
    assert r["confusion"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert r["matrix"]["matrix"] == [[1, 1], [1, 1]]


@pytest.mark.slow
def test_flag_inputs_on_synthetic_data() -> None:
    d = generate_profile("small", 7)
    store = PointInTimeStore(d.tables)
    nav = d.tables["fund_nav"]
    funds = d.tables["funds"].set_index("fund_id")["strategy"]
    ev = nav.drop_duplicates(["fund_id", "as_of"]).tail(40)[["fund_id", "as_of", "nav"]].copy()
    ev = ev.assign(
        strategy=ev["fund_id"].map(funds),
        tier=2.0,
        point=ev["nav"],
        p10=ev["nav"] * 0.9,
        p90=ev["nav"] * 1.1,
    ).reset_index(drop=True)
    at = pd.Timestamp(nav["known_at"].max())
    out = D.flag_inputs(store, ev, at)
    known = out["nav_at"].notna()
    assert known.any()
    assert (pd.to_datetime(out.loc[known, "nav_at"], utc=True) < out.loc[known, "_t"]).all()
    assert (out.loc[known, "staleness_days"] > 0).all()
    assert np.isfinite(out["proxy_vol"]).any()
    assert out["width"].round(6).eq(0.2).all()


def test_flag_inputs_accept_ids_read_back_from_parquet() -> None:
    d = generate_profile("small", 7)
    store = PointInTimeStore(d.tables)
    nav = d.tables["fund_nav"]
    ev = nav.drop_duplicates(["fund_id", "as_of"]).tail(5)[["fund_id", "as_of", "nav"]]
    ev = ev.assign(
        fund_id=ev["fund_id"].astype("string"),
        strategy="buyout",
        tier=2.0,
        point=ev["nav"],
        p10=ev["nav"] * 0.9,
        p90=ev["nav"] * 1.1,
    ).reset_index(drop=True)
    out = D.flag_inputs(store, ev, pd.Timestamp(nav["known_at"].max()))
    assert out["nav_at"].notna().all()
