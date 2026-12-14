"""The assembled model routes, re-centres and calibrates as specified, and
the engine emits what was scored."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pe_model.backtest import walk_forward
from pe_model.layer1.model import ParticleIndexFilter
from pe_model.run.assembled import COHORT, AssembledValuer, Calibrator, compose, engine
from pe_model.run.components import ComponentSet, col
from pe_model.run.scoring import market_vol
from pe_model.run.selection import Selection
from pe_model.store import PointInTimeStore
from pe_model.synth.generate import generate_profile


def _wide() -> pd.DataFrame:
    """Four funds, one per route, plus a Tier 3 fund."""
    ids = ["K", "P", "B", "C"]
    w = pd.DataFrame(index=pd.Index(ids, name="fund_id"))
    for m, scale in (("layer1", 1.0), ("layer1-corrected", 1.1), ("layer1-particle", 1.2)):
        w[col(m, "point")] = 100.0 * scale
        for q, f in (("p10", 0.8), ("p25", 0.9), ("p50", 1.0), ("p75", 1.1), ("p90", 1.25)):
            w[col(m, q)] = 100.0 * scale * f
    w[col("B2", "point")] = [130.0, 130.0, 130.0, np.nan]
    w[col("B1", "point")] = 120.0
    w["tier"] = [2.0, 2.0, 1.0, 3.0]
    w["look_through_share"] = 0.0
    return w


STRAT = pd.Series({"K": "buyout", "P": "venture", "B": "growth", "C": "growth"}, name="strategy")


def test_each_fund_takes_its_route() -> None:
    sel = Selection({"buyout": "layer1", "venture": "layer1-particle", "growth": "B2"}, True)
    out = compose(_wide(), STRAT, sel)
    assert out.loc["K", "point"] == pytest.approx(110.0), "the correction is kept"
    assert out.loc["P", "point"] == pytest.approx(120.0), "the particle filter, no correction"
    assert out.loc["B", "point"] == pytest.approx(130.0)
    assert out.loc["C", "point"] == pytest.approx(110.0), "no NAV: Layer 1 from its cohort"
    assert out["route"].to_dict() == {
        "K": "layer1-corrected",
        "P": "layer1-particle",
        "B": "B2",
        "C": COHORT,
    }


def test_a_baseline_takes_layer1s_band_recentred() -> None:
    """D-27: the same log widths as the (uncorrected) filter's band, around B2's point."""
    out = compose(_wide(), STRAT, Selection({"growth": "B2"}, False))
    assert np.log(out.loc["B", "p90"] / out.loc["B", "point"]) == pytest.approx(np.log(1.25))
    assert np.log(out.loc["B", "point"] / out.loc["B", "p10"]) == pytest.approx(np.log(1 / 0.8))
    out = compose(_wide(), STRAT, Selection({"growth": "B1"}, False))
    assert out.loc["B", "point"] == 120.0 and out.loc["B", "p90"] == pytest.approx(150.0)


def test_a_baseline_never_replaces_a_zero_or_takes_a_negative_value() -> None:
    """F-24: where Layer 1 values a fund at zero there is no band to re-centre, and the
    baselines have no floor; the fund keeps Layer 1's estimate."""
    w = _wide()
    for v in ("point", "p10", "p25", "p50", "p75", "p90"):
        w.loc["B", f"layer1.{v}"] = 0.0
    w.loc["K", "B1.point"] = -5.0
    out = compose(w, STRAT.replace({"buyout": "growth"}), Selection({"growth": "B1"}, False))
    assert out.loc["B", "point"] == 0.0 and out.loc["B", "p10"] == 0.0
    assert out.loc["K", "point"] == pytest.approx(100.0), "a negative baseline is not used"
    assert out.loc[["B", "K"], "route"].eq("layer1").all()
    assert out[["p10", "p90"]].notna().all().all()


# ------------------------------------------------------------ on the small profile


@pytest.fixture(scope="module")
def small() -> tuple[PointInTimeStore, pd.DataFrame]:
    d = generate_profile("small", 7)
    store = PointInTimeStore(d.tables)
    nav = d.tables["fund_nav"]
    q = d.truth["fund_quarterly"].merge(d.truth["funds"][["fund_id", "strategy", "commitments"]])
    q = q.merge(nav[["fund_id", "as_of", "known_at"]], on=["fund_id", "as_of"])
    keep = (q["as_of"] >= pd.Timestamp("2014-01-01", tz="UTC")) & (
        q["as_of"] < pd.Timestamp("2017-01-01", tz="UTC")
    )
    ev = q[keep].rename(columns={"true_lp_net": "truth", "known_at": "truth_known_at"})
    return store, ev[["fund_id", "as_of", "truth", "commitments", "strategy", "truth_known_at"]]


@pytest.mark.slow
def test_the_particle_filter_shares_the_kalman_fit(
    small: tuple[PointInTimeStore, pd.DataFrame],
) -> None:
    store, _ = small
    at = pd.Timestamp("2016-06-30 21:00", tz="UTC")
    funds = store.as_known(at).latest("funds")
    venture = list(funds.loc[funds["strategy"] == "venture", "fund_id"])
    cs = ComponentSet(["venture"], correction=False)
    cs.fit(store.as_known(at - pd.DateOffset(months=3)), None)
    shared = cs.value(store.as_known(at), venture)
    own = ParticleIndexFilter(strategies=["venture"])
    own.fit(store.as_known(at - pd.DateOffset(months=3)), None)
    alone = own.value(store.as_known(at), venture)
    np.testing.assert_allclose(shared[col("layer1-particle", "p50")], alone["p50"], rtol=1e-12)


@pytest.mark.slow
def test_scored_and_emitted_are_the_same_model(
    small: tuple[PointInTimeStore, pd.DataFrame],
) -> None:
    """Walk-forward estimates composed after the fact equal what the assembled valuer
    emits at the same moment; live calibration equals the calibration they were scored
    with; and the engine's records carry the calibrated band.

    The valuer continues from the walk-forward's fitted components: the frozen ladders
    re-choose their rung only every few fits, so a filter fitted once, fresh, can value
    Tier 1 funds differently (by 1.5% on 2 of 14 funds here) from the one that was scored.
    The fit command therefore keeps that state."""
    store, ev = small
    sel = Selection({"buyout": "B2", "growth": "layer1", "real_estate": "B1"}, False)
    cs = ComponentSet([], correction=False)
    wide = walk_forward(cs, store, ev, allow_test=True)
    hist = compose(wide, wide["strategy"], sel).join(
        wide[["fund_id", "as_of", "truth", "truth_known_at", "strategy"]]
    )
    vol = market_vol(store)
    cal = Calibrator(hist, vol)
    walked = cal.walk()
    assert walked["p10_c"].notna().sum() > 50

    last = pd.Timestamp(ev["as_of"].max())
    rows = ev[ev["as_of"] == last]
    valuer = AssembledValuer(sel, cal, components=cs)  # fitted for the last quarter
    live = valuer.value(store.as_known(last), list(rows["fund_id"]))
    scored = hist[hist["as_of"] == last].set_index("fund_id")
    for c in ("point", "p10_raw", "p90_raw"):
        src = c.removesuffix("_raw")
        np.testing.assert_allclose(live[c], scored.loc[live.index, src], rtol=1e-10)
    at_last = walked[hist["as_of"] == last].set_index(hist.loc[hist["as_of"] == last, "fund_id"])
    ok = live["band_calibrated"]
    assert ok.any()
    np.testing.assert_allclose(live.loc[ok, "p10"], at_last.loc[ok[ok].index, "p10_c"], rtol=1e-10)

    eng = engine(store, pd.DataFrame(), valuer)
    t = last + pd.Timedelta(days=3)
    records = eng.revalue(t)
    fv = valuer.value(store.as_known(t), list(store.as_known(t).latest("funds")["fund_id"]))
    assert records, "the engine valued stakes"
    stakes = store.as_known(t).latest("stakes").set_index("stake_id")
    for r in records:
        f = fv.loc[str(stakes.at[r.stake_id, "fund_id"])]
        ratio = r.fv_point / f["point"]
        assert r.fv_p10 == pytest.approx(min(f["p10"] * ratio, r.fv_point), rel=1e-9)
        total = sum(r.attribution.components.values())
        assert total == pytest.approx(r.fv_point - r.attribution.fv_previous, abs=1e-6)
