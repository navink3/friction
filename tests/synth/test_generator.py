"""The synthetic generator is deterministic, valid, covers every case the model
must handle, and its planted properties are measurable."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pe_model.contract.tables import TABLES
from pe_model.synth.config import load_config
from pe_model.synth.generate import SynthData, generate_profile, read_tables, write
from pe_model.synth.valuation import project_and_price
from pe_model.synth.waterfall import WholeFundState, deal_by_deal_carry

SRC = Path(__file__).resolve().parents[2] / "src" / "pe_model"
STRATEGIES = {"buyout", "growth", "venture", "private_credit", "real_estate", "infrastructure"}


@pytest.fixture(scope="module")
def data() -> SynthData:
    return generate_profile("small", 7)


def _quarterly_returns(q: pd.DataFrame) -> pd.DataFrame:
    out = []
    for fid, g in q.sort_values(["fund_id", "day"]).groupby("fund_id"):
        g = g[g.true_lp_net > 0]
        if len(g) < 12:
            continue
        flow = g.cum_calls.diff() - g.cum_lp_dist.diff()
        true = ((g.true_lp_net - flow) / g.true_lp_net.shift() - 1).iloc[1:]
        rep = ((g.reported_nav - flow) / g.reported_nav.shift() - 1).iloc[1:]
        out.append(
            {
                "fund_id": fid,
                "sd_true": true.std(),
                "sd_rep": rep.std(),
                "ac_true": true.autocorr(1),
                "ac_rep": rep.autocorr(1),
            }
        )
    return pd.DataFrame(out)


# ------------------------------------------------------------------ determinism


def test_same_seed_gives_identical_output(data: SynthData) -> None:
    again = generate_profile("small", 7)
    for name, df in data.tables.items():
        pd.testing.assert_frame_equal(df, again.tables[name], obj=name)
    for name, df in data.truth.items():
        pd.testing.assert_frame_equal(df, again.truth[name], obj=f"truth.{name}")


def test_different_seed_gives_different_output(data: SynthData) -> None:
    other = generate_profile("small", 8)
    assert not data.tables["fund_nav"]["nav"].equals(other.tables["fund_nav"]["nav"])


def test_written_files_read_back_valid(data: SynthData, tmp_path: Path) -> None:
    manifest = write(data, tmp_path)
    assert set(manifest["rows"]) == set(TABLES)
    tables = read_tables(tmp_path)
    for name in TABLES:
        assert len(tables[name]) == len(data.tables[name])
    planted = json.loads((tmp_path / "truth" / "planted.json").read_text())
    assert "required_return" in planted and "stress_windows" in planted


# ------------------------------------------------------------------- coverage


def test_every_strategy_and_tier_is_present(data: SynthData) -> None:
    funds = data.truth["funds"]
    assert set(funds.strategy) == STRATEGIES
    assert set(funds.tier) == {1, 2, 3}
    tier1 = funds[funds.tier == 1]
    assert set(tier1.strategy) == STRATEGIES, "every strategy needs a Tier 1 fund"
    for table in (
        "company_financials",
        "venture_rounds",
        "credit_positions",
        "infra_cashflows",
        "real_estate_assets",
    ):
        assert len(data.tables[table]) > 0, table


def test_tiers_control_what_is_visible(data: SynthData) -> None:
    funds = data.truth["funds"].set_index("fund_id")
    t = data.tables
    reported = set(t["fund_nav"].fund_id)
    looked_through = set(t["holdings"].fund_id)
    tier = funds.tier
    assert reported == set(tier[tier <= 2].index) & reported
    assert not reported & set(tier[tier == 3].index), "Tier 3 funds have no reported NAV"
    assert looked_through <= set(tier[tier == 1].index), "only Tier 1 funds show holdings"
    assert set(t["stakes"].fund_id) == set(funds.index), "every fund has stakes to value"
    # Within Tier 1, some holdings come without company data (mixed tiers).
    h = data.truth["holdings"]
    t1 = h[h.fund_id.isin(tier[tier == 1].index)]
    assert 0.0 < (~t1.look_through).mean() < 1.0
    # Tier 2 distributions do not reveal which holding they came from.
    flows = t["fund_cashflows"].merge(funds[["tier"]], left_on="fund_id", right_index=True)
    assert flows.loc[flows.tier == 2, "company_id"].isna().all()


def test_missing_fields_are_blank_and_logged(data: SynthData) -> None:
    cfg = load_config("small")
    for spec in cfg.missing_rates:
        table, column = spec.split(".")
        assert column in TABLES[table].column_names, spec
    log = data.truth["missing"]
    assert len(log) > 0
    for (table, column), rows in log.groupby(["table", "column"]):
        assert data.tables[table][column].isna().sum() >= len(rows), (table, column)


def test_all_stress_windows_present(data: SynthData) -> None:
    mk = data.truth["markets"].set_index("date")
    assert {"gfc", "covid", "rates_2022"} <= set(mk.window)
    assert mk.loc["2008-07":"2009-06", "hy"].max() > 0.12
    assert 0.045 < mk.loc["2022-01":"2022-12", "hy"].max() < 0.09
    assert mk.loc["2014", "hy"].max() < 0.07


# ------------------------------------------------------------ planted properties


def test_reported_returns_are_smoothed(data: SynthData) -> None:
    r = _quarterly_returns(data.truth["fund_quarterly"])
    assert len(r) >= 15
    assert r.sd_rep.median() < 0.9 * r.sd_true.median()
    assert r.ac_rep.median() > r.ac_true.median() + 0.15
    assert (r.sd_rep < r.sd_true).mean() >= 0.7
    assert (r.ac_rep > r.ac_true).mean() >= 0.75


def test_reported_navs_arrive_45_to_90_days_late(data: SynthData) -> None:
    nav = data.tables["fund_nav"]
    lag = (nav.known_at - nav.as_of).dt.total_seconds() / 86400
    assert lag.min() >= 44 and lag.max() <= 91


def test_marking_bias_has_the_planted_sign(data: SynthData) -> None:
    q = data.truth["fund_quarterly"].merge(data.truth["funds"][["fund_id", "strategy"]])
    q = q[q.true_lp_net > 0]
    ratio = (q.reported_nav / q.true_lp_net).groupby(q.strategy).median()
    assert ratio["venture"] > 1.0, "headline rounds overstate common equity"
    assert ratio["buyout"] < 1.0, "buyout managers mark conservatively on average"


def test_only_some_fund_quarters_trade_and_selection_is_not_random(data: SynthData) -> None:
    t = data.truth["trades"]
    share = t.traded.mean()
    assert 0.05 < share < 0.5
    assert t.loc[t.traded, "r_noise"].mean() > t.loc[~t.traded, "r_noise"].mean()


def test_trade_prices_follow_the_planted_required_return(data: SynthData) -> None:
    t = data.truth["trades"]
    t = t[t.traded].astype({"portfolio": bool})
    for _, r in t.head(40).iterrows():
        price = project_and_price(
            r.true_fv, r.unfunded, r.years_left, r.years_to_ip_end, r.growth, r.r_star
        )
        assert price == pytest.approx(r.price, rel=1e-12)
    quotes = data.tables["secondary_trades"].merge(
        t[["trade_id", "price", "calls_since", "dists_since", "portfolio"]], on="trade_id"
    )
    single = quotes[~quotes.portfolio]
    implied = (single.price - single.calls_since + single.dists_since) / single.reference_nav
    np.testing.assert_allclose(single.price_pct_nav, implied, rtol=1e-12)


def test_listed_discounts_widen_in_stress(data: SynthData) -> None:
    lv = data.truth["listed_daily"].merge(data.truth["markets"][["date", "window"]], on="date")
    calm = lv.loc[lv.window == "", "discount"].mean()
    gfc = lv.loc[lv.window == "gfc", "discount"].mean()
    assert gfc > calm + 0.05


# ------------------------------------------------------------- generator pieces


def test_generator_waterfall_whole_fund_example() -> None:
    """100 in, 8% hurdle for a year, 150 out: LP 108, catch-up 2, then 40 split 32/8."""
    s = WholeFundState(hurdle=0.08, carry=0.20)
    s.contribute(100.0, 0.0)
    lp, gp = s.distribute(150.0, 1.0)
    assert lp == pytest.approx(140.0)
    assert gp == pytest.approx(10.0)
    assert gp / (lp + gp - 100.0) == pytest.approx(0.20)


def test_generator_waterfall_below_hurdle_pays_no_carry() -> None:
    s = WholeFundState(hurdle=0.08, carry=0.20)
    s.contribute(100.0, 0.0)
    lp, gp = s.distribute(105.0, 1.0)
    assert (lp, gp) == (pytest.approx(105.0), 0.0)


def test_generator_deal_by_deal_carry() -> None:
    assert float(deal_by_deal_carry(200.0, 100.0, 2.0, 0.08, 0.2)) == pytest.approx(20.0)
    assert float(deal_by_deal_carry(110.0, 100.0, 2.0, 0.08, 0.2)) == 0.0


def test_model_code_never_imports_the_generator() -> None:
    """Truth stays out of the model: only synth/, the CLI and the proof harness may import
    pe_model.synth."""
    pattern = re.compile(r"^\s*(from|import)\s+pe_model\.synth", re.MULTILINE)
    offenders = [
        str(p.relative_to(SRC))
        for p in SRC.rglob("*.py")
        if "synth" not in p.relative_to(SRC).parts
        and p.name not in ("cli.py", "prove.py")
        and pattern.search(p.read_text())
    ]
    assert offenders == []
