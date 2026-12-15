"""The prospective record: kept valuation records against truths that arrive later."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from friction.backtest.interface import POINT
from friction.cli import main
from friction.contract.tables import coerce
from friction.layer1.stake import VALUE_COLUMNS, stake_values
from friction.layer2.labels import cash_price
from friction.run import monitor as M
from friction.run.truths import (
    END_OF_TIME,
    add_unsmoothed,
    nav_truth_events,
    selection_truth,
    with_truth,
)
from friction.store import PointInTimeStore
from friction.synth.generate import generate_profile

pytestmark = pytest.mark.slow

Tables = dict[str, pd.DataFrame]
QUARTERS = 12
SD = 0.05
Z80 = 1.2815515655446004


def _utc(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


@pytest.fixture(scope="module")
def tables() -> Tables:
    return {k: coerce(k, v) for k, v in generate_profile("small", 7).tables.items()}


@pytest.fixture(scope="module")
def store(tables: Tables) -> PointInTimeStore:
    return PointInTimeStore(tables)


@pytest.fixture(scope="module")
def truths(store: PointInTimeStore) -> pd.DataFrame:
    """The NAV truths of the last quarters, as the scorecard reads them."""
    ev = with_truth(
        add_unsmoothed(nav_truth_events(store), store.as_known(END_OF_TIME)), selection_truth()
    )
    last = sorted(ev["as_of"].unique())[-QUARTERS:]
    return ev[ev["as_of"].isin(last) & (ev["truth"] > 0)].reset_index(drop=True)


def _factors(store: PointInTimeStore, at: pd.Timestamp) -> pd.DataFrame:
    snap = store.as_known(at)
    funds = pd.Index(snap.latest("funds")["fund_id"].astype(str), name="fund_id")
    sv = stake_values(snap, pd.DataFrame(1.0, index=funds, columns=VALUE_COLUMNS))
    return sv[np.isfinite(sv[POINT]) & (sv[POINT] > 0)]


def _records(
    store: PointInTimeStore,
    fund_values: pd.DataFrame,
    version: str = "friction 0.1, run a",
    band: float = SD,
) -> pd.DataFrame:
    """Stake records for fund values (`fund_id`, `as_of`, `point`), as `load_records` gives
    them: every stake of each fund, at the fund value times its share and exchange rate."""
    rows: list[dict[str, Any]] = []
    for at, g in fund_values.groupby("as_of"):
        value = g.set_index("fund_id")["point"]
        for sid, s in _factors(store, pd.Timestamp(cast(Any, at))).iterrows():
            if s["fund_id"] not in value.index:
                continue
            fv = float(value[s["fund_id"]]) * float(s[POINT])
            rows.append(
                {
                    "stake_id": str(sid),
                    "fund_id": s["fund_id"],
                    "valued_at": pd.Timestamp(cast(Any, at)),
                    "model_version": version,
                    "spec_hash": "0123456789abcdef",
                    "fv_point": fv,
                    "fv_p10": fv * np.exp(-Z80 * band),
                    "fv_p90": fv * np.exp(Z80 * band),
                    "price_bid": fv * 0.85,
                    "price_mid": fv * 0.90,
                    "price_ask": fv * 0.95,
                    "data_tier": 2,
                    "status": "tradeable",
                }
            )
    df = pd.DataFrame(rows, columns=M.RECORD_FIELDS)
    df["valued_at"] = pd.to_datetime(df["valued_at"], utc=True).astype("datetime64[ns, UTC]")
    return df.assign(valuer=df["model_version"])


def _noisy(truths: pd.DataFrame, sd: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    point = truths["truth"] * np.exp(rng.normal(0.0, sd, len(truths)))
    return truths[["fund_id", "as_of"]].assign(point=point)


@pytest.fixture(scope="module")
def good(store: PointInTimeStore, truths: pd.DataFrame) -> pd.DataFrame:
    """A model whose error is 5% and whose 80% band says so."""
    return _records(store, _noisy(truths, SD, 3))


@pytest.fixture(scope="module")
def card(good: pd.DataFrame, tables: Tables) -> tuple[dict[str, Any], pd.DataFrame]:
    return M.build(good, tables)


def _state(result: dict[str, Any], trigger: str) -> str:
    return next(str(t["state"]) for t in result["triggers"] if t["trigger"] == trigger)


# ------------------------------------------------------------------ matching


def _event(fund: str, as_of: str, known: str) -> dict[str, Any]:
    return {"fund_id": fund, "as_of": _utc(as_of), "truth_known_at": _utc(known), "truth": 100.0}


def _value(fund: str, at: str, point: float, valuer: str = "a") -> dict[str, Any]:
    return {"valuer": valuer, "fund_id": fund, "valued_at": _utc(at), POINT: point}


def _frames(events: list[dict[str, Any]], values: list[dict[str, Any]]) -> pd.DataFrame:
    est = pd.DataFrame(values)
    est["valued_at"] = est["valued_at"].astype("datetime64[ns, UTC]")
    return M.match(est, pd.DataFrame(events), 7)


def test_a_truth_meets_the_value_that_stood_at_its_date() -> None:
    m = _frames(
        [_event("F1", "2024-06-30 21:00", "2024-08-20 14:00")],
        [
            _value("F1", "2024-06-20 21:00", 1.0),  # stood, then was replaced
            _value("F1", "2024-06-28 21:00", 2.0),  # the value standing at the NAV's date
            _value("F1", "2024-07-01 21:00", 3.0),  # made after the date the NAV describes
        ],
    )
    assert m[POINT].tolist() == [2.0]
    assert m["as_of"].tolist() == [_utc("2024-06-28 21:00")]
    assert m["truth_as_of"].tolist() == [_utc("2024-06-30 21:00")]


def test_a_value_too_old_or_made_once_the_truth_was_known_is_not_scored() -> None:
    m = _frames(
        [
            _event("F1", "2024-06-30 21:00", "2024-08-20 14:00"),
            _event("F2", "2024-06-30 21:00", "2024-06-30 21:00"),  # no reporting lag
        ],
        [
            _value("F1", "2024-06-10 21:00", 1.0),  # more than a week before the NAV's date
            _value("F2", "2024-06-30 21:00", 2.0),  # valued when the NAV was already known
        ],
    )
    assert m.empty


def test_each_valuer_is_matched_on_its_own() -> None:
    m = _frames(
        [_event("F1", "2024-06-30 21:00", "2024-08-20 14:00")],
        [
            _value("F1", "2024-06-29 21:00", 1.0, "a"),
            _value("F1", "2024-06-30 21:00", 2.0, "b"),
        ],
    )
    assert dict(zip(m["valuer"], m[POINT], strict=True)) == {"a": 1.0, "b": 2.0}


def test_a_record_becomes_the_fund_value_it_was_made_from(
    store: PointInTimeStore, truths: pd.DataFrame
) -> None:
    values = truths[["fund_id", "as_of"]].assign(point=np.arange(len(truths)) + 100.0)
    est = M.fund_level(store, _records(store, values))
    made = values.rename(columns={"point": "made"})
    back = est.merge(made, left_on=["fund_id", "valued_at"], right_on=["fund_id", "as_of"])
    assert len(back) > 100
    np.testing.assert_allclose(back[POINT], back["made"], rtol=1e-9)
    np.testing.assert_allclose(back["p90"] / back[POINT], np.exp(Z80 * SD), rtol=1e-9)


# ---------------------------------------------------------------- the scorecard


def test_the_scorecard_scores_every_matched_truth_as_the_final_report_would(
    card: tuple[dict[str, Any], pd.DataFrame], truths: pd.DataFrame
) -> None:
    result, matched = card
    assert result["record"]["truths_matched"] == len(matched) > 100
    assert len(matched) <= len(truths)
    whole, short = result["windows"]["all"], result["windows"]["recent"]
    assert short["model"]["n"] < whole["model"]["n"]
    assert whole["model"]["mae"] == pytest.approx(0.04, abs=0.01)  # 5% noise: 4% mean error
    assert whole["model"]["mae"] < whole["B2"]["mae"] < whole["B0"]["mae"]
    assert 0.70 < whole["model"]["coverage"] < 0.90
    assert {"strategy", "tier", "period"} <= set(whole["model"]["groups"])
    # the same events, less any fund with no earlier NAV for the baseline to roll forward
    assert whole["model"]["n"] - 2 <= whole["B2"]["n"] <= whole["model"]["n"]


def test_an_honest_model_raises_no_trigger(card: tuple[dict[str, Any], pd.DataFrame]) -> None:
    result, _ = card
    assert _state(result, "Bands drifting") == "clear"
    assert _state(result, "Accuracy lost") == "clear"
    # 12 quarter ends are too few dates for the date-clustered tests, and the card says so
    assert _state(result, "Predictable error").startswith("not testable: 12 valuation dates")
    assert _state(result, "Bias").startswith("not testable")


def test_a_band_that_is_too_narrow_raises_the_band_trigger(
    store: PointInTimeStore, truths: pd.DataFrame, tables: Tables
) -> None:
    result, _ = M.build(_records(store, _noisy(truths, SD, 1), band=0.005), tables)
    assert result["windows"]["recent"]["model"]["coverage"] < 0.30
    assert _state(result, "Bands drifting") == "raised"


def test_a_model_the_baseline_beats_raises_the_accuracy_trigger(
    store: PointInTimeStore, truths: pd.DataFrame, tables: Tables
) -> None:
    result, _ = M.build(_records(store, _noisy(truths, 0.60, 2)), tables)
    recent = result["windows"]["recent"]
    assert recent["model"]["mae"] > recent["B2"]["mae"]
    assert _state(result, "Accuracy lost") == "raised"


def test_the_report_names_every_part(card: tuple[dict[str, Any], pd.DataFrame]) -> None:
    text = M.render(card[0])
    for part in (
        "## Acceptance thresholds, last 8 quarters",
        "## Acceptance thresholds, since the first record",
        "| MAE |",
        "## Triggers",
        "## Trades of stakes on record",
        "## Other valuers on the same events",
        "None supplied.",
    ):
        assert part in text


# ------------------------------------------------------------- other valuers


def _answers(records: pd.DataFrame, name: str, version: str) -> pd.DataFrame:
    """Records as an outside valuer's answer file would be read."""
    return records.assign(model_version=version, valuer=f"{name}: {version}", data_tier=np.nan)


def test_an_outside_valuer_is_scored_on_the_same_events(
    store: PointInTimeStore, truths: pd.DataFrame, good: pd.DataFrame, tables: Tables
) -> None:
    echo = _answers(good, "echo", "v1")  # our own values again
    other = _answers(_records(store, _noisy(truths, 0.10, 7)), "other", "2026-11")
    result, _ = M.build(good, tables, {"echo": echo, "other": other})
    same, apart = result["others"]["echo: v1"], result["others"]["other: 2026-11"]
    assert same["events"] == apart["events"] == result["record"]["truths_matched"]
    assert same["error_correlation"] == pytest.approx(1.0) and not same["independent"]
    assert abs(apart["error_correlation"]) < 0.3 and apart["independent"]
    assert apart["mae"] > apart["mae_ours"] and not apart["beats_ours"]
    assert same["requests"] == same["in_form"] == len(good) and same["passes"]
    text = M.render(result)
    assert "| echo: v1 |" in text and "same opinion" in text and "independent" in text


def test_refusals_count_against_a_valuer_and_are_never_dropped(
    good: pd.DataFrame, tables: Tables
) -> None:
    a = _answers(good, "llm", "v1").reset_index(drop=True)
    a.loc[:9, ["fv_point", "fv_p10", "fv_p90"]] = np.nan  # ten refusals
    a.loc[10, "fv_p10"] = 2.0 * float(a["fv_point"].iloc[10])  # a band out of order
    result, _ = M.build(good, tables, {"llm": a})
    row = result["others"]["llm: v1"]
    assert (row["requests"], row["in_form"]) == (len(a), len(a) - 11)
    assert row["rate"] < 0.99 and not row["passes"]


def test_a_valuer_is_scored_only_after_its_training_cut_off(
    good: pd.DataFrame, tables: Tables
) -> None:
    a = _answers(good, "llm", "v1")
    moments = sorted(a["valued_at"].unique())
    cut = pd.Timestamp(moments[-4])
    result, matched = M.build(good, tables, {"llm": a}, {"llm": cut})
    row = result["others"]["llm: v1"]
    assert row["before_cutoff"] == int((a["valued_at"] <= cut).sum()) > 0
    theirs = matched[matched["valuer"] == "llm: v1"]
    assert len(theirs) == row["matched"] > 0 and (theirs["as_of"] > cut).all()
    late, _ = M.build(good, tables, {"llm": a}, {"llm": pd.Timestamp(moments[-1])})
    assert late["others"]["llm: v1"]["events"] == 0  # still listed, with nothing to score


def test_a_disagreement_that_marks_our_larger_errors_is_a_warning(
    store: PointInTimeStore, truths: pd.DataFrame, tables: Tables
) -> None:
    rng = np.random.default_rng(3)
    wrong = rng.random(len(truths)) < 0.35
    large = rng.choice([-1.0, 1.0], len(truths)) * rng.uniform(0.20, 0.30, len(truths))
    error = np.where(wrong, large, rng.normal(0, 0.01, len(truths)))
    ours = truths[["fund_id", "as_of"]].assign(point=truths["truth"] * (1 + error))
    exact = truths[["fund_id", "as_of"]].assign(point=truths["truth"])
    kept = _records(store, ours)
    result, _ = M.build(kept, tables, {"oracle": _answers(_records(store, exact), "oracle", "1")})
    row = result["others"]["oracle: 1"]
    assert row["disagreements"] >= 10
    assert row["ours_when_disagreeing"] > 10 * row["ours_otherwise"]
    assert row["disagreement_warns"] and row["beats_ours"]


def test_an_earlier_version_is_another_valuer_and_the_latest_is_scored(
    store: PointInTimeStore, truths: pd.DataFrame, good: pd.DataFrame, tables: Tables
) -> None:
    old = _records(store, _noisy(truths, 0.10, 9), version="friction 0.1, run old")
    old = old[old["valued_at"] < old["valued_at"].max()]
    kept = pd.concat([old, good], ignore_index=True)
    result, _ = M.build(kept, tables)
    assert result["subject"] == "friction 0.1, run a"
    assert set(result["others"]) == {"friction 0.1, run old"}
    assert "requests" not in result["others"]["friction 0.1, run old"]  # kept records, no K4
    again, _ = M.build(kept, tables, version="friction 0.1, run old")
    assert again["subject"] == "friction 0.1, run old"
    with pytest.raises(M.ScorecardRefused, match="no record of model version"):
        M.build(kept, tables, version="never ran")


# ------------------------------------------------------------------- trades


def test_trades_are_scored_against_the_bid_and_ask_standing_when_they_traded(
    store: PointInTimeStore, tables: Tables
) -> None:
    everything = store.as_known(END_OF_TIME)
    trades = everything.latest("secondary_trades")
    trades = trades[
        trades["stake_id"].notna()
        & trades["reference_nav"].notna()
        & (trades["deal_type"] != "portfolio")
    ].tail(12)
    flows = everything.table("fund_cashflows")
    rows = []
    for i, t in enumerate(trades.to_dict("records")):
        at = pd.Timestamp(t["as_of"]) - pd.Timedelta(hours=2)
        s = _factors(store, at).loc[t["stake_id"]]
        paid = cash_price(t, flows, float(s["share"])) * float(s["fx"])
        inside = i % 3 != 0  # a third of the quotes sit wholly above the price paid
        mid = paid * (1.0 if inside else 1.5)
        rows.append(
            {
                "stake_id": t["stake_id"],
                "fund_id": t["fund_id"],
                "valued_at": at,
                "model_version": "m",
                "spec_hash": "0",
                "fv_point": mid * 1.1,
                "fv_p10": mid,
                "fv_p90": mid * 1.2,
                "price_bid": mid * 0.95,
                "price_mid": mid,
                "price_ask": mid * 1.05,
                "data_tier": 2,
                "status": "tradeable",
            }
        )
    kept = pd.DataFrame(rows, columns=M.RECORD_FIELDS).assign(valuer="m")
    kept["valued_at"] = pd.to_datetime(kept["valued_at"], utc=True).astype("datetime64[ns, UTC]")
    out = M.trade_scores(store, kept, 7)
    assert out["scored"] == out["matched"] == len(trades) == 12
    assert out["between_bid_and_ask"] == pytest.approx(8 / 12)
    assert out["mid_mean_signed"] == pytest.approx(0.5 * 4 / 12)
    late = kept.assign(valued_at=kept["valued_at"] + pd.Timedelta(days=5000))
    assert M.trade_scores(store, late, 7)["matched"] == 0


# ------------------------------------------------------------ files and command


def _dump(records: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        f.write(json.dumps({"info": {"records": len(records)}}) + "\n")
        for r in records.drop(columns="valuer").to_dict("records"):
            f.write(json.dumps({**r, "valued_at": r["valued_at"].isoformat()}) + "\n")


def test_answer_files_must_pin_a_version_and_a_time_zone(tmp_path: Path) -> None:
    ok = pd.DataFrame(
        {
            "stake_id": ["S1", "S2"],
            "valued_at": ["2024-06-28T21:00:00+00:00", "2024-06-28T23:00:00+02:00"],
            "fv_point": ["12.5", "refused"],
            "model_version": ["x-1", "x-1"],
        }
    )
    ok.to_csv(tmp_path / "ok.csv", index=False)
    a = M.load_answers("x", tmp_path / "ok.csv")
    assert a["valuer"].tolist() == ["x: x-1", "x: x-1"]
    assert a["valued_at"].iloc[0] == a["valued_at"].iloc[1]  # both are 21:00 UTC
    assert M.in_form(a).tolist() == [True, False]
    ok.assign(valued_at="2024-06-28 21:00").to_csv(tmp_path / "naive.csv", index=False)
    with pytest.raises(M.ScorecardRefused, match="time zone"):
        M.load_answers("x", tmp_path / "naive.csv")
    unpinned = ok.assign(model_version=np.array(["x-1", None], dtype=object))
    unpinned.to_csv(tmp_path / "unpinned.csv", index=False)
    with pytest.raises(M.ScorecardRefused, match="exact model and version"):
        M.load_answers("x", tmp_path / "unpinned.csv")
    ok.drop(columns="fv_point").to_csv(tmp_path / "short.csv", index=False)
    with pytest.raises(M.ScorecardRefused, match="no column fv_point"):
        M.load_answers("x", tmp_path / "short.csv")


def test_the_command_reads_kept_records_and_writes_the_scorecard(
    tmp_path: Path,
    tables: Tables,
    good: pd.DataFrame,
    card: tuple[dict[str, Any], pd.DataFrame],
    capsys: pytest.CaptureFixture[str],
) -> None:
    data = tmp_path / "data"
    (data / "tables").mkdir(parents=True)
    for name, df in tables.items():
        df.to_parquet(data / "tables" / f"{name}.parquet", index=False)
    records = tmp_path / "run" / "valuations"
    for at, g in good.groupby("valued_at"):  # one file per valuation run, as `value` writes
        _dump(g, records / f"{pd.Timestamp(cast(Any, at)):%Y%m%dT%H%M%S}.jsonl")
    kept = M.load_records(records)
    assert len(kept) == len(good) and set(kept["valuer"]) == {"friction 0.1, run a"}
    answers = good[["stake_id", "fv_point", "fv_p10", "fv_p90"]].assign(
        valued_at=good["valued_at"].map(lambda t: t.isoformat()), model_version="x-1"
    )
    answers.to_csv(tmp_path / "x.csv", index=False)
    args = ["scorecard", "--records", str(records), "--data", str(data)]
    assert main([*args, "--other", f"x={tmp_path / 'x.csv'}"]) == 0
    said = capsys.readouterr().out
    assert "truths matched" in said and "triggers raised: none" in said
    out = tmp_path / "run" / "scorecard"
    written = json.loads((out / "scorecard.json").read_text())
    assert written["windows"]["all"]["model"]["mae"] == pytest.approx(
        card[0]["windows"]["all"]["model"]["mae"]
    )
    assert written["others"]["x: x-1"]["error_correlation"] == pytest.approx(1.0)
    assert "# Scorecard: the prospective record" in (out / "scorecard.md").read_text()
    assert len(pd.read_parquet(out / "prospective-record.parquet")) == 2 * len(card[1])
    assert main([*args, "--other", "x.csv"]) == 1
    assert main([*args, "--other", f"x={tmp_path / 'x.csv'}", "--cutoff", "x=2024-01-01"]) == 1
    assert main(["scorecard", "--records", str(tmp_path / "none"), "--data", str(data)]) == 1
