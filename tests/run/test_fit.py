"""The fit command's guards, truths and resume (the full run is checked on
the small synthetic profile, twice, in the step's acceptance run)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pe_model.contract.tables import coerce
from pe_model.intake.dataset import read_tables
from pe_model.run.fit import FitRefused, _lock, fit
from pe_model.run.truths import add_unsmoothed, nav_truth_events, with_truth
from pe_model.store import PointInTimeStore
from pe_model.synth.generate import generate_profile, write


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("data") / "small"
    write(generate_profile("small", 7), path)
    return path


def ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


def test_truth_events_take_the_latest_value_and_the_first_arrival() -> None:
    nav = pd.DataFrame(
        {
            "fund_id": ["F1", "F1"],
            "nav": [100.0, 104.0],  # a restatement
            "nav_type": ["quarterly_unaudited", "annual_audited"],
            "currency": ["USD", "USD"],
            "total_commitments": [500.0, 500.0],
            "as_of": [ts("2020-12-31"), ts("2020-12-31")],
            "known_at": [ts("2021-02-15"), ts("2021-04-30")],
        }
    )
    funds = pd.DataFrame(
        {
            "fund_id": ["F1"],
            "manager_id": ["M1"],
            "strategy": ["buyout"],
            "vintage_year": [2015],
            "currency": ["USD"],
            "as_of": [ts("2015-01-01")],
            "known_at": [ts("2015-01-01")],
        }
    )
    store = PointInTimeStore({"fund_nav": coerce("fund_nav", nav), "funds": coerce("funds", funds)})
    ev = nav_truth_events(store)
    assert len(ev) == 1
    assert ev["truth"].iloc[0] == 104.0, "the restated value"
    assert ev["truth_known_at"].iloc[0] == ts("2021-02-15"), "when the first version arrived"
    assert ev["strategy"].iloc[0] == "buyout"


def test_unsmoothed_truths_move_the_reported_nav(dataset: Path) -> None:
    store = PointInTimeStore(read_tables(dataset))
    ev = add_unsmoothed(nav_truth_events(store), store.as_known(ts("2020-01-01")))
    gap = np.log(ev["unsmoothed_nav"] / ev["reported_nav"])
    assert gap.abs().gt(1e-9).mean() > 0.5, "most NAVs are moved"
    first = ev.sort_values("as_of").groupby("fund_id").head(1)
    assert np.allclose(first["unsmoothed_nav"], first["reported_nav"]), "no gap without a return"
    assert with_truth(ev, "unsmoothed_nav")["truth"].equals(ev["unsmoothed_nav"])
    with pytest.raises(ValueError):
        with_truth(ev, "the true value")


def test_the_lock_is_the_start_of_the_test_window(dataset: Path) -> None:
    """The last 8 quarters are held out; the first of them is the embargo (frozen splits),
    so the scored test window, and the lock, start a quarter later."""
    ev = nav_truth_events(PointInTimeStore(read_tables(dataset)))
    lock = _lock(ev)
    last_q = pd.Period(ev["as_of"].max().tz_convert(None), freq="Q")
    assert lock == (last_q - 6).start_time.tz_localize("UTC")


def test_text_is_read_back_as_python_strings(dataset: Path) -> None:
    """F-21: frozen code maps labels to numbers; on Arrow strings the result stays text."""
    flows = read_tables(dataset)["fund_cashflows"]
    assert flows["flow_type"].dtype == object
    assert flows["flow_type"].map({"capital_call": 1.0}).dtype == float


def test_a_fit_resumes_and_guards_its_folder(dataset: Path, tmp_path: Path) -> None:
    said: list[str] = []
    fit(dataset, tmp_path / "run", until="check", log=said.append)
    meta = json.loads((tmp_path / "run" / "run.json").read_text())
    assert meta["stages"]["check"]["done"] and meta["synthetic"]
    assert (tmp_path / "run" / "audit" / "check-data.md").exists()
    fit(dataset, tmp_path / "run", until="check", log=said.append)
    assert any(s.startswith("resuming: done ['check']") for s in said)

    other = tmp_path / "other"
    tables = read_tables(dataset)
    tables["fund_nav"] = tables["fund_nav"].iloc[:-1]
    (other / "tables").mkdir(parents=True)
    for name, df in tables.items():
        df.to_parquet(other / "tables" / f"{name}.parquet", index=False)
    (other / "manifest.json").write_text((dataset / "manifest.json").read_text())
    with pytest.raises(FitRefused, match="other data"):
        fit(other, tmp_path / "run", until="check", log=said.append)


def test_data_errors_stop_the_fit(dataset: Path, tmp_path: Path) -> None:
    bad = tmp_path / "bad"
    tables = read_tables(dataset)
    del tables["fund_cashflows"]
    (bad / "tables").mkdir(parents=True)
    for name, df in tables.items():
        df.to_parquet(bad / "tables" / f"{name}.parquet", index=False)
    (bad / "manifest.json").write_text((dataset / "manifest.json").read_text())
    with pytest.raises(FitRefused, match="data errors"):
        fit(bad, tmp_path / "run", log=lambda _: None)
    assert "missing_core_table" in (tmp_path / "run" / "audit" / "check-data.md").read_text()


def test_unknown_stage_is_refused(dataset: Path, tmp_path: Path) -> None:
    with pytest.raises(FitRefused, match="unknown stage"):
        fit(dataset, tmp_path / "run", until="train")
