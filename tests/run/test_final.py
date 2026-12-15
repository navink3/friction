"""The test window is opened once, on the data and code the fit used."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from friction.freeze import digest, fingerprint
from friction.intake.dataset import data_hash, read_tables
from friction.run import final as F
from friction.run.results import CHECKLIST, render
from friction.synth.generate import generate_profile, write

TRUTHS = ["reported_nav", "unsmoothed_nav", "unsmoothed_nav_manager"]


def _metrics(mae: float) -> dict[str, Any]:
    return {
        "n": 40,
        "mae": mae,
        "mean_signed": 0.01,
        "signed_p": 0.4,
        "coverage": 0.8,
        "leakage_p": 0.3,
        "horizons": {"daily": 0.5, "weekly": 0.4, "quarterly": 0.3},
        "realised_bps": -10.0,
        "n_dates": 25,
        "groups": {
            "period": {
                "calm": {
                    "n": 30,
                    "mae": mae,
                    "coverage": 0.8,
                    "leakage_p": 0.4,
                    "realised_bps": -5.0,
                }
            }
        },
    }


def results() -> dict[str, Any]:
    return {
        "run": "runs/x",
        "data": "data/x",
        "data_hash": "a" * 64,
        "synthetic": True,
        "spec": {"hash": "b" * 64, "matches_frozen": False, "frozen_label": None},
        "opened": {"at": "2027-01-01T00:00:00+00:00"},
        "test_window": ["2023-06-30", "2024-12-31"],
        "selection_truth": "unsmoothed_nav_manager",
        "selection": {"routes": {"buyout": "layer1"}, "correction": False},
        "thresholds": {
            "mae_vs_b2_max_ratio": 0.8,
            "signed_error_p_min": 0.05,
            "coverage_80": [0.77, 0.83],
            "leakage_p_min": 0.05,
        },
        "test": {t: {"assembled": _metrics(0.1), "B2": _metrics(0.12)} for t in TRUTHS},
        "exits_test": {},
        "multiples": {},
        "layer2_test": {"n": 0},
        "spec_trials": 5,
    }


def test_the_results_report_renders_from_saved_results_alone() -> None:
    text = render(results())
    assert "opened once, at 2027-01-01" in text
    assert "| MAE | 10.0% against B2 12.0% | ≤ 0.8 × B2 | no |" in text
    assert all(item in text for item in CHECKLIST)
    assert "No trades in the test window" in text


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    write(generate_profile("small", 7), data)
    run = tmp_path / "run"
    run.mkdir()
    meta = {
        "data": str(data),
        "data_hash": data_hash(read_tables(data)),
        "spec": {"hash": digest(fingerprint())},
        "stages": {"state": {"done": True}, "report": {"done": True}},
    }
    (run / "run.json").write_text(json.dumps(meta))
    return run


def test_the_window_needs_the_flag_and_opens_once(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def fake(run: Path, meta: dict, tables: dict, ablations: bool, log: Any) -> dict:  # type: ignore[type-arg]
        calls.append(meta["test_opened"]["status"])
        return results()

    monkeypatch.setattr(F, "_compute", fake)
    with pytest.raises(F.FinalRefused, match="--open-test-window"):
        F.final_report(run_dir, open_test_window=False, log=lambda _: None)
    assert calls == []
    F.final_report(run_dir, open_test_window=True, log=lambda _: None)
    assert calls == ["computing"], "recorded as opened before anything was computed"
    opened = json.loads((run_dir / "run.json").read_text())["test_opened"]
    assert opened["status"] == "done"
    said: list[str] = []
    F.final_report(run_dir, open_test_window=True, log=said.append)
    assert calls == ["computing"], "a second call only re-renders"
    assert any("re-rendering" in s for s in said)
    assert (run_dir / "results-report.md").exists()


def test_an_interrupted_opening_resumes(run_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_: Any) -> dict:  # type: ignore[type-arg]
        raise RuntimeError("stopped")

    monkeypatch.setattr(F, "_compute", boom)
    with pytest.raises(RuntimeError):
        F.final_report(run_dir, open_test_window=True, log=lambda _: None)
    monkeypatch.setattr(F, "_compute", lambda *_: results())
    said: list[str] = []
    F.final_report(run_dir, open_test_window=False, log=said.append)
    assert any("resuming the opening" in s for s in said)


def test_changed_data_or_code_is_refused(run_dir: Path) -> None:
    meta = json.loads((run_dir / "run.json").read_text())
    (run_dir / "run.json").write_text(json.dumps({**meta, "data_hash": "x"}))
    with pytest.raises(F.FinalRefused, match="dataset changed"):
        F.final_report(run_dir, open_test_window=True)
    (run_dir / "run.json").write_text(json.dumps({**meta, "spec": {"hash": "x"}}))
    with pytest.raises(F.FinalRefused, match="code or configuration changed"):
        F.final_report(run_dir, open_test_window=True)
    (run_dir / "run.json").write_text(json.dumps({**meta, "stages": {}}))
    with pytest.raises(F.FinalRefused, match="not finished"):
        F.final_report(run_dir, open_test_window=True)


def test_continue_walk_fits_once_a_quarter_from_the_current_state() -> None:
    class Counting:
        name = "counting"

        def __init__(self) -> None:
            self.fits: list[pd.Timestamp] = []

        def fit(self, snap: Any, window_start: Any) -> None:
            self.fits.append(snap.at)

        def value(self, snap: Any, fund_ids: list[str]) -> pd.DataFrame:
            return pd.DataFrame({"point": 1.0}, index=pd.Index(fund_ids, name="fund_id"))

    from friction.store import PointInTimeStore

    days = pd.to_datetime(["2023-04-10", "2023-05-10", "2023-07-10"], utc=True)
    ev = pd.DataFrame({"fund_id": "F1", "as_of": days, "truth": 1.0})
    m = Counting()
    out = F.continue_walk(m, PointInTimeStore({}), ev)
    assert len(out) == 3 and len(m.fits) == 2
    assert m.fits[0] == days[0] - pd.DateOffset(months=3)
