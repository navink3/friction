"""The fingerprint changes when code changes, and fit refuses unfrozen code."""

from __future__ import annotations

from pathlib import Path

import pytest

from pe_model import freeze as F


def test_fingerprint_covers_code_config_and_lock() -> None:
    names = set(F.fingerprint())
    assert "uv.lock" in names and "pyproject.toml" in names
    assert any(n.startswith("src/pe_model/layer1/") for n in names)
    assert any(n.startswith("config/") for n in names)
    assert "config/frozen.yaml" not in names


def test_verify_detects_a_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(F, "FROZEN", tmp_path / "frozen.yaml")
    F.freeze("test")
    assert F.verify() == (True, [])
    real = F.fingerprint()
    some = next(iter(real))
    monkeypatch.setattr(F, "fingerprint", lambda: {**real, some: "changed"})
    ok, changed = F.verify()
    assert not ok and changed == [some]


def test_fit_refuses_real_data_without_a_freeze(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Unfrozen code may meet synthetic data only."""
    import json

    from pe_model.cli import main

    monkeypatch.setattr(F, "FROZEN", tmp_path / "missing.yaml")
    data = tmp_path / "real"
    (data / "tables").mkdir(parents=True)
    (data / "manifest.json").write_text(json.dumps({"kind": "real"}))
    assert main(["fit", "--data", str(data), "--out", str(tmp_path / "run")]) == 1
    assert "not synthetic" in capsys.readouterr().out
    assert not (tmp_path / "run").exists(), "nothing is written for a refused fit"
