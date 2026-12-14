"""The generated instructions match the configuration and code."""

from __future__ import annotations

from pathlib import Path

from pe_model.run.docs import data_requirements, model_cards

DOCS = Path(__file__).resolve().parents[2] / "docs" / "reference"


def test_model_cards_are_up_to_date() -> None:
    assert (DOCS / "model-cards.md").read_text() == model_cards(), "run `pe-model model-docs`"


def test_data_requirements_are_up_to_date() -> None:
    assert (DOCS / "data-requirements.md").read_text() == data_requirements(), (
        "run `pe-model model-docs`"
    )


def test_the_cards_quote_the_frozen_numbers() -> None:
    from pe_model import config

    text = model_cards()
    cut = config.load("cutoffs")["model_selection"]
    assert f"{cut['layer2_learned_min_trades_per_strategy']} labelled trades" in text
    assert "class FeedForwardEnsemble" not in text or "def __init__" in text
    assert 'Rung("ridge"' in text or '"ridge"' in text


def test_the_runbook_names_only_real_commands() -> None:
    import re

    from pe_model.cli import main

    text = (DOCS / "training-runbook.md").read_text()
    commands = set(re.findall(r"^pe-model ([a-z0-9-]+)", text, flags=re.MULTILINE))
    assert commands >= {"templates", "ingest", "check-data", "fit", "final-report", "value"}
    for c in commands:
        try:
            main([c, "--help"])
        except SystemExit as exc:
            assert exc.code == 0, c


def test_the_phase_2c_cards_name_every_added_feature_and_plot() -> None:
    from pe_model.evaluate.features import COMPANY_EXTRA, STAKE_EXTRA
    from pe_model.evaluate.plots import PLOTS

    text = model_cards()
    for name in (*COMPANY_EXTRA, *STAKE_EXTRA, *PLOTS):
        assert f"`{name}`" in text, name
