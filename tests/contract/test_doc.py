"""The generated contract document matches the code."""

from pathlib import Path

from pe_model.contract.doc import render

DOC = Path(__file__).resolve().parents[2] / "docs/spec/data-contract-tables.md"


def test_contract_doc_is_up_to_date() -> None:
    assert DOC.exists(), "run `uv run pe-model contract-doc`"
    assert DOC.read_text(encoding="utf-8") == render(), "run `uv run pe-model contract-doc`"
