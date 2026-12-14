"""Templates and the data dictionary follow the contract exactly."""

from __future__ import annotations

import csv
from pathlib import Path

from pe_model.contract.tables import TABLES
from pe_model.intake.mapping import Mapping
from pe_model.intake.templates import dictionary_rows, template_mapping, write_templates


def test_one_template_per_table_with_the_contract_columns(tmp_path: Path) -> None:
    write_templates(tmp_path)
    for name, t in TABLES.items():
        with (tmp_path / f"{name}.csv").open() as f:
            header = next(csv.reader(f))
        assert header == [c.name for c in t.all_columns if c.name != "source"], name
    assert (tmp_path / "data-dictionary.md").read_text().count("### `") == len(TABLES)


def test_the_dictionary_covers_every_column_once() -> None:
    rows = dictionary_rows()
    keys = [(r["table"], r["column"]) for r in rows]
    assert len(keys) == len(set(keys))
    expected = {(t.name, c.name) for t in TABLES.values() for c in t.all_columns}
    assert set(keys) == {k for k in expected if k[1] != "source"}
    assert all(r["example"] != "" for r in rows if r["type"] != "str")


def test_the_template_mapping_reads_the_templates() -> None:
    m = Mapping.model_validate(template_mapping())
    assert {f.table for f in m.files} == set(TABLES)
    for f in m.files:
        assert f.known_at.column == "known_at"
