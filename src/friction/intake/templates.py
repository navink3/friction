"""Blank templates and the data dictionary, generated from the contract (`friction templates`).

A data provider fills one CSV per table, or delivers its own files and a mapping file. The
dictionary says, for every column, what it means, its type and unit, whether it is required,
the allowed values and an example, so nothing has to be guessed from the code.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import yaml

from friction.contract.doc import CLASS_TITLES
from friction.contract.tables import TABLES, Col, Table

EXAMPLES = {
    "timestamp": "2024-03-31T23:59:00+00:00",
    "currency": "USD",
    "float": "1250000.0",
    "int": "3",
    "bool": "true",
    "str": "text",
}
ID_EXAMPLES = {
    "fund_id": "F0001",
    "manager_id": "M001",
    "stake_id": "S0001",
    "company_id": "C0001",
    "instrument_id": "EQ-MKT",
}


def example(col: Col) -> str:
    if col.kind == "enum" and col.enum is not None:
        return next(iter(col.enum)).value
    if col.kind == "id":
        return ID_EXAMPLES.get(col.name, f"{col.name.removesuffix('_id').upper()}-001")
    if col.bounds == (0.0, 1.0):
        return "0.08"
    return EXAMPLES.get(col.kind, "")


def _allowed(col: Col) -> str:
    if col.kind == "enum" and col.enum is not None:
        return ", ".join(m.value for m in col.enum)
    if col.bounds is not None:
        lo, hi = col.bounds
        return f"{'' if lo is None else f'≥ {lo:g}'}{', ' if lo is not None and hi else ''}" + (
            "" if hi is None else f"≤ {hi:g}"
        )
    return ""


def dictionary_rows() -> list[dict[str, Any]]:
    rows = []
    for t in TABLES.values():
        for c in t.all_columns:
            if c.name == "source":
                continue
            rows.append(
                {
                    "table": t.name,
                    "class": t.data_class,
                    "column": c.name,
                    "type": c.kind,
                    "unit": c.unit,
                    "required": "yes" if not c.nullable else "no",
                    "key": "yes" if c.name in t.key else "no",
                    "allowed": _allowed(c),
                    "example": example(c),
                    "meaning": c.description,
                }
            )
    return rows


def _table_md(t: Table) -> list[str]:
    lines = [f"### `{t.name}`", "", t.description, ""]
    if t.used_for:
        lines.append(f"Used for: {t.used_for}.")
    lines.append(f"One row per {', '.join(f'`{k}`' for k in t.key)}.")
    if t.known_after_as_of:
        lines.append("`known_at` may not be earlier than `as_of`.")
    else:
        lines.append("`known_at` may be earlier than `as_of` (announced before it applies).")
    lines += [
        "",
        "| Column | Type | Unit | Required | Allowed | Example | Meaning |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in (r for r in dictionary_rows() if r["table"] == t.name):
        lines.append(
            f"| `{r['column']}` | {r['type']} | {r['unit']} | {r['required']} | {r['allowed']} "
            f"| `{r['example']}` | {r['meaning']} |"
        )
    return [*lines, ""]


def dictionary_md() -> str:
    parts = [
        "# Data dictionary",
        "",
        "Generated from the data contract by `friction templates`; do not edit by hand.",
        "",
        "Rules for every table:",
        "",
        "- `as_of` is the moment a row describes; `known_at` the moment it became available."
        " A 31 March NAV received on 20 May has `as_of` 31 March and `known_at` 20 May."
        " Without real knowledge dates every backtest overstates accuracy.",
        "- Times carry a zone (`2024-03-31T23:59:00+00:00`), or the mapping file states one.",
        "- A correction is a new row with the same key and a later `known_at`; never overwrite.",
        "- A field the source cannot fill stays empty. The model then drops a tier and says so;"
        " never fill a gap with a guess.",
        "- Money is in the row's `currency`; rates and shares are decimals (0.08 = 8%) unless"
        " the mapping file says `percent`.",
        "",
    ]
    for cls, title in CLASS_TITLES.items():
        parts += [f"## {title}", ""]
        for t in TABLES.values():
            if t.data_class == cls:
                parts += _table_md(t)
    return "\n".join(parts).rstrip() + "\n"


def template_mapping() -> dict[str, Any]:
    """A mapping that reads the templates as filled in: contract names, zoned times."""
    return {
        "source": "my-source",
        "kind": "real",
        "timezone": "UTC",
        "files": [
            {
                "path": f"{t.name}.csv",
                "table": t.name,
                "columns": {
                    c.name: c.name for c in t.all_columns if c.name not in ("known_at", "source")
                },
                "known_at": {"column": "known_at"},
            }
            for t in TABLES.values()
        ],
    }


def write_templates(out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for t in TABLES.values():
        path = out / f"{t.name}.csv"
        with path.open("w", newline="") as f:
            csv.writer(f).writerow([c.name for c in t.all_columns if c.name != "source"])
        written.append(path)
    rows = dictionary_rows()
    path = out / "data-dictionary.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    written.append(path)
    (out / "data-dictionary.md").write_text(dictionary_md())
    (out / "mapping.yaml").write_text(
        "# Reads the templates as filled in. Copy to mappings/<source>.yaml, set `source`,\n"
        "# and delete the entries of tables you do not deliver.\n"
        + yaml.safe_dump(template_mapping(), sort_keys=False)
    )
    written += [out / "data-dictionary.md", out / "mapping.yaml"]
    return written
