"""Render the contract tables as Markdown (docs/spec/data-contract-tables.md)."""

from __future__ import annotations

from pe_model.contract.tables import TABLES, Col, Table

CLASS_TITLES = {
    "ref": "Reference tables: stable identifiers",
    "A": "Class A: fund reports",
    "B": "Class B: portfolio holdings",
    "C": "Class C: secondary transactions",
    "D": "Class D: public markets",
}


def _type(col: Col) -> str:
    if col.kind == "enum" and col.enum is not None:
        return "one of: " + ", ".join(f"`{m.value}`" for m in col.enum)
    label = {"timestamp": "UTC timestamp", "id": "identifier", "currency": "ISO 4217"}.get(
        col.kind, col.kind
    )
    if col.bounds is not None:
        lo, hi = col.bounds
        if (lo, hi) == (0.0, 1.0):
            label += ", 0 to 1"
        elif lo is not None and hi is None:
            label += f", ≥ {lo:g}"
        elif lo is not None and hi is not None:
            label += f", {lo:g} to {hi:g}"
    if col.unit:
        label += f" ({col.unit})"
    return label


def _table(t: Table) -> str:
    lines = [f"### `{t.name}`", "", t.description, ""]
    lines.append(f"Key: {', '.join(f'`{k}`' for k in t.key)}.")
    if t.used_for:
        lines.append(f"Used for: {t.used_for}.")
    if not t.known_after_as_of:
        lines.append("May be known before its `as_of` (reference or terms data).")
    lines += ["", "| Column | Type | Required | Meaning |", "|---|---|---|---|"]
    for c in t.all_columns:
        required = "no" if c.nullable else "**yes**"
        lines.append(f"| `{c.name}` | {_type(c)} | {required} | {c.description} |")
    return "\n".join(lines)


def render() -> str:
    parts = [
        "# Data contract: tables",
        "",
        "Generated from `src/pe_model/contract/tables.py` by `pe-model contract-doc`. "
        "Do not edit by hand; `tests/contract/test_doc.py` fails if this file is out of date.",
        "The rules behind the tables are in `data-contract.md`.",
        "",
        f"{len(TABLES)} tables. Every table also carries `as_of`, `known_at` and `source`.",
    ]
    for cls, title in CLASS_TITLES.items():
        parts += ["", f"## {title}", ""]
        parts += [_table(t) + "\n" for t in TABLES.values() if t.data_class == cls]
    return "\n".join(parts).rstrip() + "\n"
