"""Write contract tables out as raw source files with a mapping that reads them back.

For proving the intake and for the rehearsal on synthetic data: synthetic data is exported the way a
data vendor might deliver it, then ingested as if it were real. `plain` keeps contract
column names and UTC times. `messy` renames columns, gives money in millions and rates in
percent, cash flows as cumulative totals, labels instead of codes, vendor fund and manager
codes, and local times in London, for the main Class A tables.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import pandas as pd
import yaml

from friction.contract.tables import TABLES

ZONE = "Europe/London"
STAMP = "%d/%m/%Y %H:%M:%S"
LARGE = {"market_series"}  # written as parquet
MESSY = {"managers", "funds", "fund_terms", "fund_nav", "fund_cashflows"}
MILLIONS = {
    "funds": ["fund_size"],
    "fund_nav": [
        "nav",
        "total_commitments",
        "paid_in_total",
        "distributed_total",
        "unfunded_total",
        "subscription_line_balance",
        "nav_facility_balance",
    ],
    "fund_cashflows": ["amount"],
}
PERCENT = {"fund_terms": ["mgmt_fee_rate_ip", "mgmt_fee_rate_post", "hurdle_rate", "carry_rate"]}
CUMULATIVE = {"fund_cashflows": {"columns": ["amount"], "by": ["fund_id", "flow_type"]}}
LABELLED = {"funds": ["strategy"], "fund_nav": ["nav_type"], "fund_cashflows": ["flow_type"]}
VENDOR_IDS = {"fund_id": ("funds", "PQ-F"), "manager_id": ("managers", "PQ-M")}


def _title(name: str) -> str:
    return name.replace("_", " ").title()


def _label(code: str) -> str:
    return code.replace("_", " ").title()


def _iso(s: pd.Series) -> pd.Series:
    return s.dt.strftime("%Y-%m-%dT%H:%M:%S%z").where(s.notna())


def export_raw(
    tables: dict[str, pd.DataFrame],
    out: Path,
    style: Literal["plain", "messy"] = "plain",
    source: str = "synth",
    kind: Literal["real", "synthetic"] = "synthetic",
) -> Path:
    """Write raw files under `out` and the mapping as `out/mapping.yaml`; return its path."""
    out.mkdir(parents=True, exist_ok=True)
    codes: dict[str, dict[str, str]] = {}
    id_maps: dict[str, Any] = {}
    if style == "messy":
        (out / "ids").mkdir(exist_ok=True)
        for col, (owner, prefix) in VENDOR_IDS.items():
            ours = sorted(tables[owner][col].dropna().astype(str).unique())
            codes[col] = {v: f"{prefix}{i:05d}" for i, v in enumerate(ours)}
            pd.DataFrame({"code": list(codes[col].values()), col: ours}).to_csv(
                out / "ids" / f"{col}.csv", index=False
            )
            id_maps[col] = {"file": f"ids/{col}.csv", "source": "code", "contract": col}
    files: list[dict[str, Any]] = []
    for name, df in tables.items():
        df = df[TABLES[name].column_names].drop(columns="source")
        if style == "messy" and name in MESSY:
            df, spec = _messy(name, df, codes)
        else:
            df, spec = _plain(name, df)
        suffix = "parquet" if name in LARGE else "csv"
        spec = {"path": f"{name}.{suffix}", "table": name, **spec}
        if suffix == "parquet":
            df.to_parquet(out / spec["path"], index=False)
        else:
            df.to_csv(out / spec["path"], index=False)
        files.append(spec)
    mapping: dict[str, Any] = {
        "source": source,
        "kind": kind,
        "timezone": ZONE if style == "messy" else "UTC",
    }
    if id_maps:
        mapping["id_maps"] = id_maps
    mapping["files"] = files
    path = out / "mapping.yaml"
    path.write_text(yaml.safe_dump(mapping, sort_keys=False, allow_unicode=True))
    return path


def _plain(name: str, df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    df = df.copy()
    for c in TABLES[name].all_columns:
        if c.kind == "timestamp" and c.name in df.columns:
            df[c.name] = _iso(df[c.name])
    spec = {
        "columns": {c: c for c in df.columns if c != "known_at"},
        "known_at": {"column": "known_at"},
    }
    return df, spec


def _messy(
    name: str, df: pd.DataFrame, codes: dict[str, dict[str, str]]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """`df` in a vendor's shape, and the mapping entry that undoes each change."""
    table = TABLES[name]
    df = df.copy()
    spec: dict[str, Any] = {}
    if name in CUMULATIVE:  # on contract values, in the order the intake will use
        cum = CUMULATIVE[name]
        order = list(dict.fromkeys([*cum["by"], "as_of", "known_at", *table.key]))
        df = df.sort_values(order, kind="stable")
        for c in cum["columns"]:
            df[c] = df.groupby(cum["by"], sort=False)[c].cumsum()
        spec["cumulative"] = cum
    ids = [c for c in codes if c in df.columns]
    for c in ids:
        df[c] = df[c].map(lambda v, m=codes[c]: m.get(str(v), v) if pd.notna(v) else v)
    if ids:
        spec["ids"] = ids
    if name in MILLIONS:
        for c in MILLIONS[name]:
            df[c] = df[c] / 1e6
        spec["scale"] = dict.fromkeys(MILLIONS[name], 1e6)
    if name in PERCENT:
        for c in PERCENT[name]:
            df[c] = df[c] * 100.0
        spec["percent"] = PERCENT[name]
    values: dict[str, dict[str, str]] = {}
    for c in LABELLED.get(name, []):
        values[c] = {_label(v): v for v in sorted(df[c].dropna().astype(str).unique())}
        df[c] = df[c].map(lambda v: _label(str(v)) if pd.notna(v) else v)
    if values:
        spec["values"] = values
    stamps = [c.name for c in table.all_columns if c.kind == "timestamp" and c.name in df.columns]
    for c in stamps:
        df[c] = df[c].dt.tz_convert(ZONE).dt.strftime(STAMP).where(df[c].notna())
    spec["dates"] = {c: {"format": STAMP} for c in stamps}
    spec["columns"] = {c: _title(c) for c in df.columns if c != "known_at"}
    spec["known_at"] = {"column": _title("known_at")}
    return df.rename(columns=_title), spec
