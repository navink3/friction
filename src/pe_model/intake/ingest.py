"""The generic adapter: raw source files + a mapping file -> contract tables.

It never invents a value. A contract column the source cannot fill stays empty (the model
drops a tier). Every rule that supplies something the source did not say
outright (a knowledge date from a lag, a time zone, a time of day, a constant) is an
assumption and is written to the intake log with the number of rows it touched. Anything
it cannot map (an unknown label, an unmapped identifier, a non-number) stops the intake.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from pandera.errors import SchemaErrors

from pe_model.contract.tables import TABLES, Col, coerce, validate
from pe_model.intake.dataset import data_hash, table_hash
from pe_model.intake.mapping import DateSpec, FileMap, Mapping, load

TRUE = {"true", "t", "yes", "y", "1"}
FALSE = {"false", "f", "no", "n", "0"}


class IntakeError(RuntimeError):
    """The raw data cannot be mapped as the mapping file says; nothing is written."""


@dataclass
class IntakeLog:
    entries: list[dict[str, Any]] = field(default_factory=list)

    def add(self, kind: str, where: str, message: str, rows: int | None = None) -> None:
        self.entries.append({"kind": kind, "where": where, "message": message, "rows": rows})

    @property
    def errors(self) -> list[dict[str, Any]]:
        return [e for e in self.entries if e["kind"] == "error"]

    def render(self, title: str) -> str:
        lines = [f"# {title}", ""]
        for kind, heading in (
            ("error", "Errors (nothing was written)"),
            ("assumption", "Assumptions"),
            ("note", "Notes"),
        ):
            rows = [e for e in self.entries if e["kind"] == kind]
            if not rows:
                continue
            lines += [f"## {heading}", "", "| Where | What | Rows |", "|---|---|---|"]
            for e in rows:
                n = "" if e["rows"] is None else f"{e['rows']:,}"
                lines.append(f"| {e['where']} | {e['message']} | {n} |")
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"


def _read(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path, dtype=str, keep_default_na=True)
    raise IntakeError(f"{path.name}: only .csv and .parquet files are read; save it as one")


def _id_table(m: Mapping, raw_dir: Path, name: str) -> dict[str, str]:
    spec = m.id_maps[name]
    t = _read(raw_dir / spec.file).astype(str)
    if t[spec.source].duplicated().any():
        raise IntakeError(f"id map {spec.file}: a source code appears twice")
    return dict(zip(t[spec.source], t[spec.contract], strict=True))


def _has_time(raw: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(raw):
        return bool((raw.dropna() != raw.dropna().dt.normalize()).any())
    return bool(raw.dropna().astype(str).str.contains(":").any())


def _parse_time(
    raw: pd.Series, spec: DateSpec, m: Mapping, where: str, log: IntakeLog
) -> pd.Series:
    """Parse to UTC. A value without a zone takes the mapping's zone; a value without a
    time of day takes the mapping's default time. Both are logged as assumptions."""
    n = int(raw.notna().sum())
    if isinstance(raw.dtype, pd.DatetimeTZDtype):
        return raw.dt.tz_convert("UTC")
    if pd.api.types.is_datetime64_dtype(raw):
        parsed, given_zone = raw, False
    else:
        text = raw.astype("string").str.strip()
        given_zone = bool(text.dropna().str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$").any())
        try:
            parsed = pd.to_datetime(text, format=spec.format, utc=given_zone)
        except (ValueError, TypeError) as exc:
            raise IntakeError(f"{where}: cannot read dates ({exc})") from exc
    if given_zone:
        return parsed.dt.tz_convert("UTC")
    if not _has_time(raw):
        time = spec.time or m.default_time
        parsed = parsed + pd.Timedelta(f"{time}:00" if time.count(":") == 1 else time)
        log.add("assumption", where, f"dates without a time of day set to {time}", n)
    elif spec.time:
        raise IntakeError(f"{where}: `time` is set but the values already carry a time")
    zone = spec.timezone or m.timezone
    try:
        local = parsed.dt.tz_localize(zone, ambiguous="raise", nonexistent="raise")
    except Exception as exc:
        raise IntakeError(f"{where}: times are not unique in {zone} ({exc})") from exc
    log.add("assumption", where, f"times without a zone read as {zone}", n)
    return local.dt.tz_convert("UTC")


def _numbers(df: pd.DataFrame, col: Col, where: str, missing: Sequence[str] = ()) -> pd.Series:
    s = df[col.name]
    if pd.api.types.is_numeric_dtype(s):
        return s.astype("float64")
    # No separator is stripped: "1,5" may mean 1.5 or 15, and guessing would be silent.
    text = s.astype("string").str.strip()
    if missing:  # the mapping names the source's own text for "no value"
        text = text.mask(text.isin(list(missing)))
    out = pd.to_numeric(text, errors="coerce")
    bad = text[out.isna() & text.notna() & (text != "")]
    if len(bad):
        raise IntakeError(f"{where}.{col.name}: not a number: {bad.iloc[0]!r} ({len(bad)} rows)")
    return out.astype("float64")


def _bools(s: pd.Series, where: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.astype("boolean")
    text = s.astype("string").str.strip().str.lower()
    out = pd.Series(pd.NA, index=s.index, dtype="boolean")
    out[text.isin(TRUE)] = True
    out[text.isin(FALSE)] = False
    bad = text[out.isna() & text.notna() & (text != "")]
    if len(bad):
        raise IntakeError(f"{where}: not true or false: {bad.iloc[0]!r} ({len(bad)} rows)")
    return out


def _one_file(
    fm: FileMap, m: Mapping, raw_dir: Path, ids: dict[str, dict[str, str]], log: IntakeLog
) -> pd.DataFrame:
    where = f"{fm.path} -> {fm.table}"
    path = raw_dir / fm.path
    if not path.exists():
        raise IntakeError(f"{where}: file not found")
    raw = _read(path)
    wanted = list(fm.columns.values()) + ([fm.known_at.column] if fm.known_at.column else [])
    missing = [c for c in wanted if c not in raw.columns]
    if missing:
        raise IntakeError(f"{where}: source columns not in the file: {missing}")
    ignored = sorted(set(raw.columns) - set(wanted))
    if ignored:
        log.add("note", where, f"source columns not mapped: {', '.join(map(str, ignored))}")
    table = TABLES[fm.table]
    cols = {c.name: c for c in table.all_columns}
    df = pd.DataFrame({c: raw[s] for c, s in fm.columns.items()}, index=raw.index)
    for c, v in fm.constants.items():
        df[c] = v
        log.add("assumption", where, f"`{c}` set to {v!r} on every row", len(df))
    for c, labels in fm.values.items():  # noqa: PD011 - the mapping's `values`, not pandas
        enum = cols[c].enum
        allowed = {e.value for e in enum} if enum is not None else set()
        mapped = df[c].map(lambda v, lab=labels: lab.get(str(v), v) if pd.notna(v) else v)
        unknown = sorted({str(v) for v in mapped.dropna() if allowed and str(v) not in allowed})
        if unknown:
            raise IntakeError(f"{where}.{c}: labels with no mapping: {unknown[:5]}")
        df[c] = mapped
    for c in fm.ids:
        codes = df[c].astype("string")
        df[c] = codes.map(ids[c]).astype(object)
        unmapped = sorted(set(codes[df[c].isna() & codes.notna()]))
        if unmapped:
            raise IntakeError(f"{where}.{c}: codes not in the id map: {unmapped[:5]}")
    for c in df.columns:
        col = cols[c]
        if col.kind in ("float", "int"):
            df[c] = _numbers(df, col, where, fm.missing)
        elif col.kind == "bool":
            df[c] = _bools(df[c], f"{where}.{c}")
    for c in fm.drop_empty:
        blank = df[c].isna()
        if blank.any():
            df = df[~blank]
            log.add("note", where, f"rows with no `{c}` left out", int(blank.sum()))
    for c, factor in fm.scale.items():
        df[c] = df[c] * factor
    for c in fm.percent:
        df[c] = df[c] / 100.0
    for c in df.columns:
        if cols[c].kind == "timestamp":
            df[c] = _parse_time(df[c], fm.dates.get(c, DateSpec()), m, f"{where}.{c}", log)
    if "as_of" not in df.columns:
        raise IntakeError(f"{where}: as_of is not mapped")
    rule = fm.known_at
    if rule.column is not None:
        spec = fm.dates.get("known_at", DateSpec())
        df["known_at"] = _parse_time(raw[rule.column], spec, m, f"{where}.known_at", log)
    elif rule.lag_days is not None:
        known = df["as_of"] + pd.Timedelta(days=rule.lag_days)
        if rule.time:
            local = known.dt.tz_convert(m.timezone).dt.normalize() + pd.Timedelta(rule.time + ":00")
            known = local.dt.tz_convert("UTC")
        df["known_at"] = known
        at = f" at {rule.time} {m.timezone}" if rule.time else ""
        log.add("assumption", where, f"known_at = as_of + {rule.lag_days:g} days{at}", len(df))
    else:
        df["known_at"] = df["as_of"]
        log.add("assumption", where, "known_at = as_of (published when it describes)", len(df))
    if fm.cumulative is not None:
        order = [*fm.cumulative.by, "as_of", "known_at", *table.key]
        df = df.sort_values(list(dict.fromkeys(order)), kind="stable")
        for c in fm.cumulative.columns:
            first = df.groupby(fm.cumulative.by, sort=False)[c].transform("first")
            step = df.groupby(fm.cumulative.by, sort=False)[c].diff().fillna(first)
            negative = int((step < 0).sum())
            if negative:
                log.add("note", where, f"`{c}`: cumulative total fell {negative} times", negative)
            df[c] = step
        log.add("note", where, f"cumulative {fm.cumulative.columns} turned into amounts")
    if "source" not in df.columns:
        df["source"] = m.source
    empty = [c.name for c in table.columns if c.name not in df.columns]
    if empty:
        log.add("note", where, f"left empty (not in this source): {', '.join(empty)}")
    out = coerce(fm.table, df.reset_index(drop=True))
    for c in out.columns:  # missing text is None, as in tables built in memory
        if out[c].dtype == object:
            out[c] = out[c].astype(object).where(out[c].notna(), None)
    return out


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ingest(mappings: list[Path], raw_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Map every file of every mapping, validate each table, then write the dataset.
    On any error nothing is written but the intake log, and IntakeError is raised."""
    log = IntakeLog()
    frames: dict[str, list[pd.DataFrame]] = {}
    loaded: list[Mapping] = []
    for mp in mappings:
        try:
            m = load(mp)
        except Exception as exc:
            log.add("error", mp.name, f"mapping file is not valid: {exc}")
            continue
        loaded.append(m)
        try:
            ids = {name: _id_table(m, raw_dir, name) for name in m.id_maps}
            for fm in m.files:
                frame = _one_file(fm, m, raw_dir, ids, log)
                frames.setdefault(fm.table, []).append(frame)
        except (IntakeError, ValueError, KeyError) as exc:
            log.add("error", mp.name, str(exc))
    tables: dict[str, pd.DataFrame] = {}
    for name, parts in frames.items():
        df = pd.concat(parts, ignore_index=True)
        try:
            tables[name] = validate(name, df)
        except SchemaErrors as exc:
            cases = exc.failure_cases
            for (column, check), g in cases.groupby(["column", "check"], dropna=False):
                sample = ", ".join(map(str, g["failure_case"].head(3)))
                log.add("error", name, f"`{column}` fails {check}: {sample}", len(g))
    out_dir.mkdir(parents=True, exist_ok=True)
    if log.errors:
        (out_dir / "intake-log.md").write_text(log.render("Intake log: failed"))
        raise IntakeError(f"{len(log.errors)} errors; see {out_dir / 'intake-log.md'}")
    (out_dir / "tables").mkdir(exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(out_dir / "tables" / f"{name}.parquet", index=False)
    raw_files = sorted({f.path for m in loaded for f in m.files} | _id_files(loaded))
    manifest = {
        "kind": "synthetic" if loaded and all(m.kind == "synthetic" for m in loaded) else "real",
        "sources": [m.source for m in loaded],
        "ingested_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "mappings": {mp.name: _sha(mp) for mp in mappings},
        "raw_files": {p: _sha(raw_dir / p) for p in raw_files},
        "rows": {k: len(v) for k, v in tables.items()},
        "tables": {k: table_hash(v) for k, v in tables.items()},
        "data_hash": data_hash(tables),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (out_dir / "intake-log.md").write_text(log.render("Intake log"))
    (out_dir / "intake-log.jsonl").write_text("".join(json.dumps(e) + "\n" for e in log.entries))
    return manifest


def _id_files(mappings: list[Mapping]) -> set[str]:
    return {spec.file for m in mappings for spec in m.id_maps.values()}
