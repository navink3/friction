"""The mapping file: how one source's raw files become contract tables.

One YAML file per source, in `mappings/`. Example (every key but `source`, `files`, and each
file's `path`, `table` and `known_at` is optional):

```yaml
source: preqin-2027-01        # written to every row's `source` column
kind: real                    # real | synthetic (only synthetic data may meet unfrozen code)
timezone: America/New_York    # zone of dates and times given without one
default_time: "23:59"         # time of day for values that give only a date
id_maps:                      # source codes -> contract identifiers
  fund_id: {file: ids/funds.csv, source: code, contract: fund_id}
files:
  - path: navs.csv            # relative to the raw folder; .csv or .parquet
    table: fund_nav
    columns: {fund_id: Fund Code, nav: NAV (m), as_of: Date, nav_type: Type}  # contract: source
    constants: {currency: USD}
    values: {nav_type: {Q: quarterly_unaudited, A: annual_audited}}
    ids: [fund_id]            # mapped through `id_maps`
    scale: {nav: 1000000}     # multiply after reading
    dates: {as_of: {format: "%d/%m/%Y"}}
    known_at: {lag_days: 60, time: "09:00"}
  - path: flows.csv
    table: fund_cashflows
    columns: {flow_id: Ref, fund_id: Fund Code, flow_type: Type, amount: Cumulative,
              as_of: Value Date}
    ids: [fund_id]
    values: {flow_type: {Call: capital_call, Distribution: distribution}}
    cumulative: {columns: [amount], by: [fund_id, flow_type]}  # running totals given
    known_at: {column: Notice Date}
  - path: terms.csv
    table: fund_terms
    columns: {fund_id: Fund Code, hurdle_rate: Hurdle %, carry_rate: Carry %, as_of: Date}
    ids: [fund_id]
    percent: [hurdle_rate, carry_rate]  # given as 8 for 8%
    known_at: {column: Date}
  - path: DGS10.csv           # a public series as its publisher writes it (FRED, D-11)
    table: market_series
    columns: {as_of: observation_date, value: DGS10}
    constants: {instrument_id: RATE-UST10Y, field: level, unit: decimal}
    missing: ["."]            # text in a number column that means "no value"
    drop_empty: [value]       # leave out rows with no value there (market holidays)
    percent: [value]
    known_at: {lag_days: 1}
```

`known_at` is the moment a record became available. It is set by exactly one rule:
`{column: <source column>}` when the source records it; `{lag_days: N}` (as_of plus N days)
when it does not; `{same_as_as_of: true}` for data published at the moment it describes,
such as a closing price. The last two are assumptions, logged with the rows they touch.

Public series (FRED and the like) come in through the same files: download each series as
a CSV and map it as above. `mappings/examples/fred.yaml` is a worked example. Nothing in
this package connects to a network.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from pe_model.contract.tables import TABLES


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class IdMap(_Strict):
    file: str
    source: str
    contract: str


class DateSpec(_Strict):
    format: str | None = None
    timezone: str | None = None
    time: str | None = None


class KnownAt(_Strict):
    column: str | None = None
    lag_days: float | None = None
    time: str | None = None
    same_as_as_of: bool = False

    @model_validator(mode="after")
    def _one_rule(self) -> KnownAt:
        rules = [self.column is not None, self.lag_days is not None, self.same_as_as_of]
        if sum(rules) != 1:
            raise ValueError("known_at needs exactly one of: column, lag_days, same_as_as_of")
        return self


class Cumulative(_Strict):
    columns: list[str]
    by: list[str]


class FileMap(_Strict):
    path: str
    table: str
    columns: dict[str, str] = Field(default_factory=dict)
    constants: dict[str, str | float | int | bool] = Field(default_factory=dict)
    values: dict[str, dict[str, str]] = Field(default_factory=dict)
    ids: list[str] = Field(default_factory=list)
    scale: dict[str, float] = Field(default_factory=dict)
    percent: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    drop_empty: list[str] = Field(default_factory=list)
    dates: dict[str, DateSpec] = Field(default_factory=dict)
    cumulative: Cumulative | None = None
    known_at: KnownAt

    @model_validator(mode="after")
    def _contract_names(self) -> FileMap:
        if self.table not in TABLES:
            raise ValueError(f"{self.path}: no contract table named {self.table!r}")
        allowed = set(TABLES[self.table].column_names)
        named = (
            set(self.columns)
            | set(self.constants)
            | set(self.values)
            | set(self.ids)
            | set(self.scale)
            | set(self.percent)
            | set(self.drop_empty)
            | set(self.dates)
            | (set(self.cumulative.columns) | set(self.cumulative.by) if self.cumulative else set())
        )
        unknown = sorted(named - allowed)
        if unknown:
            raise ValueError(f"{self.path}: not columns of {self.table}: {unknown}")
        if "known_at" in self.columns:
            raise ValueError(f"{self.path}: set known_at with the known_at rule, not columns")
        unread = sorted(set(self.drop_empty) - set(self.columns))
        if unread:
            raise ValueError(f"{self.path}: drop_empty names columns not read: {unread}")
        both = sorted(set(self.columns) & set(self.constants))
        if both:
            raise ValueError(f"{self.path}: both a source column and a constant for {both}")
        return self


class Mapping(_Strict):
    source: str
    kind: Literal["real", "synthetic"] = "real"
    timezone: str = "UTC"
    default_time: str = "00:00"
    id_maps: dict[str, IdMap] = Field(default_factory=dict)
    files: list[FileMap]

    @model_validator(mode="after")
    def _id_maps_exist(self) -> Mapping:
        for f in self.files:
            missing = sorted(set(f.ids) - set(self.id_maps))
            if missing:
                raise ValueError(f"{f.path}: ids {missing} have no entry in id_maps")
        return self


def load(path: Path | str) -> Mapping:
    return Mapping.model_validate(yaml.safe_load(Path(path).read_text()))
