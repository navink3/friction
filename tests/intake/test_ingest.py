"""The mapping-driven adapter reads a vendor's shape back into the contract
exactly, logs every assumption, and stops rather than guess."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from friction.contract.tables import TABLES, coerce
from friction.intake.dataset import data_hash, read_manifest, read_tables
from friction.intake.export import export_raw
from friction.intake.ingest import IntakeError, ingest
from friction.intake.mapping import Mapping, load
from friction.synth.generate import generate_profile


@pytest.fixture(scope="module")
def tables() -> dict[str, pd.DataFrame]:
    return {k: coerce(k, v) for k, v in generate_profile("small", 7).tables.items()}


def _same(a: pd.DataFrame, b: pd.DataFrame, name: str) -> None:
    key = list(TABLES[name].key)
    num = [c.name for c in TABLES[name].all_columns if c.kind in ("float", "int")]

    def norm(df: pd.DataFrame) -> pd.DataFrame:
        df = df.sort_values(key).reset_index(drop=True).astype(object)
        return df.where(df.notna(), None)

    a, b = norm(a), norm(b)
    pd.testing.assert_frame_equal(a.drop(columns=num), b.drop(columns=num), obj=name)
    pd.testing.assert_frame_equal(
        a[num].astype(float), b[num].astype(float), rtol=1e-9, atol=1e-3, obj=name
    )


@pytest.mark.slow
@pytest.mark.parametrize("style", ["plain", "messy"])
def test_a_vendor_shape_comes_back_identical(
    tables: dict[str, pd.DataFrame], tmp_path: Path, style: str
) -> None:
    """Renamed columns, millions, percent, cumulative flows, labels, vendor codes and local
    times (messy) all undo exactly."""
    mapping = export_raw(tables, tmp_path / "raw", style)  # type: ignore[arg-type]
    manifest = ingest([mapping], tmp_path / "raw", tmp_path / "ds")
    back = read_tables(tmp_path / "ds")
    assert set(back) == set(tables)
    for name, df in tables.items():
        _same(df, back[name], name)
    assert manifest["kind"] == "synthetic"
    assert manifest["data_hash"] == data_hash(back), "the hash survives reading back"
    if style == "plain":
        assert manifest["data_hash"] == data_hash(tables)
    if style == "messy":
        raw = pd.read_csv(tmp_path / "raw" / "fund_cashflows.csv")
        assert "Amount" in raw.columns and raw["Fund Id"].str.startswith("PQ-F").all()
        log = (tmp_path / "ds" / "intake-log.md").read_text()
        assert "times without a zone read as Europe/London" in log


# ---------------------------------------------------------------- small hand-made sources


def _write(tmp: Path, csv: str, mapping: dict) -> Path:  # type: ignore[type-arg]
    (tmp / "raw").mkdir(exist_ok=True)
    (tmp / "raw" / "navs.csv").write_text(csv)
    path = tmp / "m.yaml"
    path.write_text(yaml.safe_dump(mapping))
    return path


NAVS = "Fund,Date,NAV,Type\nF1,31/03/2024,12.5,Q\nF1,30/06/2024,13.0,Q\n"


def _nav_mapping(**over: object) -> dict:  # type: ignore[type-arg]
    file = {
        "path": "navs.csv",
        "table": "fund_nav",
        "columns": {"fund_id": "Fund", "as_of": "Date", "nav": "NAV", "nav_type": "Type"},
        "constants": {"currency": "USD"},
        "values": {"nav_type": {"Q": "quarterly_unaudited"}},
        "scale": {"nav": 1e6},
        "dates": {"as_of": {"format": "%d/%m/%Y"}},
        "known_at": {"lag_days": 60, "time": "09:00"},
    }
    file.update(over)
    return {"source": "test", "timezone": "Europe/London", "default_time": "23:59", "files": [file]}


def test_lag_rule_dates_and_units(tmp_path: Path) -> None:
    ingest([_write(tmp_path, NAVS, _nav_mapping())], tmp_path / "raw", tmp_path / "ds")
    nav = read_tables(tmp_path / "ds")["fund_nav"].sort_values("as_of")
    # 31 March 2024 23:59 in London (BST from 31 March 01:00) is 22:59 UTC.
    assert nav["as_of"].iloc[0] == pd.Timestamp("2024-03-31 22:59", tz="UTC")
    # Known 60 days later at 09:00 London: 30 May 2024 09:00 BST = 08:00 UTC.
    assert nav["known_at"].iloc[0] == pd.Timestamp("2024-05-30 08:00", tz="UTC")
    assert nav["nav"].tolist() == [12.5e6, 13.0e6]
    assert (nav["nav_type"] == "quarterly_unaudited").all()
    assert (nav["source"] == "test").all()
    log = (tmp_path / "ds" / "intake-log.md").read_text()
    for said in (
        "known_at = as_of + 60 days",
        "set to 23:59",
        "read as Europe/London",
        "`currency` set to 'USD'",
        "left empty",
    ):
        assert said in log, said
    assert read_manifest(tmp_path / "ds")["kind"] == "real"


@pytest.mark.parametrize(
    ("csv", "over", "message"),
    [
        (NAVS.replace(",Q\n", ",X\n", 1), {}, "labels with no mapping"),
        (NAVS.replace("12.5", "12,5"), {}, "not a number"),
        (NAVS, {"columns": {"fund_id": "Fund", "as_of": "When", "nav": "NAV"}}, "not in the file"),
        (NAVS.replace("31/03/2024", "2024-13-45"), {}, "cannot read dates"),
    ],
)
def test_it_stops_instead_of_guessing(
    tmp_path: Path,
    csv: str,
    over: dict,
    message: str,  # type: ignore[type-arg]
) -> None:
    with pytest.raises(IntakeError):
        ingest([_write(tmp_path, csv, _nav_mapping(**over))], tmp_path / "raw", tmp_path / "ds")
    assert message in (tmp_path / "ds" / "intake-log.md").read_text()
    assert not (tmp_path / "ds" / "tables").exists(), "nothing is written on an error"


def test_unmapped_codes_stop_the_intake(tmp_path: Path) -> None:
    (tmp_path / "raw" / "ids").mkdir(parents=True)
    (tmp_path / "raw" / "ids" / "funds.csv").write_text("code,fund_id\nF1,F0001\n")
    m = _nav_mapping(ids=["fund_id"])
    m["id_maps"] = {"fund_id": {"file": "ids/funds.csv", "source": "code", "contract": "fund_id"}}
    ok = _write(tmp_path, NAVS, m)
    ingest([ok], tmp_path / "raw", tmp_path / "ds")
    assert set(read_tables(tmp_path / "ds")["fund_nav"]["fund_id"]) == {"F0001"}
    bad = _write(tmp_path, NAVS + "F9,30/09/2024,14.0,Q\n", m)
    with pytest.raises(IntakeError):
        ingest([bad], tmp_path / "raw", tmp_path / "ds2")
    assert "codes not in the id map: ['F9']" in (tmp_path / "ds2" / "intake-log.md").read_text()


def test_schema_errors_are_reported_per_column(tmp_path: Path) -> None:
    csv = NAVS.replace("12.5", "-12.5")
    with pytest.raises(IntakeError):
        ingest([_write(tmp_path, csv, _nav_mapping())], tmp_path / "raw", tmp_path / "ds")
    assert "`nav` fails" in (tmp_path / "ds" / "intake-log.md").read_text()


def test_published_when_it_describes(tmp_path: Path) -> None:
    m = _nav_mapping(known_at={"same_as_as_of": True})
    ingest([_write(tmp_path, NAVS, m)], tmp_path / "raw", tmp_path / "ds")
    nav = read_tables(tmp_path / "ds")["fund_nav"]
    assert (nav["known_at"] == nav["as_of"]).all()
    assert "known_at = as_of" in (tmp_path / "ds" / "intake-log.md").read_text()


def test_zoned_times_are_kept_as_given(tmp_path: Path) -> None:
    csv = "Fund,Date,NAV,Type\nF1,2024-03-31T18:00:00-04:00,1.0,Q\n"
    m = _nav_mapping(dates={})
    ingest([_write(tmp_path, csv, m)], tmp_path / "raw", tmp_path / "ds")
    nav = read_tables(tmp_path / "ds")["fund_nav"]
    assert nav["as_of"].iloc[0] == pd.Timestamp("2024-03-31 22:00", tz="UTC")
    assert "read as Europe/London" not in (tmp_path / "ds" / "intake-log.md").read_text()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"table": "fund_navs"}, "no contract table"),
        ({"constants": {"colour": "red"}}, "not columns of fund_nav"),
        ({"known_at": {"lag_days": 60, "same_as_as_of": True}}, "exactly one"),
        ({"known_at": {}}, "exactly one"),
        ({"ids": ["fund_id"]}, "no entry in id_maps"),
        ({"columns": {"known_at": "Received", "as_of": "Date"}}, "known_at rule"),
    ],
)
def test_mapping_files_are_checked_before_any_data(change: dict, message: str) -> None:  # type: ignore[type-arg]
    with pytest.raises(ValidationError, match=message):
        Mapping.model_validate(_nav_mapping(**change))


def test_the_example_in_the_docstring_is_a_valid_mapping(tmp_path: Path) -> None:
    from friction.intake import mapping as M

    text = M.__doc__.split("```yaml")[1].split("```")[0]  # type: ignore[union-attr]
    (tmp_path / "m.yaml").write_text(text)
    m = load(tmp_path / "m.yaml")
    assert m.files[0].table == "fund_nav" and m.files[0].known_at.lag_days == 60


# ---------------------------------------------------------- public series files (D-11)

FRED = Path(__file__).parents[2] / "mappings" / "examples" / "fred.yaml"
SERIES = {
    # 29 March has the publisher's mark for "no value"; 1 April is left empty
    "DGS10": "observation_date,DGS10\n2024-03-27,4.20\n2024-03-28,4.25\n2024-03-29,.\n"
    "2024-04-01,\n",
    "DFII10": "observation_date,DFII10\n2024-03-28,1.90\n",
    "BAMLH0A0HYM2": "observation_date,BAMLH0A0HYM2\n2024-03-28,3.15\n",
    "VIXCLS": "observation_date,VIXCLS\n2024-03-28,13.01\n",
    "NFCI": "observation_date,NFCI\n2024-03-29,-0.52\n",
}
INSTRUMENTS = """instrument_id,kind,name,tenor_years,rating,as_of
RATE-UST10Y,rate,10-year Treasury yield,10,,2000-01-01
RATE-REAL10Y,rate,10-year real Treasury yield,10,,2000-01-01
SPRD-HY,credit_spread,US high-yield spread,,HY,2000-01-01
VOL-VIX,volatility_index,VIX,,,2000-01-01
FCI-NFCI,financial_conditions,National financial conditions index,,,2000-01-01
"""


def _fred_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    raw.mkdir()
    (raw / "instruments.csv").write_text(INSTRUMENTS)
    for code, text in SERIES.items():
        (raw / f"{code}.csv").write_text(text)
    return raw


def test_public_series_files_map_as_downloaded(tmp_path: Path) -> None:
    ingest([FRED], _fred_raw(tmp_path), tmp_path / "ds")
    back = read_tables(tmp_path / "ds")
    series = back["market_series"].set_index(["instrument_id", "as_of"]).sort_index()
    y10 = series.loc["RATE-UST10Y"]
    assert y10["value"].tolist() == pytest.approx([0.0420, 0.0425])  # percent to decimal
    # 28 March 2024 17:00 in New York (EDT) is 21:00 UTC; known one day later.
    assert y10.index[-1] == pd.Timestamp("2024-03-28 21:00", tz="UTC")
    assert y10["known_at"].iloc[-1] == pd.Timestamp("2024-03-29 21:00", tz="UTC")
    assert series.loc["SPRD-HY", "value"].tolist() == pytest.approx([0.0315])
    assert series.loc["VOL-VIX", "value"].tolist() == pytest.approx([13.01])  # index points
    assert series.loc["FCI-NFCI", "value"].tolist() == pytest.approx([-0.52])
    assert (series["field"] == "level").all() and (series["source"] == "fred").all()
    assert set(back["instruments"]["kind"]) == {
        "rate",
        "credit_spread",
        "volatility_index",
        "financial_conditions",
    }
    log = (tmp_path / "ds" / "intake-log.md").read_text()
    assert "rows with no `value` left out" in log
    assert "known_at = as_of + 1 days" in log


def test_a_missing_value_is_only_read_as_one_when_the_mapping_says_so(tmp_path: Path) -> None:
    mapping = yaml.safe_load(FRED.read_text())
    for f in mapping["files"]:
        f.pop("missing", None)
    path = tmp_path / "m.yaml"
    path.write_text(yaml.safe_dump(mapping))
    with pytest.raises(IntakeError):
        ingest([path], _fred_raw(tmp_path), tmp_path / "ds")
    assert "not a number: '.'" in (tmp_path / "ds" / "intake-log.md").read_text()


def test_drop_empty_names_a_column_the_mapping_reads() -> None:
    with pytest.raises(ValidationError, match="drop_empty names columns not read"):
        Mapping.model_validate(_nav_mapping(drop_empty=["unfunded_total"]))
