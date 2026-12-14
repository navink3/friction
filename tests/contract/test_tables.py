"""The input tables enforce the contract."""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa
import pytest

from pe_model.contract import TABLES, coerce, empty, validate
from pe_model.contract.enums import Strategy

T0 = pd.Timestamp("2026-03-31 23:59", tz="UTC")
T1 = pd.Timestamp("2026-05-20 09:30", tz="UTC")


def _nav_row(**overrides: object) -> pd.DataFrame:
    row: dict[str, object] = {
        "fund_id": "F1",
        "nav": 100.0,
        "currency": "USD",
        "as_of": T0,
        "known_at": T1,
    }
    row.update(overrides)
    return coerce("fund_nav", pd.DataFrame([row]))


@pytest.mark.parametrize("name", sorted(TABLES))
def test_every_table_has_both_timestamps_and_a_valid_empty_frame(name: str) -> None:
    table = TABLES[name]
    assert {"as_of", "known_at"} <= set(table.column_names)
    assert set(table.key) <= set(table.column_names)
    validate(name, empty(name))


def test_missing_columns_become_null_not_invented() -> None:
    df = _nav_row()
    assert df["nav_type"].isna().all()
    assert df["unfunded_total"].isna().all()
    validate("fund_nav", df)


def test_record_known_before_it_describes_is_rejected() -> None:
    with pytest.raises(pa.errors.SchemaErrors, match="known_at must not precede as_of"):
        validate("fund_nav", _nav_row(as_of=T1, known_at=T0))


def test_terms_may_be_announced_before_they_take_effect() -> None:
    df = coerce(
        "fund_terms",
        pd.DataFrame([{"fund_id": "F1", "carry_rate": 0.2, "as_of": T1, "known_at": T0}]),
    )
    validate("fund_terms", df)


def test_timestamps_without_timezone_are_refused() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        _nav_row(as_of=pd.Timestamp("2026-03-31"))
    with pytest.raises(ValueError, match="timezone-aware"):
        _nav_row(as_of="2026-03-31 00:00")


def test_other_timezones_are_converted_to_utc() -> None:
    df = _nav_row(known_at=pd.Timestamp("2026-05-20 10:30", tz="Europe/London"))
    assert df["known_at"].iloc[0] == pd.Timestamp("2026-05-20 09:30", tz="UTC")
    assert str(df["known_at"].dtype.tz) == "UTC"
    validate("fund_nav", df)


def test_same_moment_with_time_of_day_is_kept() -> None:
    df = _nav_row(known_at="2026-05-20T09:30:15+00:00")
    assert df["known_at"].iloc[0].second == 15


def test_vocabulary_bounds_keys_and_unknown_columns() -> None:
    funds = coerce(
        "funds",
        pd.DataFrame(
            [
                {
                    "fund_id": "F1",
                    "strategy": Strategy.BUYOUT,
                    "vintage_year": 2019,
                    "currency": "USD",
                    "as_of": T0,
                    "known_at": T0,
                }
            ]
        ),
    )
    validate("funds", funds)
    bad = funds.assign(strategy="hedge_fund")
    with pytest.raises(pa.errors.SchemaErrors):
        validate("funds", bad)

    with pytest.raises(pa.errors.SchemaErrors):
        validate("fund_nav", _nav_row(nav=-1.0))
    with pytest.raises(pa.errors.SchemaErrors):
        validate("fund_nav", _nav_row(currency="usd"))
    with pytest.raises(pa.errors.SchemaErrors):
        validate("fund_nav", pd.concat([_nav_row(), _nav_row()], ignore_index=True))
    with pytest.raises(ValueError, match="not in the contract"):
        coerce("fund_nav", pd.DataFrame([{"fund_id": "F1", "irr": 0.1}]))


def test_restatement_is_a_new_row_with_a_later_known_at() -> None:
    restated = _nav_row(nav=95.0, known_at=T1 + pd.Timedelta(days=30))
    validate("fund_nav", pd.concat([_nav_row(), restated], ignore_index=True))


def test_required_field_cannot_be_null() -> None:
    with pytest.raises(pa.errors.SchemaErrors):
        validate("fund_nav", _nav_row(nav=None))
