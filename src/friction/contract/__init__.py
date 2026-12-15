"""The data contract: typed input tables and the output record."""

from friction.contract.output import Attribution, DiscountSplit, NavReported, ValuationRecord
from friction.contract.tables import TABLES, Col, Table, coerce, empty, schema, validate

__all__ = [
    "TABLES",
    "Attribution",
    "Col",
    "DiscountSplit",
    "NavReported",
    "Table",
    "ValuationRecord",
    "coerce",
    "empty",
    "schema",
    "validate",
]
