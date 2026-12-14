"""Backtest harness and baselines. Every model is scored here and only here."""

from pe_model.backtest.baselines import B0, B1, B2, rollforward
from pe_model.backtest.harness import nav_events, record_trial, trial_count, walk_forward
from pe_model.backtest.interface import POINT, QUANTILES, FundValuer
from pe_model.backtest.report import acceptance, evaluate, render

__all__ = [
    "B0",
    "B1",
    "B2",
    "POINT",
    "QUANTILES",
    "FundValuer",
    "acceptance",
    "evaluate",
    "nav_events",
    "record_trial",
    "render",
    "rollforward",
    "trial_count",
    "walk_forward",
]
