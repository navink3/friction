"""Gross to net: the fund's own waterfall, replayed from its
reported cash flows, turns gross asset value into the limited partners' net value."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from friction import config
from friction.store import Snapshot
from friction.waterfall import Deal, Ledger, Terms, deal_by_deal_net_value

ORIGIN = pd.Timestamp("2000-01-01", tz="UTC")
CONTRIBUTIONS = ("capital_call", "management_fee", "fund_expense")


def _years(t: pd.Timestamp) -> float:
    return float((t - ORIGIN).total_seconds() / 86400 / 365.25)


def fund_terms(snap: Snapshot, fund_id: str) -> tuple[Terms, list[str]]:
    defaults: dict[str, Any] = config.load("layer1")["waterfall_defaults"]
    terms = snap.latest("fund_terms")
    terms = terms[(terms["fund_id"] == fund_id) & (terms["as_of"] <= snap.at)]
    row: dict[Any, Any] = terms.sort_values("as_of").iloc[-1].to_dict() if len(terms) else {}
    t, imputed = Terms.from_contract(row, defaults)
    return t, imputed if len(terms) else ["fund_terms"]


def ledger(snap: Snapshot, fund_id: str, terms: Terms) -> Ledger:
    """Contributions and LP distributions paid by `snap.at`; the carry paid alongside each
    distribution is inferred by inverting the waterfall."""
    flows = snap.table("fund_cashflows")
    flows = flows[(flows["fund_id"] == fund_id) & (flows["as_of"] <= snap.at)]
    flows = flows.sort_values(["as_of", "flow_type"])
    led = Ledger.empty(terms)
    for _, f in flows.iterrows():
        t = _years(pd.Timestamp(f["as_of"]))
        if f["flow_type"] in CONTRIBUTIONS:
            led.contribute(t, float(f["amount"]))
        elif f["flow_type"] == "distribution":
            led.record_lp_distribution(t, float(f["amount"]))
    return led


def lp_net_value(
    snap: Snapshot, fund_id: str, gross: np.ndarray, holding_values: dict[str, float] | None = None
) -> tuple[np.ndarray, list[str]]:
    """Net value to LPs if the remaining assets, worth `gross`, were distributed now.

    Deal-by-deal funds use per-deal costs and realisations when the holdings are visible;
    otherwise they fall back to whole-fund carry, and say so.
    """
    terms, imputed = fund_terms(snap, fund_id)
    if terms.carry_type == "deal_by_deal" and holding_values:
        deals = _deals(snap, fund_id)
        open_ids = {d.deal_id for d in deals if d.realised_at is None}
        if open_ids and open_ids <= set(holding_values):
            total = sum(holding_values[d] for d in open_ids)
            share = {d: holding_values[d] / total for d in open_ids} if total > 0 else {}
            values = {d: np.asarray(gross) * share.get(d, 0.0) for d in open_ids}
            return deal_by_deal_net_value(deals, values, _years(snap.at), terms), imputed
    if terms.carry_type == "deal_by_deal":
        imputed = [*imputed, "deal_by_deal_as_whole_fund"]
        from dataclasses import replace

        terms = replace(terms, carry_type="whole_fund")
    return ledger(snap, fund_id, terms).net_value(_years(snap.at), gross), imputed


def _deals(snap: Snapshot, fund_id: str) -> list[Deal]:
    flows = snap.table("fund_cashflows")
    calls = flows[
        (flows["fund_id"] == fund_id)
        & (flows["flow_type"] == "capital_call")
        & flows["company_id"].notna()
        & (flows["as_of"] <= snap.at)
    ]
    real = snap.table("realisations")
    real = real[(real["fund_id"] == fund_id) & (real["as_of"] <= snap.at)]
    exits = {str(r["company_id"]): r for _, r in real.iterrows()}
    deals = []
    for cid, g in calls.groupby("company_id"):
        r = exits.get(str(cid))
        deals.append(
            Deal(
                str(cid),
                float(g["amount"].sum()),
                _years(pd.Timestamp(g["as_of"].min())),
                _years(pd.Timestamp(r["as_of"])) if r is not None else None,
                float(r["proceeds"]) if r is not None else 0.0,
            )
        )
    return deals
