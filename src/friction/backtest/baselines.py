"""Baselines B0, B1 and B2. Every model must beat B2."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from friction import config
from friction.backtest.interface import POINT
from friction.store import Snapshot

YEAR = pd.Timedelta(days=365.25)


def rollforward(snap: Snapshot, fund_ids: Sequence[str]) -> pd.DataFrame:
    """Last reported NAV known now, and the cash flows paid since its NAV date.

    Columns: nav, nav_as_of, calls, distributions, fees_accrued, strategy, rollforward.
    A fund with no NAV known yet gets NaN.
    """
    cfg: dict[str, Any] = config.load("baselines")["rollforward"]
    out = pd.DataFrame(index=pd.Index(list(fund_ids), name="fund_id"))
    funds = snap.latest("funds").set_index("fund_id")
    out["strategy"] = funds["strategy"].reindex(out.index)

    nav = snap.latest("fund_nav").sort_values(["fund_id", "as_of"])
    last = nav.groupby("fund_id").tail(1).set_index("fund_id").reindex(out.index)
    out["nav"] = last["nav"]
    out["nav_as_of"] = pd.to_datetime(last["as_of"], utc=True)

    flows = snap.table("fund_cashflows")
    nav_dates = out[["nav_as_of"]].rename_axis("fund_id").reset_index()
    flows = flows[flows["as_of"] <= snap.at].merge(nav_dates, on="fund_id")
    flows = flows[flows["as_of"] > flows["nav_as_of"]]
    by_type = flows.pivot_table(
        index="fund_id", columns="flow_type", values="amount", aggfunc="sum", fill_value=0.0
    )
    out["calls"] = sum(_col(by_type, t, out.index) for t in cfg["add"])
    out["distributions"] = sum(_col(by_type, t, out.index) for t in cfg["subtract"])

    out["fees_accrued"] = 0.0
    if cfg["accrue_fees_when_no_fee_flows"]:
        out["fees_accrued"] = _accrued_fees(snap, out, last, funds)
    out["rollforward"] = out["nav"] + out["calls"] - out["distributions"] - out["fees_accrued"]
    return out


def dated_flows(snap: Snapshot, rf: pd.DataFrame) -> pd.DataFrame:
    """The flows behind `rollforward`, one row each: fund_id, as_of, signed amount
    (calls positive, distributions negative), for flows after each fund's last NAV date."""
    cfg: dict[str, Any] = config.load("baselines")["rollforward"]
    flows = snap.table("fund_cashflows")
    nav_dates = rf[["nav_as_of"]].rename_axis("fund_id").reset_index()
    flows = flows[flows["as_of"] <= snap.at].merge(nav_dates, on="fund_id")
    flows = flows[flows["as_of"] > flows["nav_as_of"]]
    sign = flows["flow_type"].map(
        {**{t: 1.0 for t in cfg["add"]}, **{t: -1.0 for t in cfg["subtract"]}}
    )
    flows = flows[sign.notna()]
    return pd.DataFrame(
        {
            "fund_id": flows["fund_id"],
            "as_of": flows["as_of"],
            "signed": flows["amount"].astype(float) * sign[sign.notna()],
        }
    ).reset_index(drop=True)


def _col(df: pd.DataFrame, name: str, index: pd.Index) -> pd.Series:
    if name in df.columns:
        return df[name].reindex(index, fill_value=0.0)
    return pd.Series(0.0, index=index)


def _accrued_fees(
    snap: Snapshot, out: pd.DataFrame, last: pd.DataFrame, funds: pd.DataFrame
) -> pd.Series:
    """Fees for funds that pay them from fund assets (no fee flows ever reported)."""
    flows = snap.table("fund_cashflows")
    pays_in = set(flows.loc[flows["flow_type"] == "management_fee", "fund_id"])
    terms = snap.latest("fund_terms")
    terms = terms[terms["as_of"] <= snap.at].sort_values("as_of").groupby("fund_id").tail(1)
    term_by_fund: dict[str, dict[Any, Any]] = {
        str(r["fund_id"]): r for r in terms.to_dict("records")
    }
    nav_by_fund: dict[str, dict[Any, Any]] = {str(k): v for k, v in last.to_dict("index").items()}
    fund_by_id: dict[str, dict[Any, Any]] = {str(k): v for k, v in funds.to_dict("index").items()}
    fees = pd.Series(0.0, index=out.index)
    for fid in out.index:
        nav_row, t = nav_by_fund.get(str(fid)), term_by_fund.get(str(fid))
        if fid in pays_in or t is None or nav_row is None or pd.isna(nav_row["as_of"]):
            continue
        years = (snap.at - pd.Timestamp(nav_row["as_of"])) / YEAR
        f = fund_by_id.get(str(fid), {})
        first_close, ip_years = f.get("first_close"), f.get("investment_period_years")
        in_ip = (
            first_close is not None
            and pd.notna(first_close)
            and ip_years is not None
            and pd.notna(ip_years)
            and snap.at < pd.Timestamp(first_close) + float(ip_years) * YEAR
        )
        if in_ip:
            rate, basis = t["mgmt_fee_rate_ip"], nav_row["total_commitments"]
        else:
            rate = t["mgmt_fee_rate_post"]
            basis = max(nav_row["paid_in_total"] - nav_row["distributed_total"], 0.0)
        if pd.notna(rate) and pd.notna(basis):
            fees[fid] = float(rate) * float(basis) * years
    return fees


class _Baseline:
    name = ""

    def fit(self, snap: Snapshot, window_start: pd.Timestamp | None) -> None:
        """Baselines learn nothing."""

    def value(self, snap: Snapshot, fund_ids: Sequence[str]) -> pd.DataFrame:
        rf = rollforward(snap, fund_ids)
        return pd.DataFrame({POINT: self._point(snap, rf)}, index=rf.index)

    def _point(self, snap: Snapshot, rf: pd.DataFrame) -> pd.Series:
        raise NotImplementedError


class B0(_Baseline):
    """Last reported NAV, unchanged."""

    name = "B0"

    def _point(self, snap: Snapshot, rf: pd.DataFrame) -> pd.Series:
        return rf["nav"]


class B1(_Baseline):
    """Mechanical roll-forward for cash flows and fees."""

    name = "B1"

    def _point(self, snap: Snapshot, rf: pd.DataFrame) -> pd.Series:
        return rf["rollforward"]


class B2(_Baseline):
    """Roll-forward, with the NAV moved by the strategy's public index since the NAV date."""

    name = "B2"

    def _point(self, snap: Snapshot, rf: pd.DataFrame) -> pd.Series:
        ratio = index_ratio(snap, rf["strategy"], rf["nav_as_of"])
        return rf["nav"] * ratio + rf["calls"] - rf["distributions"] - rf["fees_accrued"]


def strategy_index_series(snap: Snapshot, strategy: str) -> pd.Series:
    spec = config.load("baselines")["strategy_index"].get(strategy)
    if spec is None:
        return pd.Series(dtype=float)
    return snap.series(spec["instrument_id"], spec["field"])


def index_ratio(snap: Snapshot, strategies: pd.Series, since: pd.Series) -> pd.Series:
    """Index level now over its level at each fund's NAV date (NaN where unknown)."""
    out = pd.Series(np.nan, index=strategies.index)
    for strategy in strategies.dropna().unique():
        s = strategy_index_series(snap, str(strategy))
        if s.empty:
            continue
        now = s.iloc[-1]
        mask = strategies == strategy
        then = since[mask].map(lambda t, s=s: s.asof(t) if pd.notna(t) else np.nan)
        out[mask] = now / then.astype(float)
    return out
