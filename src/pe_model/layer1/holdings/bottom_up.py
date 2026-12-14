"""Bottom-up fund value from its holdings, with manager marking
effects learned from exits, and a venture haircut learned the same way."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np
import pandas as pd

from pe_model import config
from pe_model.backtest.baselines import strategy_index_series
from pe_model.backtest.interface import POINT, QUANTILES
from pe_model.layer1.holdings import mark_forward as MF
from pe_model.layer1.holdings.common import HoldingValue, conv, years
from pe_model.layer1.holdings.independent import Independent
from pe_model.layer1.net import lp_net_value
from pe_model.store import Snapshot

Z = {
    0.10: -1.2815515655446004,
    0.25: -0.6744897501960817,
    0.50: 0.0,
    0.75: 0.6744897501960817,
    0.90: 1.2815515655446004,
}


class _Tables:
    """The snapshot's holdings data, indexed once per valuation."""

    def __init__(self, snap: Snapshot) -> None:
        self.snap = snap
        self.funds = snap.latest("funds").set_index("fund_id")
        self.companies = snap.latest("companies").set_index("company_id")
        self.holdings = snap.latest("holdings")
        self.fin = _by_company(snap.latest("company_financials"), snap.at)
        self.rounds = _by_company(snap.latest("venture_rounds"), snap.at)
        self.credit = _by_company(snap.latest("credit_positions"), snap.at)
        self.infra = _by_company(snap.latest("infra_cashflows"), snap.at)
        self.re = _by_company(snap.latest("real_estate_assets"), snap.at)
        self.real = snap.latest("realisations")
        flows = snap.table("fund_cashflows")
        self.calls = flows[
            (flows["flow_type"] == "capital_call")
            & flows["company_id"].notna()
            & (flows["as_of"] <= snap.at)
        ]


def _by_company(df: pd.DataFrame, at: pd.Timestamp) -> dict[str, pd.DataFrame]:
    if df.empty:
        return {}
    df = df[df["as_of"] <= at]
    return {str(k): g for k, g in df.groupby("company_id")}


class BottomUp:
    name = "bottom_up"

    def __init__(self, learn_effects: bool = True, independent: bool = True) -> None:
        self.learn_effects = learn_effects
        self.independent = Independent() if independent else None
        self.manager_effect: dict[str, float] = {}
        self.strategy_effect: dict[str, float] = {}
        self.venture_haircut = float(config.load("layer1")["holdings"]["venture_haircut"]["prior"])

    # ------------------------------------------------------------- one holding

    def value_holding(
        self, t: _Tables, mark: dict[str, Any], adjust: bool = True
    ) -> tuple[HoldingValue, bool]:
        """(value, look_through). Without company data the mark rolls with the strategy
        index, which is Tier 2 treatment of that holding."""
        snap = t.snap
        fid, cid = str(mark["fund_id"]), str(mark["company_id"])
        fund = t.funds.loc[fid]
        strategy, fund_ccy = str(fund["strategy"]), str(fund["currency"])
        company = t.companies.loc[cid].to_dict() if cid in t.companies.index else {}
        local = str(company.get("currency") or fund_ccy)
        hv: HoldingValue | None = None
        if strategy in ("buyout", "growth") and cid in t.fin:
            hv = MF.operating(snap, mark, company, t.fin[cid], fund_ccy, strategy)
        elif strategy == "private_credit" and cid in t.credit:
            rows = t.credit[cid].sort_values("as_of")
            pos = rows.iloc[-1].to_dict()
            hv = MF.credit(snap, pos, pd.Timestamp(rows["as_of"].iloc[0]), fund_ccy, local)
        elif strategy == "infrastructure" and cid in t.infra:
            hv = self._infra(snap, mark, t.infra[cid], fund_ccy, local)
        elif strategy == "real_estate" and cid in t.re:
            asset = t.re[cid].sort_values("as_of").iloc[-1].to_dict()
            hv = MF.real_estate(snap, mark, asset, company, fund_ccy)
        elif strategy == "venture" and cid in t.rounds:
            rounds = t.rounds[cid].sort_values("as_of")
            hv = MF.venture(
                snap,
                mark,
                rounds.iloc[-1].to_dict(),
                company,
                fund_ccy,
                self.venture_haircut if adjust else 1.0,
            )
        look_through = hv is not None
        if hv is not None and adjust and self.independent is not None:
            self._cross_check(snap, t, hv, strategy, cid, company, mark, local, fund_ccy)
        if hv is None:
            hv = self._generic(snap, mark, strategy, local, fund_ccy)
        if adjust and strategy not in ("private_credit", "venture") and look_through:
            effect = self.effect(str(fund.get("manager_id")), strategy)
            hv.value *= float(np.exp(effect))
            hv.drivers["manager_effect"] = effect
        return hv, look_through

    def _cross_check(
        self,
        snap: Snapshot,
        t: _Tables,
        hv: HoldingValue,
        strategy: str,
        cid: str,
        company: Mapping[Any, Any],
        mark: Mapping[Any, Any],
        local: str,
        fund_ccy: str,
    ) -> None:
        """Value without the mark; a disagreement widens the variance and flags review."""
        ind = self.independent
        assert ind is not None
        own = mark.get("ownership_share")
        own = float(own) if own is not None and pd.notna(own) and own > 0 else None
        value = None
        if strategy in ("buyout", "growth") and cid in t.fin and own is not None:
            ev = ind.operating_ev(snap, t.fin[cid], str(company.get("sector")))
            nd = t.fin[cid].sort_values("as_of")["net_debt"].dropna()
            if ev is not None and len(nd):
                value = own * max(ev - float(nd.iloc[-1]), 0.0)
        elif strategy == "real_estate" and cid in t.re and own is not None:
            asset = t.re[cid].sort_values("as_of").iloc[-1].to_dict()
            gav = ind.property_gav(snap, asset)
            if gav is not None:
                value = own * max(gav - float(asset.get("mortgage_balance") or 0.0), 0.0)
        if value is None or value <= 0 or hv.value <= 0:
            return
        value *= conv(snap, local, fund_ccy, snap.at)
        gap = float(np.log(hv.value / value))
        cfg = ind.cfg
        hv.log_var += cfg["disagreement_weight"] * gap * gap
        hv.drivers["independent_gap"] = gap
        if abs(gap) > cfg["flag_log_gap"]:
            hv.flags.append("mark_vs_independent_gap")

    def _infra(
        self, snap: Snapshot, mark: dict[str, Any], proj: pd.DataFrame, fund_ccy: str, local: str
    ) -> HoldingValue:
        m_at = pd.Timestamp(mark["as_of"])
        latest = proj[proj["as_of"] == proj["as_of"].max()]
        before = proj[proj["as_of"] <= m_at]
        at_mark = before[before["as_of"] == before["as_of"].max()] if len(before) else latest
        prem = config.load("layer1")["holdings"]["infrastructure"]["fallback_premium"]
        return MF.infrastructure(snap, mark, latest, at_mark, fund_ccy, local, float(prem))

    def _generic(
        self, snap: Snapshot, mark: dict[str, Any], strategy: str, local: str, fund_ccy: str
    ) -> HoldingValue:
        m_at = pd.Timestamp(mark["as_of"])
        s = strategy_index_series(snap, strategy)
        ratio = float(cast(Any, s.asof(snap.at)) / cast(Any, s.asof(m_at))) if len(s) else 1.0
        fx = conv(snap, local, fund_ccy, snap.at) / conv(snap, local, fund_ccy, m_at)
        dt = years(m_at, snap.at)
        return HoldingValue(
            str(mark["fund_id"]),
            str(mark["company_id"]),
            "index_roll",
            float(mark["mark"]) * ratio * fx,
            0.3**2 * max(dt, 1 / 52) + 0.05**2,
            drivers={"strategy_index": float(np.log(ratio))},
            imputed=["look_through"],
        )

    def effect(self, manager_id: str, strategy: str) -> float:
        return self.manager_effect.get(manager_id, self.strategy_effect.get(strategy, 0.0))

    # -------------------------------------------------------------------- fit

    def fit(self, snap: Snapshot, window_start: pd.Timestamp | None) -> None:
        """Learn manager marking effects and the venture haircut from exits known now."""
        if self.independent is not None:
            self.independent.fit(snap)
        if not self.learn_effects:
            return
        cfg = config.load("layer1")["holdings"]
        real = snap.latest("realisations")
        if window_start is not None:
            real = real[real["as_of"] >= window_start]
        funds = snap.latest("funds").set_index("fund_id")
        marks = snap.latest("holdings")
        rows, venture = [], []
        for _, r in real.iterrows():
            fid, cid = str(r["fund_id"]), str(r["company_id"])
            if fid not in funds.index:
                continue
            strategy = str(funds.at[fid, "strategy"])
            if strategy == "private_credit":
                continue
            prior = marks[
                (marks["fund_id"] == fid)
                & (marks["company_id"] == cid)
                & (marks["as_of"] < r["as_of"])
                & marks["mark"].notna()
            ]
            if prior.empty:
                continue
            mark = prior.sort_values("as_of").iloc[-1].to_dict()
            then = snap.earlier(pd.Timestamp(r["as_of"]))
            hv, look = self.value_holding(_Tables(then), mark, adjust=False)
            if not look or hv.value <= 0:
                continue
            if strategy == "venture":
                venture.append((float(r["proceeds"]), hv.value))
            elif float(r["proceeds"]) > 0:
                rows.append(
                    {
                        "manager": str(funds.at[fid, "manager_id"]),
                        "strategy": strategy,
                        "log_ratio": float(np.log(float(r["proceeds"]) / hv.value)),
                    }
                )
        self._set_effects(pd.DataFrame(rows), cfg["marking"])
        if venture:
            vh = cfg["venture_haircut"]
            proceeds = sum(p for p, _ in venture)
            predicted = sum(v for _, v in venture)
            n = len(venture)
            ratio = proceeds / predicted if predicted > 0 else vh["prior"]
            self.venture_haircut = float(
                (n * ratio + vh["prior_weight"] * vh["prior"]) / (n + vh["prior_weight"])
            )

    def _set_effects(self, df: pd.DataFrame, cfg: dict[str, Any]) -> None:
        self.manager_effect, self.strategy_effect = {}, {}
        if df.empty:
            return
        k = cfg["shrinkage_pseudo_obs"]
        for s, g in df.groupby("strategy"):
            if len(g) < cfg["min_exits_per_strategy"]:
                continue
            mean_s = float(g["log_ratio"].mean())
            self.strategy_effect[str(s)] = mean_s
            for m, gm in g.groupby("manager"):
                n = len(gm)
                self.manager_effect[str(m)] = (n * float(gm["log_ratio"].mean()) + k * mean_s) / (
                    n + k
                )

    # ------------------------------------------------------------------ value

    def holdings(
        self, snap: Snapshot, fund_id: str, t: _Tables | None = None
    ) -> tuple[list[HoldingValue], dict[str, bool]]:
        """Values of the holdings in the fund's latest report, less exits since, plus new
        investments since (at cost)."""
        t = t or _Tables(snap)
        h = t.holdings[(t.holdings["fund_id"] == fund_id) & t.holdings["mark"].notna()]
        if h.empty:
            return [], {}
        last = h["as_of"].max()
        current = h[h["as_of"] == last]
        sold = t.real[(t.real["fund_id"] == fund_id) & (t.real["as_of"] > last)]
        current = current[~current["company_id"].isin(set(sold["company_id"]))]
        out, look = [], {}
        for _, row in current.iterrows():
            hv, lt = self.value_holding(t, row.to_dict())
            out.append(hv)
            look[hv.company_id] = lt
        new = t.calls[
            (t.calls["fund_id"] == fund_id)
            & (t.calls["as_of"] > last)
            & ~t.calls["company_id"].isin(set(current["company_id"]))
        ]
        for cid, g in new.groupby("company_id"):
            out.append(
                HoldingValue(
                    fund_id,
                    str(cid),
                    "cost",
                    float(g["amount"].sum()),
                    0.1**2,
                    imputed=["new_investment_at_cost"],
                )
            )
            look[str(cid)] = False
        return out, look

    def value(self, snap: Snapshot, fund_ids: Sequence[str]) -> pd.DataFrame:
        t = _Tables(snap)
        rows = {}
        for fid in fund_ids:
            hvs, look = self.holdings(snap, fid, t)
            if not hvs:
                rows[fid] = {POINT: np.nan}
                continue
            gross = sum(h.value for h in hvs)
            if gross <= 0:
                rows[fid] = {POINT: 0.0, "gross": 0.0, "look_through_share": 0.0}
                continue
            log_var = sum((h.value / gross) ** 2 * h.log_var for h in hvs)
            sd = float(np.sqrt(log_var))
            draws = gross * np.exp(np.array(list(Z.values())) * sd - 0.5 * log_var)
            net, _ = lp_net_value(snap, fid, draws, {h.company_id: h.value for h in hvs})
            row = {QUANTILES[q]: float(v) for q, v in zip(Z, np.atleast_1d(net), strict=True)}
            row[POINT] = row["p50"]
            row["gross"] = gross
            row["log_sd"] = sd
            row["look_through_share"] = sum(h.value for h in hvs if look.get(h.company_id)) / gross
            rows[fid] = row
        return pd.DataFrame.from_dict(rows, orient="index").rename_axis("fund_id")
