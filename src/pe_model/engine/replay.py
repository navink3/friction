"""Replay engine (D-12): timestamped events in, one record per
stake per revaluation out.

Fast path: a public-market move revalues every stake with the models as last fitted.
Slow path: when private data lands (a NAV, a cash flow, holdings, financials, a trade) the
models are refitted first. Everything goes through the point-in-time store, so the engine
cannot see what was not yet known.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, cast

import numpy as np
import pandas as pd

from pe_model import config
from pe_model.backtest.baselines import rollforward, strategy_index_series
from pe_model.contract import ValuationRecord
from pe_model.layer1.model import Layer1
from pe_model.layer1.stake import stake_values
from pe_model.layer2.model import Layer2
from pe_model.output.records import build
from pe_model.store import PointInTimeStore, Snapshot

PRIVATE = (
    "fund_nav",
    "fund_cashflows",
    "holdings",
    "company_financials",
    "venture_rounds",
    "credit_positions",
    "infra_cashflows",
    "real_estate_assets",
    "secondary_trades",
    "realisations",
)


class Engine:
    def __init__(
        self,
        store: PointInTimeStore,
        labels: pd.DataFrame,
        listed: pd.DataFrame | None = None,
        model_version: str = "phase1",
        spec_hash: str = "unfrozen",
    ) -> None:
        self.store = store
        self.labels = labels
        self.listed = listed
        self.layer1 = Layer1()
        self.layer2 = Layer2()
        self.fitted_at: pd.Timestamp | None = None
        self.model_version, self.spec_hash = model_version, spec_hash
        self.path: list[tuple[pd.Timestamp, str]] = []  # (time, "slow" | "fast")
        self.wound_up: list[str] = []  # funds not quoted at the last revaluation (A-13)

    def _private_news(self, since: pd.Timestamp, until: pd.Timestamp) -> bool:
        snap = self.store.as_known(until)
        for name in PRIVATE:
            table = snap.table(name)
            if len(table) and bool((table["known_at"] > since).any()):
                return True
        return False

    def revalue(
        self, at: pd.Timestamp, stake_ids: Iterable[str] | None = None
    ) -> list[ValuationRecord]:
        snap = self.store.as_known(at)
        slow = self.fitted_at is None or self._private_news(self.fitted_at, snap.at)
        if slow:
            self.layer1.fit(snap, None)
            self.layer2.fit(snap, self.labels, self.listed)
            self.fitted_at = snap.at
        self.path.append((snap.at, "slow" if slow else "fast"))
        return self._records(snap, stake_ids)

    def _wound_up(self, snap: Snapshot) -> set[str]:
        """Funds past first close + term + extensions with no NAV for longer than the
        staleness halt (config/cutoffs.yaml; assumption A-13)."""
        cut = config.load("cutoffs")["circuit_breakers"]
        if not cut.get("wound_up_requires_past_term", False):
            return set()
        halt = pd.Timedelta(days=cut["staleness_days"]["halt"])
        funds = snap.latest("funds")
        last_nav = snap.latest("fund_nav").groupby("fund_id")["as_of"].max()
        out = set()
        for f in funds.to_dict("records"):
            start, term = f.get("first_close"), f.get("term_years")
            if start is None or pd.isna(start) or term is None or pd.isna(term):
                continue
            ext = f.get("extension_years")
            years = float(term) + (float(ext) if ext is not None and pd.notna(ext) else 0.0)
            end = pd.Timestamp(start) + pd.Timedelta(days=round(years * 365.25))
            nav_at = last_nav.get(f["fund_id"])
            stale = nav_at is None or pd.isna(nav_at) or snap.at - pd.Timestamp(nav_at) > halt
            if snap.at > end and stale:
                out.add(str(f["fund_id"]))
        return out

    def _records(self, snap: Snapshot, stake_ids: Iterable[str] | None) -> list[ValuationRecord]:
        done = self._wound_up(snap)
        self.wound_up = sorted(done)
        funds = [f for f in snap.latest("funds")["fund_id"] if f not in done]
        fv = self.layer1.value(snap, funds)
        stakes = stake_values(snap, fv, list(stake_ids) if stake_ids is not None else None)
        stakes = stakes[
            np.isfinite(stakes["point"]) & (stakes["point"] > 0) & ~stakes["fund_id"].isin(done)
        ]
        quotes = self.layer2.quote(snap, stakes)
        rf = rollforward(snap, funds)
        widths = (stakes["p90"] - stakes["p10"]) / stakes["point"]
        median_width = widths.groupby(stakes["tier"]).median().to_dict()
        records = []
        for sid, s in stakes.iterrows():
            if sid not in quotes.index or not np.isfinite(
                float(cast(Any, quotes.at[sid, "price_mid"]))
            ):
                continue
            fid = str(s["fund_id"])
            strategy = str(snap.latest("funds").set_index("fund_id").at[fid, "strategy"])
            idx = strategy_index_series(snap, strategy)
            nav_at = s["nav_as_of"]
            move = (
                float(np.log(idx.iloc[-1] / idx.asof(nav_at)))
                if len(idx) and pd.notna(nav_at)
                else np.nan
            )
            q_vol = (
                float(np.std(np.diff(np.log(idx.to_numpy()[-253:]))) * np.sqrt(63))
                if len(idx) > 253
                else np.nan
            )
            tier = int(s["tier"]) if np.isfinite(s["tier"]) else 2
            context = {
                "tier": tier,
                "staleness_days": float((snap.at - pd.Timestamp(nav_at)).days)
                if pd.notna(nav_at)
                else 0.0,
                "proxy_move": move,
                "proxy_quarterly_vol": q_vol,
                "median_band_width": float(median_width.get(s["tier"], np.nan)),
            }
            records.append(
                build(
                    snap,
                    str(sid),
                    s.to_dict(),
                    quotes.loc[sid].to_dict(),
                    rf.loc[fid].to_dict(),
                    self.layer1.components.get(fid, {}),
                    context,
                    self.model_version,
                    self.spec_hash,
                )
            )
        return records
