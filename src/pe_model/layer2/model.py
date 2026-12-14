"""Layer 2 assembled: pacing per strategy, the rule-based fallback, the learned required
return where the frozen rule allows it, and the price quote per stake.

The rule (data-dependent choices are rules with stated cut-offs), applied
on the trades known at fit time, split by time (`layer2.selection.validation_share`):

1. The incumbent learned model is the hierarchical model on LP trades.
2. Listed-vehicle pooling replaces it only if it beats it (`cutoffs.beaten`).
3. The boosted challenger, then the network, each fitted only above its trade cut-off,
   replace the incumbent only if they beat it.
4. A strategy with at least `layer2_learned_min_trades_per_strategy` trades uses the winner
   only if the winner beats the fallback on that strategy's validation trades; every other
   strategy uses the fallback.
5. The winner is refitted on all known trades.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from pe_model import config
from pe_model.layer2.features import STRATEGIES, market_features, stake_features
from pe_model.layer2.pacing import Pacing, fit_pacing
from pe_model.layer2.pricer import quotes
from pe_model.layer2.required_return import Boosted, Fallback, Hierarchical, SignedNetwork
from pe_model.ml.ladder import beats
from pe_model.store import Snapshot


class Layer2:
    def __init__(
        self, learned: str | None = None, min_trades_per_strategy: int | None = None
    ) -> None:
        """`learned=None` applies the selection rule; a name forces that model (tests and
        diagnostics only)."""
        cut = config.load("cutoffs")["model_selection"]
        self.forced = learned
        self.learned_name: str | None = learned
        self.min_per_strategy = int(
            min_trades_per_strategy
            if min_trades_per_strategy is not None
            else cut["layer2_learned_min_trades_per_strategy"]
        )
        self.min_challenger = {
            "boosted": cut["layer2_boosted_min_trades"],
            "network": cut["layer2_network_min_trades"],
        }
        self.pacing: dict[str, Pacing] = {}
        self.fallback = Fallback()
        self.model: Any = None
        self.counts: dict[str, int] = {}
        self.use_learned: set[str] = set()
        self.selection_log: dict[str, Any] = {}

    def fit(
        self,
        snap: Snapshot,
        labels: pd.DataFrame,
        listed: pd.DataFrame | None = None,
        selection: pd.DataFrame | None = None,
    ) -> Layer2:
        defaults = config.load("layer2")["pacing"]["defaults"]
        self.pacing = {s: fit_pacing(snap, s, defaults) for s in STRATEGIES}
        known = (
            labels[pd.to_datetime(labels["known_at"], utc=True) <= snap.at]
            if len(labels)
            else labels
        )
        lis = None
        if listed is not None and len(listed):
            lis = listed[pd.to_datetime(listed["known_at"], utc=True) <= snap.at]
            hist = lis.groupby("as_of")["listed_discount"].mean()
            self.fallback.fit(known, hist)
        self.counts = (
            {str(k): int(n) for k, n in known["strategy"].value_counts().items()}
            if len(known)
            else {}
        )
        self.model, self.use_learned, self.selection_log = None, set(), {}
        self.learned_name = self.forced
        eligible = {k for k, n in self.counts.items() if n >= self.min_per_strategy}
        if not eligible:
            return self
        if self.forced is not None:
            self.model = self._make(self.forced, known, selection, lis)
            self.use_learned = eligible
            return self
        self._select(snap, known, selection, lis, eligible)
        return self

    def _make(
        self,
        name: str,
        labels: pd.DataFrame,
        selection: pd.DataFrame | None,
        listed: pd.DataFrame | None,
    ) -> Any:
        if name == "hierarchical":
            return Hierarchical().fit(labels, selection, None)
        if name == "hierarchical_pooled":
            return Hierarchical().fit(labels, selection, listed)
        if name == "boosted":
            return Boosted().fit(labels)
        if name == "network":
            return SignedNetwork().fit(labels, listed=listed)
        raise ValueError(name)

    def _select(
        self,
        snap: Snapshot,
        known: pd.DataFrame,
        selection: pd.DataFrame | None,
        lis: pd.DataFrame | None,
        eligible: set[str],
    ) -> None:
        share = float(config.load("layer2")["selection"]["validation_share"])
        k = known.sort_values("as_of")
        cut = round(len(k) * (1.0 - share))
        tr, va = k.iloc[:cut], k.iloc[cut:]
        log: dict[str, Any] = {"n_train": len(tr), "n_validation": len(va)}
        self.selection_log = log
        if len(tr) < 10 or len(va) < 10:
            log["decision"] = "fallback: too few trades to validate"
            return
        end = pd.Timestamp(tr["as_of"].max())
        sel_tr = (
            selection[pd.to_datetime(selection["as_of"], utc=True) <= end]
            if selection is not None and "as_of" in selection.columns
            else selection
        )
        lis_tr = lis[pd.to_datetime(lis["as_of"], utc=True) <= end] if lis is not None else None
        y = va["implied_return"].to_numpy(dtype=float)

        def err(name: str) -> np.ndarray:
            pred = self._make(name, tr, sel_tr, lis_tr).predict(va)[0]
            return np.abs(np.asarray(pred, dtype=float) - y)

        current, e_cur = "hierarchical", err("hierarchical")
        log["hierarchical_mae"] = float(e_cur.mean())
        challengers = []
        if config.load("layer2")["listed"]["pool"] and lis_tr is not None and len(lis_tr):
            challengers.append("hierarchical_pooled")
        challengers += [c for c, gate in self.min_challenger.items() if len(known) >= gate]
        for c in challengers:
            e = err(c)
            won = beats(e, e_cur)
            log[f"{c}_mae"], log[f"{c}_beats_{current}"] = float(e.mean()), won
            if won:
                current, e_cur = c, e
        fb = Fallback()
        if lis_tr is not None and len(lis_tr):
            fb.fit(tr, lis_tr.groupby("as_of")["listed_discount"].mean())
        growth = va["strategy"].map({s: p.growth for s, p in self.pacing.items()}).astype(float)
        e_fb = np.abs(fb.predict(va, growth)[0] - y)
        log["fallback_mae"] = float(e_fb.mean())
        log["learned"] = current
        strategies = va["strategy"].to_numpy()
        for st in sorted(eligible):
            mask = strategies == st
            won = bool(mask.sum() and beats(e_cur[mask], e_fb[mask]))
            log[f"{st}_learned_beats_fallback (n={int(mask.sum())})"] = won
            if won:
                self.use_learned.add(st)
        if self.use_learned:
            self.learned_name = current
            self.model = self._make(current, known, selection, lis)

    def required_return(self, rows: pd.DataFrame) -> pd.DataFrame:
        growth = rows["strategy"].map({s: p.growth for s, p in self.pacing.items()}).astype(float)
        fb_mean, fb_sd = self.fallback.predict(rows, growth)
        out = pd.DataFrame(
            {"r_mean": fb_mean, "r_sd": fb_sd, "source": "fallback"}, index=rows.index
        )
        if self.model is not None:
            use = rows["strategy"].isin(self.use_learned)
            if use.any():
                m, sd = self.model.predict(rows[use])
                out.loc[use, "r_mean"] = m
                out.loc[use, "r_sd"] = sd
                out.loc[use, "source"] = str(self.learned_name)
        return out

    def stake_rows(self, snap: Snapshot, stakes: pd.DataFrame) -> pd.DataFrame:
        """Features for each stake (from Layer 1 stake values: fund_id, point, p10, p90,
        unfunded; values in the stake's currency, which scales away in the features)."""
        market = market_features(snap)
        funds = snap.latest("funds").set_index("fund_id")
        rows = {}
        for sid, s in stakes.iterrows():
            fid = str(s["fund_id"])
            strategy = str(funds["strategy"].get(fid))
            pace = self.pacing.get(strategy)
            if pace is None or not np.isfinite(s["point"]):
                continue
            sd = (
                float(np.log(s["p90"] / s["p10"])) / 2.5631031310892007
                if s["p10"] > 0 and s["p90"] > 0
                else np.nan
            )
            unf = float(s["unfunded"]) if np.isfinite(s["unfunded"]) else 0.0
            f = stake_features(snap, fid, float(s["point"]), unf, sd, pace.life, market)
            rows[sid] = {
                **f,
                "point": s["point"],
                "p10": s["p10"],
                "p90": s["p90"],
                "unfunded": unf,
            }
        return pd.DataFrame.from_dict(rows, orient="index")

    def quote(self, snap: Snapshot, stakes: pd.DataFrame) -> pd.DataFrame:
        rows = self.stake_rows(snap, stakes)
        if rows.empty:
            return rows
        r = self.required_return(rows)
        q = quotes(self.pacing, rows, r)
        return rows[["strategy", "point", "p10", "p90", "unfunded"]].join(q)
