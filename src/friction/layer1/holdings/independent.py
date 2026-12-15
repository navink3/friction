"""Independent revaluation.

Ignores the manager's mark: buyout and growth from a predicted EV/revenue multiple, real
estate from a predicted cap rate, each chosen by the model ladder. Where it disagrees with
the mark-forward value, the gap widens that holding's variance and flags it for review.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from friction import config
from friction.layer1.multiples import _asof, training_table
from friction.layer1.multiples import design as multiples_design
from friction.ml.ladder import MedianRule, climb, rungs
from friction.store import Snapshot

RE_FEATURES = ["real_yield", "occupancy", "walt_years", "indexed_lease_share"]
RE_MONOTONE = {"real_yield": 1, "occupancy": -1, "walt_years": -1, "indexed_lease_share": -1}


class _Fitted:
    def __init__(self, rung: str, model: Any, numeric: list[str]) -> None:
        self.rung, self.model, self.numeric = rung, model, numeric

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        if self.rung == "median_rule":
            return np.asarray(self.model.predict(x), dtype=float)
        return np.asarray(self.model.predict(x[self.numeric].to_numpy()), dtype=float)


def _fit_rung(
    name: str,
    x: pd.DataFrame,
    y: np.ndarray,
    numeric: list[str],
    median_keys: list[str],
    monotone: list[int],
) -> _Fitted:
    if name == "median_rule":
        return _Fitted(name, MedianRule(median_keys).fit(x, y), numeric)
    make = {r.name: r.make for r in rungs(monotone, len(x))}[name]
    return _Fitted(name, make().fit(x[numeric].to_numpy(), y), numeric)


def re_training_table(snap: Snapshot) -> pd.DataFrame:
    a = snap.latest("real_estate_assets")
    a = a[(a["as_of"] <= snap.at) & a["appraisal_cap_rate"].notna()]
    if a.empty:
        return a
    a = a.drop_duplicates(subset=["company_id", "appraisal_date"], keep="last")
    rates = snap.series("RATE-REAL10Y", "level")
    t = a.assign(
        real_yield=_asof(rates, a["as_of"]),
        target=np.log(a["appraisal_cap_rate"].astype(float)),
        period=pd.DatetimeIndex(a["as_of"]).year,
        group=a["company_id"],
        sector=a["property_type"],
    )
    for c in ("occupancy", "walt_years", "indexed_lease_share"):
        t[f"{c}_missing"] = t[c].isna().astype(float)
        t[c] = t[c].fillna(t[c].median())
    return t[np.isfinite(t["target"]) & t["real_yield"].notna()].reset_index(drop=True)


def re_design(t: pd.DataFrame, types: list[str]) -> tuple[pd.DataFrame, list[str], list[int]]:
    x = t[RE_FEATURES + [f"{c}_missing" for c in RE_FEATURES[1:]]].copy()
    for p in types:
        x[f"type_{p}"] = (t["sector"] == p).astype(float)
    numeric = list(x.columns)
    return (
        pd.concat([x, t[["sector", "period"]]], axis=1),
        numeric,
        [RE_MONOTONE.get(c, 0) for c in numeric],
    )


class Independent:
    """Fits the multiples and cap-rate ladders; values holdings without their marks."""

    def __init__(self) -> None:
        self.cfg: dict[str, Any] = config.load("layer1")["independent"]
        self.multiple: _Fitted | None = None
        self.cap: _Fitted | None = None
        self.sectors: list[str] = []
        self.types: list[str] = []
        self.rungs: dict[str, str] = {}
        self._fits = 0

    def fit(self, snap: Snapshot) -> None:
        reselect = self._fits % self.cfg["reselect_every_fits"] == 0
        self._fits += 1
        t = training_table(snap)
        if len(t) >= self.cfg["min_rows"]:
            self.sectors = sorted(t["sector"].dropna().unique())
            x, numeric, mono = multiples_design(t, self.sectors)
            y = t["target"].to_numpy()
            if reselect or "multiple" not in self.rungs:
                self.rungs["multiple"] = climb(
                    x, y, t["group"], numeric, ["sector", "period"], mono
                ).chosen
            self.multiple = _fit_rung(
                self.rungs["multiple"], x, y, numeric, ["sector", "period"], mono
            )
        r = re_training_table(snap)
        if len(r) >= self.cfg["min_rows"]:
            self.types = sorted(r["sector"].dropna().unique())
            x, numeric, mono = re_design(r, self.types)
            y = r["target"].to_numpy()
            if reselect or "cap_rate" not in self.rungs:
                self.rungs["cap_rate"] = climb(
                    x, y, r["group"], numeric, ["sector", "period"], mono
                ).chosen
            self.cap = _fit_rung(self.rungs["cap_rate"], x, y, numeric, ["sector", "period"], mono)

    def operating_ev(self, snap: Snapshot, fin: pd.DataFrame, sector: str) -> float | None:
        """Predicted enterprise value (local currency) from the latest fundamentals."""
        if self.multiple is None:
            return None
        f = fin.sort_values("as_of")
        f = f[f["revenue"].notna() & (f["revenue"] > 0)]
        if len(f) < 5:
            return None
        last = f.iloc[-1]
        growth = float(last["revenue"] / f["revenue"].iloc[-5] - 1)
        margin = float(last["ebitda"] / last["revenue"]) if pd.notna(last["ebitda"]) else np.nan
        if not np.isfinite(margin):
            return None
        rates = snap.series("RATE-UST10Y", "level")
        row = pd.DataFrame(
            [
                {
                    "growth": growth,
                    "margin": margin,
                    "log_revenue": float(np.log(last["revenue"])),
                    "y10": float(rates.iloc[-1]) if len(rates) else np.nan,
                    "private": 1.0,
                    "sector": sector,
                    "period": int(snap.at.year),
                }
            ]
        )
        x, _, _ = multiples_design(row, self.sectors)
        return float(np.exp(self.multiple.predict(x)[0]) * last["revenue"])

    def property_gav(self, snap: Snapshot, asset: Mapping[Any, Any]) -> float | None:
        if self.cap is None or not pd.notna(asset.get("noi_forward")):
            return None
        rates = snap.series("RATE-REAL10Y", "level")
        row = {
            "real_yield": float(rates.iloc[-1]) if len(rates) else np.nan,
            "sector": asset.get("property_type"),
            "period": int(snap.at.year),
        }
        for c in ("occupancy", "walt_years", "indexed_lease_share"):
            v = asset.get(c)
            row[c] = float(v) if v is not None and pd.notna(v) else 0.0
            row[f"{c}_missing"] = 0.0 if v is not None and pd.notna(v) else 1.0
        x, _, _ = re_design(pd.DataFrame([row]), self.types)
        cap = float(np.exp(self.cap.predict(x)[0]))
        return float(asset["noi_forward"]) / cap if cap > 0 else None
