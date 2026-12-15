"""`friction value`: valuation records for any stake at any moment, from a fitted run.

The frozen engine runs with the assembled model in its Layer 1 slot, continuing from the
fit's saved state (the walk-forward's fitted components, the selection, the calibration
history, Layer 2's labels). The dataset may hold newer data than the fit saw: that is how
the model is used live. The code must be the code the run was fitted with.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from friction import __version__
from friction.contract.output import ValuationRecord
from friction.freeze import digest, fingerprint
from friction.intake.dataset import data_hash, read_tables
from friction.run import persist
from friction.run.assembled import AssembledValuer, Calibrator, engine
from friction.run.components import ComponentSet
from friction.run.scoring import market_vol
from friction.run.selection import Selection
from friction.store import PointInTimeStore


class ValueRefused(RuntimeError):
    pass


def value(
    run_dir: Path,
    at: pd.Timestamp,
    data: Path | None = None,
    stake_ids: Sequence[str] | None = None,
) -> tuple[list[ValuationRecord], dict[str, Any]]:
    meta: dict[str, Any] = json.loads((run_dir / "run.json").read_text())
    if not meta["stages"].get("state", {}).get("done"):
        raise ValueRefused("the fit has not finished")
    if digest(fingerprint()) != meta["spec"]["hash"]:
        raise ValueRefused("the code or configuration changed since this run was fitted")
    tables = read_tables(data or Path(meta["data"]))
    store = PointInTimeStore(tables)
    cs: ComponentSet = persist.load(run_dir / "state.pkl")
    final = run_dir / "calibration-history-final.parquet"
    hist = pd.read_parquet(final if final.exists() else run_dir / "calibration-history.parquet")
    sel = Selection.load(run_dir / "selection.json")
    valuer = AssembledValuer(sel, Calibrator(hist, market_vol(store, at)), cs)
    listed = pd.read_parquet(run_dir / "listed-labels.parquet")
    eng = engine(
        store,
        pd.read_parquet(run_dir / "labels.parquet"),
        valuer,
        listed if len(listed) else None,
        model_version=f"friction {__version__}, run {run_dir.name}",
        spec_hash=meta["spec"]["hash"],
    )
    records = eng.revalue(at, stake_ids)
    info = {
        "at": str(at),
        "data_hash": data_hash(tables),
        "fitted_on": meta["data_hash"],
        "wound_up": eng.wound_up,
        "records": len(records),
    }
    return records, info


def write(records: list[ValuationRecord], info: dict[str, Any], out: Path) -> Path:
    """`<out>.jsonl` (full records) and `<out>.csv` (one line per stake)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix(".jsonl").open("w") as f:
        f.write(json.dumps({"info": info}) + "\n")
        for r in records:
            f.write(r.model_dump_json() + "\n")
    rows = [
        {
            "stake_id": r.stake_id,
            "fund_id": r.fund_id,
            "fv_p10": r.fv_p10,
            "fv_point": r.fv_point,
            "fv_p90": r.fv_p90,
            "price_bid": r.price_bid,
            "price_mid": r.price_mid,
            "price_ask": r.price_ask,
            "discount_fv": r.discount_fv,
            "data_tier": int(r.data_tier),
            "status": str(r.status),
        }
        for r in records
    ]
    pd.DataFrame(rows).to_csv(out.with_suffix(".csv"), index=False)
    return out.with_suffix(".jsonl")
