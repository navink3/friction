"""Score a rehearsal run against the planted truth it never saw.

Usage: python reports/rehearsal/compare.py <run folder> <synth folder> <out.json>

The emitted (assembled) model and B2, on every event the fit and the final report valued
(train, validation and test), against the true LP net value the generator planted: MAE,
mean signed error, calibrated 80% coverage, the leakage test and realised leakage.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from friction.backtest.metrics import leakage_test, realised_leakage
from friction.calibration.conformal import coverage
from friction.intake.dataset import read_tables
from friction.run.components import model_frame
from friction.run.scoring import market_vol, score
from friction.store import PointInTimeStore


def main() -> None:
    run, synth, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    meta = json.loads((run / "run.json").read_text())
    store = PointInTimeStore(read_tables(meta["data"]))
    vol = market_vol(store)
    truth = pd.read_parquet(synth / "truth" / "fund_quarterly.parquet")[
        ["fund_id", "as_of", "true_lp_net"]
    ]
    asm = pd.read_parquet(run / "assembled.parquet")
    walk = pd.read_parquet(run / "walk-truths.parquet")
    if (run / "final-assembled.parquet").exists():
        asm = pd.concat([asm, pd.read_parquet(run / "final-assembled.parquet")], ignore_index=True)
        walk = pd.concat([walk, pd.read_parquet(run / "final-walk.parquet")], ignore_index=True)
    frames = {"assembled": asm, "B2": model_frame(walk, "B2").dropna(subset=["point"])}
    res: dict[str, dict[str, dict[str, float]]] = {}
    for name, df in frames.items():
        d = df.drop(columns=["truth"], errors="ignore").merge(truth, on=["fund_id", "as_of"])
        d = d.rename(columns={"true_lp_net": "truth"}).assign(model=name)
        s = score(store, d, vol)["scored"]
        res[name] = {}
        for seg in ("train", "validation", "test", "all"):
            g = s if seg == "all" else s[s["segment"] == seg]
            if g.empty:
                continue
            row = {
                "n": float(len(g)),
                "mae": float(g["abs_err"].mean()),
                "mean_signed": float(g["rel_err"].mean()),
                "leakage_p": float(leakage_test(g).get("joint_p", float("nan"))),
                "realised_bps": float(realised_leakage(g)["L_bps"]),
            }
            if {"p10", "p90"} <= set(g.columns):
                row["coverage"] = coverage(g, "p10", "p90")
            res[name][seg] = row
    out.write_text(json.dumps(res, indent=2))
    for name, segs in res.items():
        for seg, r in segs.items():
            cov = f"{r['coverage']:.1%}" if "coverage" in r else "–"
            print(
                f"{name:10s} {seg:10s} n={r['n']:6.0f} MAE {r['mae']:.1%} signed"
                f" {r['mean_signed']:+.1%} coverage {cov} leakage p {r['leakage_p']:.3g}"
                f" realised {r['realised_bps']:.0f} bps"
            )


if __name__ == "__main__":
    main()
