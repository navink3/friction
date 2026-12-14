"""Which selection and calibration truth to use, judged against the planted truth (D-28).

Usage: python reports/rehearsal/truth_options.py <run folder> <synth folder> <out.json>

From the large rehearsal's saved walk-forward (every candidate, every proxy truth), compose
the emitted model under each option, calibrate its band on the option's truth, and score it
against the true value the pipeline never saw. Nothing is refitted.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from pe_model.backtest.metrics import leakage_test, realised_leakage
from pe_model.calibration.conformal import coverage
from pe_model.intake.dataset import read_tables
from pe_model.run.assembled import Calibrator, compose
from pe_model.run.scoring import market_vol, score
from pe_model.run.selection import Selection
from pe_model.run.truths import with_truth
from pe_model.store import PointInTimeStore

ALL_L1 = dict.fromkeys(
    ["buyout", "growth", "venture", "private_credit", "real_estate", "infrastructure"], "layer1"
)


def main() -> None:
    run, synth, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    meta = json.loads((run / "run.json").read_text())
    store = PointInTimeStore(read_tables(meta["data"]))
    vol = market_vol(store)
    wide = pd.concat(
        [pd.read_parquet(run / "walk-truths.parquet"), pd.read_parquet(run / "final-walk.parquet")],
        ignore_index=True,
    )
    planted = pd.read_parquet(synth / "truth" / "fund_quarterly.parquet")[
        ["fund_id", "as_of", "true_lp_net"]
    ]
    built = Selection.load(run / "selection.json")
    options = {
        "as built (D-28 proposal): rules on unsmoothed+manager, network kept": (
            built,
            "unsmoothed_nav_manager",
        ),
        "same routes, no network, calibrated on unsmoothed NAV": (
            Selection(built.routes, False),
            "unsmoothed_nav",
        ),
        "Layer 1 everywhere, no network, calibrated on unsmoothed NAV": (
            Selection(ALL_L1, False),
            "unsmoothed_nav",
        ),
        "Layer 1 everywhere, no network, calibrated on reported NAV": (
            Selection(ALL_L1, False),
            "reported_nav",
        ),
        "Layer 1 everywhere, no network, calibrated on unsmoothed+manager": (
            Selection(ALL_L1, False),
            "unsmoothed_nav_manager",
        ),
        "v1 rule routes (L1 infra, venture; B2 else), calibrated on unsmoothed NAV": (
            Selection(
                {**dict.fromkeys(ALL_L1, "B2"), "infrastructure": "layer1", "venture": "layer1"},
                False,
            ),
            "unsmoothed_nav",
        ),
    }
    keep = [
        "fund_id",
        "as_of",
        "strategy",
        "segment",
        "commitments",
        "truth_known_at",
        "reported_nav",
        "unsmoothed_nav",
        "unsmoothed_nav_manager",
    ]
    res = {}
    for name, (sel, truth) in options.items():
        asm = wide[keep].join(compose(wide, wide["strategy"], sel))
        hist = with_truth(asm, truth)
        walked = Calibrator(hist, vol).walk()
        asm["p10"], asm["p90"] = walked["p10_c"].to_numpy(), walked["p90_c"].to_numpy()
        d = asm.merge(planted, on=["fund_id", "as_of"]).assign(truth=lambda x: x["true_lp_net"])
        s = score(store, d.assign(model="x"), vol)["scored"]
        s12 = s[s["tier"] <= 2]
        row = {}
        for seg, g in (("all", s), ("test", s[s["segment"] == "test"]), ("tier 1-2", s12)):
            row[seg] = {
                "mae": float(g["abs_err"].mean()),
                "mean_signed": float(g["rel_err"].mean()),
                "coverage": coverage(g, "p10", "p90"),
                "realised_bps": float(realised_leakage(g)["L_bps"]),
            }
        row["all"]["leakage_p"] = float(leakage_test(s).get("joint_p", float("nan")))
        res[name] = row
        a, t = row["all"], row["test"]
        print(
            f"{name}\n   all: MAE {a['mae']:.1%} signed {a['mean_signed']:+.1%} coverage"
            f" {a['coverage']:.1%} leakage p {a['leakage_p']:.2g} realised {a['realised_bps']:.0f}"
            f" bps | test: MAE {t['mae']:.1%} signed {t['mean_signed']:+.1%} coverage"
            f" {t['coverage']:.1%} realised {t['realised_bps']:.0f} bps"
        )
    out.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
