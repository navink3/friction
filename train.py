"""Train and evaluate the whole model on one dataset folder.

    python train.py --data data/<dataset>            # writes runs/<dataset>/
    python train.py --data data/<dataset> --fresh    # discard an earlier run first

Three steps, each stopping the run if it fails:

1. **Freeze.** The code and configuration are compared with the frozen specification
   (`config/frozen.yaml`). On real data any difference refuses the fit; on a dataset
   marked synthetic it is reported and the fit goes ahead.
2. **Data audit.** Every automated check of the data contract (`pe-model check-data`);
   any error stops the run. Written to `<data>/audit/check-data.md`.
3. **Fit and evaluation** (`pe-model fit`). Every candidate walked forward over the
   training and validation windows, the selection rules, band calibration, Layer 2, the
   saved state, `validation-report.md`, and then `model-evaluation.md` and `.json`: every
   model in and out of sample, confusion matrices, classifiers, the hyperparameter search,
   SHAP values and the diagnostic tests. The test window (the latest two years) is not
   looked at; `pe-model final-report --run runs/<dataset> --open-test-window` opens it
   once, after the validation review.

Every setting is in `config/`: `ml.yaml` holds the learned models' hyperparameters, their
search ranges, the classifiers and the evaluation; `cutoffs.yaml` the model-selection
rules; `backtest.yaml` the folds and windows. They are listed in
`docs/reference/model-cards.md`. Nothing here listens on a network or sends data anywhere.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    from pe_model.freeze import verify
    from pe_model.intake.checks import check_dataset, render
    from pe_model.intake.dataset import is_synthetic, read_manifest
    from pe_model.run.fit import FitRefused, fit

    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--data", required=True, help="dataset folder (tables/, manifest.json)")
    parser.add_argument("--out", default=None, help="run folder; default runs/<dataset name>")
    parser.add_argument("--fresh", action="store_true", help="discard an earlier run in --out")
    args = parser.parse_args(argv)
    data = Path(args.data)
    out = Path(args.out) if args.out else Path("runs") / data.name

    print("1. freeze")
    ok, changed = verify()
    synthetic = is_synthetic(read_manifest(data))
    if ok:
        print("   code and configuration match the frozen specification")
    elif synthetic:
        print(f"   {len(changed)} files differ from the freeze; allowed on synthetic data")
    else:
        print("   refusing: the code differs from the freeze and the data is real:")
        print("   " + "\n   ".join(changed[:20]))
        return 1

    print("2. data audit")
    result = check_dataset(data)
    audit = data / "audit"
    audit.mkdir(parents=True, exist_ok=True)
    (audit / "check-data.md").write_text(render(result, f"Data check: {data.name}"))
    (audit / "check-data.json").write_text(json.dumps(result.as_dict(), indent=2, default=str))
    warnings = sum(1 for f in result.findings if f.level == "warning")
    print(f"   {len(result.errors)} errors, {warnings} warnings: {audit / 'check-data.md'}")
    if result.errors:
        return 1

    print("3. fit and evaluation")
    try:
        fit(data, out, fresh=args.fresh)
    except FitRefused as exc:
        print(f"   refusing to fit: {exc}")
        return 1
    print(f"   {out / 'validation-report.md'}")
    print(f"   {out / 'model-evaluation.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
