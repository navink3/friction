"""Command line entry point: `pe-model <command>`.

Each command is one stage of the work: write the generated documents, make synthetic data,
take in and audit real data, fit, report, value and score. `pe-model --help` lists them.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pe_model import __version__

CONTRACT_DOC = Path("docs/spec/data-contract-tables.md")


def _contract_doc(args: argparse.Namespace) -> int:
    from pe_model.contract.doc import render

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(), encoding="utf-8")
    print(f"wrote {path}")
    return 0


def _synth(args: argparse.Namespace) -> int:
    from pe_model.synth.generate import default_dir, generate_profile, write

    data = generate_profile(args.profile, args.seed)
    out = Path(args.out) if args.out else default_dir(args.profile, args.seed)
    manifest = write(data, out)
    rows = manifest["rows"]
    print(f"wrote {out}: {len(rows)} tables, {sum(rows.values()):,} rows")
    return 0


def _backtest(args: argparse.Namespace) -> int:
    import pandas as pd

    from pe_model.backtest import B0, B1, B2, acceptance, evaluate, nav_events, render
    from pe_model.store import PointInTimeStore

    available = {"B0": B0, "B1": B1, "B2": B2}
    names = args.models.split(",")
    unknown = set(names) - set(available)
    if unknown:
        raise SystemExit(f"unknown models: {sorted(unknown)}; available: {sorted(available)}")
    data = Path(args.data)
    store = PointInTimeStore.from_dir(data)
    if args.truth == "synthetic":
        # Planted truth: only for synthetic datasets, read here and never by model code.
        q = pd.read_parquet(data / "truth" / "fund_quarterly.parquet")
        funds = pd.read_parquet(data / "truth" / "funds.parquet")[["fund_id", "commitments"]]
        q = q.merge(funds, on="fund_id")
        events = pd.DataFrame(
            {
                "fund_id": q.fund_id,
                "as_of": q.as_of,
                "truth": q.true_lp_net,
                "commitments": q.commitments,
            }
        )
    else:
        events = nav_events(store)
    results = evaluate([available[n]() for n in names], store, events, window=args.window)
    title = f"Backtest: {', '.join(names)} on {data.name} ({args.truth} truth, {args.window})"
    text = render(results, title)
    if "B2" in results:
        text += "\n## Acceptance (against B2)\n\n| Model | Check | Result |\n|---|---|---|\n"
        for name in results:
            if name == "B2":
                continue
            for check, ok in acceptance(results, name).items():
                text += (
                    f"| {name} | {check} | {'–' if ok is None else ('pass' if ok else 'fail')} |\n"
                )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"wrote {out}")
    return 0


def _prove(args: argparse.Namespace) -> int:
    from pe_model.prove import run

    path = run(args.profile, args.seed, Path(args.out))
    print(f"wrote {path}")
    return 0


def _freeze(args: argparse.Namespace) -> int:
    from pe_model.freeze import freeze, verify

    if args.verify:
        ok, changed = verify()
        print(
            "matches the frozen specification"
            if ok
            else "CHANGED since the freeze:\n  " + "\n  ".join(changed)
        )
        return 0 if ok else 1
    record = freeze(args.label)
    print(f"frozen {len(record['files'])} files as {record['label']}: {record['spec_hash'][:12]}")
    return 0


def _fit(args: argparse.Namespace) -> int:
    from pe_model.run.fit import FitRefused, fit

    data = Path(args.data)
    out = Path(args.out) if args.out else Path("runs") / data.name
    try:
        run = fit(data, out, fresh=args.fresh, until=args.until)
    except FitRefused as exc:
        print(f"refusing to fit: {exc}")
        return 1
    print(f"wrote {out}; report: {out / 'validation-report.md'}")
    del run
    return 0


def _spec_doc(args: argparse.Namespace) -> int:
    from pe_model.spec_doc import render

    path = Path("docs/spec/frozen-spec.md")
    path.write_text(render())
    print(f"wrote {path}")
    return 0


def _templates(args: argparse.Namespace) -> int:
    from pe_model.intake.templates import write_templates

    written = write_templates(Path(args.out))
    print(f"wrote {len(written)} files to {args.out}")
    return 0


def _ingest(args: argparse.Namespace) -> int:
    from pe_model.intake.ingest import IntakeError, ingest

    try:
        manifest = ingest([Path(m) for m in args.mapping], Path(args.raw), Path(args.out))
    except IntakeError as exc:
        print(f"intake failed: {exc}")
        return 1
    rows = manifest["rows"]
    print(
        f"wrote {args.out}: {len(rows)} tables, {sum(rows.values()):,} rows, "
        f"{manifest['kind']} data, hash {manifest['data_hash'][:12]}; see intake-log.md"
    )
    return 0


def _check_data(args: argparse.Namespace) -> int:
    import json

    from pe_model.intake.checks import check_dataset, render

    data = Path(args.data)
    result = check_dataset(data)
    out = Path(args.out) if args.out else data / "audit"
    out.mkdir(parents=True, exist_ok=True)
    (out / "check-data.md").write_text(render(result, f"Data check: {data.name}"))
    (out / "check-data.json").write_text(json.dumps(result.as_dict(), indent=2, default=str))
    n_warn = sum(1 for f in result.findings if f.level == "warning")
    print(f"{len(result.errors)} errors, {n_warn} warnings; wrote {out / 'check-data.md'}")
    return 1 if result.errors else 0


def _export_raw(args: argparse.Namespace) -> int:
    from pe_model.intake.dataset import read_tables
    from pe_model.intake.export import export_raw

    path = export_raw(read_tables(args.data), Path(args.out), args.style)
    print(f"wrote raw files and {path}")
    return 0


def _final_report(args: argparse.Namespace) -> int:
    from pe_model.run.final import FinalRefused, final_report

    try:
        path = final_report(Path(args.run), args.open_test_window, not args.no_ablations)
    except FinalRefused as exc:
        print(f"refusing: {exc}")
        return 1
    print(f"wrote {path}")
    return 0


def _value(args: argparse.Namespace) -> int:
    import pandas as pd

    from pe_model.run.value import ValueRefused, value, write

    at = pd.Timestamp(args.at)
    if at.tzinfo is None:
        print("refusing: --at needs a time zone, e.g. 2024-06-28T21:00:00+00:00")
        return 1
    run = Path(args.run)
    try:
        records, info = value(run, at, Path(args.data) if args.data else None, args.stake)
    except ValueRefused as exc:
        print(f"refusing: {exc}")
        return 1
    out = Path(args.out) if args.out else run / "valuations" / at.strftime("%Y%m%dT%H%M%S%z")
    path = write(records, info, out)
    print(f"{len(records)} records; wrote {path} and {path.with_suffix('.csv')}")
    return 0


def _scorecard(args: argparse.Namespace) -> int:
    import pandas as pd

    from pe_model.run.monitor import ScorecardRefused, scorecard, write

    others: dict[str, Path] = {}
    cutoffs: dict[str, pd.Timestamp] = {}
    for item in args.other or []:
        name, sep, path = item.partition("=")
        if not sep or not name:
            print("refusing: --other takes NAME=FILE")
            return 1
        others[name] = Path(path)
    for item in args.cutoff or []:
        name, sep, when = item.partition("=")
        if name not in others or not sep or pd.Timestamp(when).tzinfo is None:
            print("refusing: --cutoff takes NAME=TIME, a name given to --other and a time zone")
            return 1
        cutoffs[name] = pd.Timestamp(when)
    records = Path(args.records)
    try:
        result, matched = scorecard(records, Path(args.data), others, cutoffs, args.version)
    except ScorecardRefused as exc:
        print(f"refusing: {exc}")
        return 1
    path = write(result, matched, Path(args.out) if args.out else records.parent / "scorecard")
    raised = [t["trigger"] for t in result["triggers"] if t["state"] == "raised"]
    print(f"{result['record']['truths_matched']} truths matched; wrote {path}")
    print("triggers raised: " + (", ".join(raised) if raised else "none"))
    return 0


def _model_docs(args: argparse.Namespace) -> int:
    from pe_model.run.docs import data_requirements, model_cards

    out = Path("docs/reference")
    out.mkdir(parents=True, exist_ok=True)
    (out / "model-cards.md").write_text(model_cards())
    (out / "data-requirements.md").write_text(data_requirements())
    print(f"wrote {out / 'model-cards.md'} and {out / 'data-requirements.md'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pe-model", description=__doc__)
    parser.add_argument("--version", action="version", version=f"pe-model {__version__}")
    sub = parser.add_subparsers(dest="command")

    doc = sub.add_parser("contract-doc", help="write the data contract tables as Markdown")
    doc.add_argument("--out", default=str(CONTRACT_DOC))
    doc.set_defaults(func=_contract_doc)

    synth = sub.add_parser("synth", help="generate a synthetic dataset with known truth")
    synth.add_argument("--profile", default="small", help="config/synth/<profile>.yaml")
    synth.add_argument("--seed", type=int, default=7)
    synth.add_argument("--out", default=None, help="default: data/synth/<profile>-seed<seed>")
    synth.set_defaults(func=_synth)

    bt = sub.add_parser("backtest", help="score models walk-forward through the harness")
    bt.add_argument("--data", required=True, help="dataset folder with tables/")
    bt.add_argument("--models", default="B0,B1,B2")
    bt.add_argument("--truth", choices=["reported", "synthetic"], default="reported")
    bt.add_argument("--window", choices=["expanding", "rolling"], default="expanding")
    bt.add_argument("--out", default="reports/backtest.md")
    bt.set_defaults(func=_backtest)

    pr = sub.add_parser("prove", help="every recovery check on a synthetic dataset")
    pr.add_argument("--profile", default="large")
    pr.add_argument("--seed", type=int, default=7)
    pr.add_argument("--out", default="data/proof", help="predictions, labels and logs")
    pr.set_defaults(func=_prove)

    fz = sub.add_parser("freeze", help="fingerprint code and configuration")
    fz.add_argument("--label", default="spec-frozen-v1")
    fz.add_argument("--verify", action="store_true", help="check nothing changed since")
    fz.set_defaults(func=_freeze)

    ft = sub.add_parser("fit", help="fit a dataset folder (real data only on frozen code)")
    ft.add_argument("--data", required=True, help="dataset folder (tables/, manifest.json)")
    ft.add_argument("--out", default=None, help="run folder; default runs/<dataset name>")
    ft.add_argument("--fresh", action="store_true", help="discard a previous run in --out")
    ft.add_argument("--until", choices=None, default=None, help="stop after this stage")
    ft.set_defaults(func=_fit)

    sd = sub.add_parser("spec-doc", help="write docs/spec/frozen-spec.md from the configuration")
    sd.set_defaults(func=_spec_doc)

    tp = sub.add_parser("templates", help="blank CSV templates and the data dictionary")
    tp.add_argument("--out", default="templates")
    tp.set_defaults(func=_templates)

    ig = sub.add_parser("ingest", help="map raw source files into a contract dataset")
    ig.add_argument("--mapping", action="append", required=True, help="mappings/<source>.yaml")
    ig.add_argument("--raw", required=True, help="folder the mapping's file paths are in")
    ig.add_argument("--out", required=True, help="dataset folder to write")
    ig.set_defaults(func=_ingest)

    cd = sub.add_parser("check-data", help="the automated data audit of a dataset folder")
    cd.add_argument("--data", required=True)
    cd.add_argument("--out", default=None, help="default: <data>/audit")
    cd.set_defaults(func=_check_data)

    fr = sub.add_parser("final-report", help="open the test window once; write the results")
    fr.add_argument("--run", required=True, help="a finished fit's run folder")
    fr.add_argument("--open-test-window", action="store_true", help="needed the first time")
    fr.add_argument("--no-ablations", action="store_true", help="skip the ablation walks")
    fr.set_defaults(func=_final_report)

    va = sub.add_parser("value", help="valuation records for stakes at a moment")
    va.add_argument("--run", required=True)
    va.add_argument("--at", required=True, help="UTC time with zone, e.g. 2024-06-28T21:00Z")
    va.add_argument("--data", default=None, help="dataset folder (default: the fitted one)")
    va.add_argument("--stake", action="append", default=None, help="stake id (repeatable)")
    va.add_argument("--out", default=None, help="output path stem")
    va.set_defaults(func=_value)

    sc = sub.add_parser("scorecard", help="score kept valuation records against later truths")
    sc.add_argument("--records", required=True, help="folder of kept records (.jsonl)")
    sc.add_argument("--data", required=True, help="dataset folder holding the later truths")
    sc.add_argument("--other", action="append", help="another valuer's answers, NAME=FILE.csv")
    sc.add_argument("--cutoff", action="append", help="its training cut-off, NAME=TIME with zone")
    sc.add_argument("--version", default=None, help="model version to score (default: latest)")
    sc.add_argument("--out", default=None, help="output folder (default: beside the records)")
    sc.set_defaults(func=_scorecard)

    pd2 = sub.add_parser("model-docs", help="write docs/reference model cards and data needs")
    pd2.set_defaults(func=_model_docs)

    ex = sub.add_parser("export-raw", help="rehearsal: write a dataset out as raw source files")
    ex.add_argument("--data", required=True)
    ex.add_argument("--out", required=True)
    ex.add_argument("--style", choices=["plain", "messy"], default="messy")
    ex.set_defaults(func=_export_raw)

    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    result: int = args.func(args)
    return result


if __name__ == "__main__":
    sys.exit(main())
