"""Rehearse the real-data path on synthetic data, through the CLI only.

Usage: python reports/rehearsal/rehearse.py <work folder> <profile> [variant ...]

Each variant: generate, export as a vendor would deliver it, ingest, check, fit, open the
test window, value. The commands are the training runbook's, run as written; degraded
variants remove data from the ingested dataset before the data check. The pipeline never
reads the planted truth; `compare.py` scores the results against it afterwards.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

HOLDINGS = [
    "holdings",
    "holding_entries",
    "company_financials",
    "venture_rounds",
    "credit_positions",
    "infra_cashflows",
    "real_estate_assets",
    "realisations",
]
VARIANTS = {
    "full": {"drop": [], "ablations": True},
    "no-holdings": {"drop": HOLDINGS, "ablations": False},
    "no-trades": {"drop": ["secondary_trades"], "ablations": False},
    "descriptors-only": {
        "drop": ["fund_nav", "fund_cashflows", "stake_accounts", *HOLDINGS],
        "ablations": False,
    },
    "short-history": {"keep_from": "2018-07-01", "ablations": False},
}


def sh(log: Path, *args: str) -> int:
    with log.open("a") as f:
        f.write(f"\n$ friction {' '.join(args)}\n")
        f.flush()
        started = time.time()
        code = subprocess.call([".venv/bin/friction", *args], stdout=f, stderr=subprocess.STDOUT)
        f.write(f"[exit {code}, {time.time() - started:.0f}s]\n")
    return code


def degrade(src: Path, dst: Path, spec: dict) -> None:  # type: ignore[type-arg]
    shutil.copytree(src, dst)
    tables = dst / "tables"
    for name in spec.get("drop", []):
        (tables / f"{name}.parquet").unlink(missing_ok=True)
    if "keep_from" in spec:
        cut = pd.Timestamp(spec["keep_from"], tz="UTC")
        for p in tables.glob("*.parquet"):
            df = pd.read_parquet(p)
            if p.stem not in (
                "funds",
                "managers",
                "fund_terms",
                "stakes",
                "companies",
                "instruments",
                "comparable_members",
                "listed_vehicles",
            ):
                df = df[df["as_of"] >= cut]
            df.to_parquet(p, index=False)
    m = json.loads((dst / "manifest.json").read_text())
    m["degraded"] = spec
    (dst / "manifest.json").write_text(json.dumps(m, indent=2))
    for stale in ("audit", "intake-log.md", "intake-log.jsonl"):
        path = dst / stale
        if path.is_dir():
            shutil.rmtree(path)


def main() -> None:
    work, profile = Path(sys.argv[1]), sys.argv[2]
    names = sys.argv[3:] or list(VARIANTS)
    work.mkdir(parents=True, exist_ok=True)
    log = work / f"rehearsal-{profile}.log"
    synth, raw, base = (
        work / f"{profile}-synth",
        work / f"{profile}-raw",
        work / f"{profile}-ingested",
    )
    summary: dict[str, dict[str, int]] = {}
    if not base.exists():
        sh(log, "synth", "--profile", profile, "--seed", "7", "--out", str(synth))
        sh(log, "export-raw", "--data", str(synth), "--out", str(raw), "--style", "messy")
        sh(
            log,
            "ingest",
            "--mapping",
            str(raw / "mapping.yaml"),
            "--raw",
            str(raw),
            "--out",
            str(base),
        )
    for name in names:
        spec = VARIANTS[name]
        data = work / f"{profile}-{name}"
        run = work / f"runs/{profile}-{name}"
        if not data.exists():
            degrade(base, data, spec)
        codes = {"check-data": sh(log, "check-data", "--data", str(data))}
        codes["fit"] = sh(log, "fit", "--data", str(data), "--out", str(run))
        if codes["fit"] == 0:
            extra = [] if spec["ablations"] else ["--no-ablations"]
            codes["final-report"] = sh(
                log, "final-report", "--run", str(run), "--open-test-window", *extra
            )
            last = pd.read_parquet(data / "tables" / "fund_nav.parquet")["as_of"].max()
            at = (pd.Timestamp(last) + pd.Timedelta(days=1)).strftime("%Y-%m-%dT21:00:00+00:00")
            codes["value"] = sh(log, "value", "--run", str(run), "--at", at)
        summary[name] = codes
        (work / f"rehearsal-{profile}.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
