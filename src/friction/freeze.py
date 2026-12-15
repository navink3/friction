"""Freeze the specification.

The fingerprint covers every model source file, every configuration file and the lock file.
`friction fit` refuses to run unless the code and configuration match the frozen
fingerprint exactly, so real data is only ever fitted with the specification written before
it was seen.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as md
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / "config" / "frozen.yaml"
LIBRARIES = [
    "numpy",
    "pandas",
    "scipy",
    "statsmodels",
    "scikit-learn",
    "linearmodels",
    "numpyro",
    "jax",
    "lightgbm",
    "shap",
    "mapie",
    "tensorflow",
    "keras",
    "pandera",
]


def files() -> list[Path]:
    src = sorted((ROOT / "src" / "friction").rglob("*.py"))
    cfg = sorted(p for p in (ROOT / "config").rglob("*.yaml") if p.name != "frozen.yaml")
    return [*src, *cfg, ROOT / "pyproject.toml", ROOT / "uv.lock"]


def fingerprint() -> dict[str, str]:
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files()}


def digest(prints: dict[str, str]) -> str:
    h = hashlib.sha256()
    for name in sorted(prints):
        h.update(f"{name}:{prints[name]}\n".encode())
    return h.hexdigest()


def freeze(label: str) -> dict[str, Any]:
    prints = fingerprint()
    record = {
        "label": label,
        "frozen_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "spec_hash": digest(prints),
        "libraries": {lib: md.version(lib) for lib in LIBRARIES},
        "files": prints,
    }
    FROZEN.write_text(yaml.safe_dump(record, sort_keys=False))
    return record


def verify() -> tuple[bool, list[str]]:
    """(matches, changed files)."""
    if not FROZEN.exists():
        return False, ["config/frozen.yaml missing: nothing has been frozen"]
    frozen = yaml.safe_load(FROZEN.read_text())
    now = fingerprint()
    changed = sorted(
        {k for k in set(now) | set(frozen["files"]) if now.get(k) != frozen["files"].get(k)}
    )
    return not changed, changed
