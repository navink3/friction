"""Read the project's configuration files (config/*.yaml)."""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


@cache
def load(name: str) -> dict[str, Any]:
    """`load("cutoffs")` reads config/cutoffs.yaml. Cached: configuration is fixed per run."""
    path = CONFIG_DIR / f"{name}.yaml"
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path} must hold a mapping")
    return data
