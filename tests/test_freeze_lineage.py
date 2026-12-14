"""The logic of every file in the first freeze is unchanged, unless the file is listed below
with the decision that changed it.

`docs/spec/lineage-v1.yaml` holds, for each file frozen as `spec-frozen-v1`, a hash of what
the file does: for Python, the syntax tree without docstrings (so comments, docstrings and
layout do not count); for YAML, the parsed values; for anything else, the bytes. The hashes
are of Python 3.12's syntax tree, the version the project pins.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from pe_model import freeze as F

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "docs" / "spec" / "frozen-v1.yaml"
LINEAGE = ROOT / "docs" / "spec" / "lineage-v1.yaml"

# Files of the first freeze whose logic or displayed text has changed since, and why. Adding
# an entry needs a logged decision: everything else is the specification the data will meet.
AMENDABLE = {
    "src/pe_model/cli.py": "D-24: commands for intake, fitting, reports and valuation",
    "src/pe_model/backtest/ml_rules.py": "D-26: Layer 1 against B2 also weighs realised leakage",
    "src/pe_model/spec_doc.py": "D-26, D-32, D-37: the frozen specification states the amended"
    " rule and the settings of the learned models",
    "src/pe_model/ml/ladder.py": "D-32: settings read from config/ml.yaml, predictions unchanged;"
    " D-37: `climb` can take a challenger design's rungs, the default ladder unchanged",
    "src/pe_model/contract/output.py": "D-47: one error message reworded",
    "src/pe_model/contract/tables.py": "D-47: three field descriptions reworded",
    "src/pe_model/prove.py": "D-47: two lines of the report's text reworded",
}


def logic_hash(name: str, text: str) -> str:
    """A hash of what a file does, not of how it is written."""
    if name.endswith(".py"):
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                first = node.body[0] if node.body else None
                if (
                    isinstance(first, ast.Expr)
                    and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)
                ):
                    node.body = node.body[1:] or [ast.Pass()]
        canonical = ast.dump(tree)
    elif name.endswith((".yaml", ".yml")):
        canonical = json.dumps(yaml.safe_load(text), sort_keys=True, default=str)
    else:
        canonical = text
    return hashlib.sha256(canonical.encode()).hexdigest()


def v1_logic() -> dict[str, str]:
    files: dict[str, str] = yaml.safe_load(LINEAGE.read_text())["files"]
    return files


def current_logic() -> dict[str, str]:
    return {
        name: logic_hash(name, (ROOT / name).read_text())
        for name in v1_logic()
        if (ROOT / name).exists()
    }


def changed_since_v1(now: dict[str, str]) -> list[str]:
    """v1 files whose logic differs now, or that no longer exist."""
    return sorted(name for name, digest in v1_logic().items() if now.get(name) != digest)


def test_v1_record_is_the_tagged_freeze() -> None:
    record = yaml.safe_load(V1.read_text())
    assert record["label"] == "spec-frozen-v1"
    assert record["spec_hash"] == F.digest(record["files"])
    assert set(v1_logic()) == set(record["files"]), "the lineage covers every file of v1"


def test_only_amendable_v1_files_have_changed() -> None:
    unexpected = [n for n in changed_since_v1(current_logic()) if n not in AMENDABLE]
    assert not unexpected, f"frozen in v1 and changed without a logged decision: {unexpected}"


def test_comments_and_layout_do_not_count_but_logic_does() -> None:
    a = 'def f(x):\n    """Doubles."""\n    return 2 * x  # twice\n'
    b = "def f(x):\n    return 2 * x\n"
    c = "def f(x):\n    return 3 * x\n"
    assert logic_hash("m.py", a) == logic_hash("m.py", b)
    assert logic_hash("m.py", a) != logic_hash("m.py", c)
    assert logic_hash("c.yaml", "a: 1  # note\n") == logic_hash("c.yaml", "# top\na: 1\n")
    assert logic_hash("c.yaml", "a: 1\n") != logic_hash("c.yaml", "a: 2\n")


def test_an_edit_to_a_frozen_model_file_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    now = dict(v1_logic())
    now["src/pe_model/layer1/model.py"] = "edited"
    assert changed_since_v1(now) == ["src/pe_model/layer1/model.py"]
    del now["src/pe_model/layer2/model.py"]
    assert "src/pe_model/layer2/model.py" in changed_since_v1(now), "a deletion is a change"


def test_amendable_files_were_frozen_in_v1() -> None:
    assert set(AMENDABLE) <= set(v1_logic()), "an entry that was never frozen is a typo"
