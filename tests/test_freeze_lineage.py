"""The logic of every file in the first freeze is unchanged, unless the file is listed below
with the decision that changed it.

`docs/spec/lineage-v1.yaml` holds, for each file frozen as `spec-frozen-v1`, a hash of what
the file does: for Python, the syntax tree without docstrings (so comments, docstrings and
layout do not count); for YAML, the parsed values; for anything else, the bytes. The hashes
are of Python 3.12's syntax tree, the version the project pins.

The project, its package and its command took the repository's name after the first freeze
(D-48, D-49). A name is not logic, so each file is read under the names the first freeze
used: the record lists `src/pe_model/...` for what is now `src/friction/...`, an import
from `friction` is hashed as the import from `pe_model` it was, and the lines of
`pyproject.toml` and `uv.lock` that carry a name are put back. Any other difference in a
file, such as a changed call, a dependency or a locked version, still counts.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from friction import freeze as F

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "docs" / "spec" / "frozen-v1.yaml"
LINEAGE = ROOT / "docs" / "spec" / "lineage-v1.yaml"

# Files of the first freeze whose logic or displayed text has changed since, and why. Adding
# an entry needs a logged decision: everything else is the specification the data will meet.
AMENDABLE = {
    "src/friction/cli.py": "D-24: commands for intake, fitting, reports and valuation;"
    " D-49: the command is named `friction`",
    "src/friction/backtest/ml_rules.py": "D-26: Layer 1 against B2 also weighs realised leakage",
    "src/friction/spec_doc.py": "D-26, D-32, D-37: the frozen specification states the amended"
    " rule and the settings of the learned models; D-49: its text names the command `friction`",
    "src/friction/ml/ladder.py": "D-32: settings read from config/ml.yaml, predictions unchanged;"
    " D-37: `climb` can take a challenger design's rungs, the default ladder unchanged",
    "src/friction/contract/output.py": "D-47: one error message reworded",
    "src/friction/contract/tables.py": "D-47: three field descriptions reworded",
    "src/friction/prove.py": "D-47: two lines of the report's text reworded",
    "src/friction/freeze.py": "D-49: the folder it fingerprints is `src/friction`",
    "src/friction/contract/doc.py": "D-49: the header of the document it writes names the"
    " renamed file and command",
}

# The package's name now and in the first freeze (D-49).
PACKAGE, PACKAGE_AT_V1 = "friction", "pe_model"

# The lines of `pyproject.toml` and `uv.lock` that carry a name: as they are now, and as
# they were in the first freeze (D-48, D-49).
LINES_AT_V1 = {
    'name = "friction"': 'name = "pe-stake-model"',
    'friction = "friction.cli:main"': 'pe-model = "pe_model.cli:main"',
    'module-name = "friction"': 'module-name = "pe_model"',
    'packages = ["friction"]': 'packages = ["pe_model"]',
    '"src/friction/spec_doc.py" = ["E501"]  # Markdown table rows cannot be wrapped': (
        '"src/pe_model/spec_doc.py" = ["E501"]  # Markdown table rows cannot be wrapped'
    ),
}


def now(name: str) -> str:
    """Today's path of a file that the record lists under the first freeze's package name."""
    old = f"src/{PACKAGE_AT_V1}/"
    return f"src/{PACKAGE}/{name[len(old) :]}" if name.startswith(old) else name


def named_as_in_v1(name: str, text: str, lines: dict[str, str] = LINES_AT_V1) -> str:
    """`pyproject.toml` or `uv.lock` with its names as the first freeze had them.

    The lock lists its packages in name order, so the project's entry is also put back in
    its place. Every other file is returned unchanged.
    """
    if name not in ("pyproject.toml", "uv.lock"):
        return text
    text = "\n".join(lines.get(line, line) for line in text.split("\n"))
    if name == "uv.lock":
        gap = "\n\n[[package]]\n"
        head, *entries = text.rstrip("\n").split(gap)
        entries.sort(key=lambda entry: entry.split('"', 2)[1])  # stable: by package name only
        text = gap.join([head, *entries]) + "\n"
    return text


def logic_hash(name: str, text: str) -> str:
    """A hash of what a file does, not of how it is written or what the package is called."""
    if name.endswith(".py"):
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                package, dot, rest = node.module.partition(".")
                if package == PACKAGE:
                    node.module = PACKAGE_AT_V1 + dot + rest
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
    """Each file of the first freeze as it is today, under the name the record gives it."""
    return {
        name: logic_hash(name, named_as_in_v1(name, (ROOT / now(name)).read_text()))
        for name in v1_logic()
        if (ROOT / now(name)).exists()
    }


def changed_since_v1(current: dict[str, str]) -> list[str]:
    """v1 files whose logic differs now, or that no longer exist."""
    return sorted(name for name, digest in v1_logic().items() if current.get(name) != digest)


def test_v1_record_is_the_tagged_freeze() -> None:
    record = yaml.safe_load(V1.read_text())
    assert record["label"] == "spec-frozen-v1"
    assert record["spec_hash"] == F.digest(record["files"])
    assert set(v1_logic()) == set(record["files"]), "the lineage covers every file of v1"


def test_only_amendable_v1_files_have_changed() -> None:
    changed = [now(name) for name in changed_since_v1(current_logic())]
    unexpected = [path for path in changed if path not in AMENDABLE]
    assert not unexpected, f"frozen in v1 and changed without a logged decision: {unexpected}"


def test_comments_and_layout_do_not_count_but_logic_does() -> None:
    a = 'def f(x):\n    """Doubles."""\n    return 2 * x  # twice\n'
    b = "def f(x):\n    return 2 * x\n"
    c = "def f(x):\n    return 3 * x\n"
    assert logic_hash("m.py", a) == logic_hash("m.py", b)
    assert logic_hash("m.py", a) != logic_hash("m.py", c)
    assert logic_hash("c.yaml", "a: 1  # note\n") == logic_hash("c.yaml", "# top\na: 1\n")
    assert logic_hash("c.yaml", "a: 1\n") != logic_hash("c.yaml", "a: 2\n")


def test_the_package_name_does_not_count_but_what_is_imported_does() -> None:
    then = "from pe_model import freeze\nfrom pe_model.layer1 import model\n\nfit = model.fit\n"
    renamed = then.replace(PACKAGE_AT_V1, PACKAGE)
    assert logic_hash("m.py", renamed) == logic_hash("m.py", then)
    assert logic_hash("m.py", renamed.replace("layer1", "layer2")) != logic_hash("m.py", then)
    shown = 'print("pe_model")\n'
    assert logic_hash("m.py", shown.replace(PACKAGE_AT_V1, PACKAGE)) != logic_hash("m.py", shown)
    assert now("src/pe_model/layer1/model.py") == "src/friction/layer1/model.py"
    assert now("config/layer1.yaml") == "config/layer1.yaml"


def test_the_project_name_does_not_count_but_a_dependency_does() -> None:
    def lock(*entries: str) -> str:
        return "version = 1\n\n" + "\n\n".join(f"[[package]]\n{e}" for e in entries) + "\n"

    def project(name: str) -> str:
        return f'name = "{name}"\nsource = {{ editable = "." }}'

    lines = {'name = "new-name"': 'name = "old-name"'}
    attrs, numpy = 'name = "attrs"\nversion = "25.4"', 'name = "numpy"\nversion = "2.3"'
    then = lock(attrs, numpy, project("old-name"))
    renamed = lock(attrs, project("new-name"), numpy)
    assert named_as_in_v1("uv.lock", renamed, lines) == then
    upgraded = renamed.replace('"2.3"', '"2.4"')
    assert named_as_in_v1("uv.lock", upgraded, lines) != then

    then = '[project]\nname = "old-name"\ndependencies = ["numpy"]\n'
    renamed = then.replace("old-name", "new-name")
    assert named_as_in_v1("pyproject.toml", renamed, lines) == then
    widened = renamed.replace('["numpy"]', '["numpy", "scipy"]')
    assert named_as_in_v1("pyproject.toml", widened, lines) != then
    assert named_as_in_v1("src/friction/freeze.py", renamed, lines) == renamed


def test_an_edit_to_a_frozen_model_file_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    # The record's own names: it lists the package as the first freeze called it.
    current = dict(v1_logic())
    current["src/pe_model/layer1/model.py"] = "edited"
    assert changed_since_v1(current) == ["src/pe_model/layer1/model.py"]
    del current["src/pe_model/layer2/model.py"]
    assert "src/pe_model/layer2/model.py" in changed_since_v1(current), "a deletion is a change"


def test_amendable_files_were_frozen_in_v1() -> None:
    frozen = {now(name) for name in v1_logic()}
    assert set(AMENDABLE) <= frozen, "an entry that was never frozen is a typo"
    assert all((ROOT / path).exists() for path in AMENDABLE)
