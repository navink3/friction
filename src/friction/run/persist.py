"""Saving fitted models (the walk-forward's components) with the standard library.

Frozen code builds some functions inside other functions: the boosting rung's loss
(`ml.boosting.pinball_objective`) is a closure, which `pickle` cannot save. The first
large-profile rehearsal lost a 12-hour walk-forward to it (F-23). This pickler saves such a
function as the call that rebuilds it (its factory and the values it closed over), so the
file loads with plain `pickle.load`. A local function not in `FACTORIES` fails at once, by
name, rather than after a long run.
"""

from __future__ import annotations

import io
import pickle
from collections.abc import Callable
from pathlib import Path
from typing import Any

from friction.ml.boosting import pinball_objective

# qualified name of the inner function -> (factory, names of the closed-over values, in
# the factory's argument order)
FACTORIES: dict[str, tuple[Callable[..., Any], list[str]]] = {
    "friction.ml.boosting.pinball_objective.<locals>.objective": (pinball_objective, ["alpha"]),
}


class _Pickler(pickle.Pickler):
    def reducer_override(self, obj: Any) -> Any:
        qualname = getattr(obj, "__qualname__", "")
        if callable(obj) and "<locals>" in qualname and hasattr(obj, "__closure__"):
            key = f"{obj.__module__}.{qualname}"
            if key not in FACTORIES:
                raise pickle.PicklingError(f"cannot save the local function {key}")
            factory, names = FACTORIES[key]
            cells = dict(
                zip(
                    obj.__code__.co_freevars,
                    (c.cell_contents for c in obj.__closure__ or ()),
                    strict=True,
                )
            )
            return factory, tuple(cells[n] for n in names)
        return NotImplemented


def dumps(obj: Any) -> bytes:
    buf = io.BytesIO()
    _Pickler(buf, protocol=pickle.HIGHEST_PROTOCOL).dump(obj)
    return buf.getvalue()


def dump(obj: Any, path: Path) -> None:
    """Write atomically: a failed save never leaves a truncated file behind."""
    data = dumps(obj)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def load(path: Path) -> Any:
    with path.open("rb") as f:
        return pickle.load(f)
