"""Which candidate values each strategy: the frozen rules, applied on validation events.

Per strategy, in order:

1. **Layer 1 or a baseline** (`ml_rules.layer1_kept`, amended by D-26): Layer 1 stays if
   it beats B2, or ties B2 on error with lower realised leakage. Otherwise the strategy runs
   on B2 if B2 beats B1 by the `beaten` rule, else on B1 (a component stays only if it beats
   the simpler one).
2. **Particle filter** (`cutoffs.model_selection.particle_filter`): a Layer 1 strategy that
   is configured for it, fails the Gaussian check on the Kalman filter's innovations, and
   whose particle filter beats the Kalman filter on validation, runs on the particle filter.
3. **Correction network** (`ml_rules.network_kept`, D-07): one decision pooled across
   strategies. It applies to strategies on the Kalman filter; it was trained on that
   filter's estimates, so it is not put on top of the particle filter.

Funds a strategy's route cannot value (B1 and B2 need a reported NAV) use Layer 1, which
values them from their cohort (Tier 3). Every comparison is logged with its numbers.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from friction import config
from friction.backtest.ml_rules import layer1_kept, network_kept
from friction.layer1.particle import gaussian_check, needs_particles
from friction.ml.ladder import beats
from friction.run.components import CORRECTED, KALMAN, PARTICLE


@dataclass
class Selection:
    routes: dict[str, str]  # strategy -> layer1 | layer1-particle | B2 | B1
    correction: bool
    log: list[dict[str, Any]] = field(default_factory=list)

    def route(self, strategy: str) -> str:
        return self.routes.get(strategy, KALMAN)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2, default=str))

    @classmethod
    def load(cls, path: Path) -> Selection:
        d = json.loads(path.read_text())
        return cls(d["routes"], bool(d["correction"]), d.get("log", []))


def _beats_on(a: Any, b: Any, segment: str, strategy: str) -> tuple[bool, int]:
    keys = ["fund_id", "as_of"]
    m = a[[*keys, "rel_err", "strategy", "segment"]].merge(
        b[[*keys, "rel_err"]], on=keys, suffixes=("", "_b")
    )
    m = m[(m["segment"] == segment) & (m["strategy"] == strategy)].dropna(
        subset=["rel_err", "rel_err_b"]
    )
    if m.empty:
        return False, 0
    return bool(beats(np.abs(m["rel_err"].to_numpy()), np.abs(m["rel_err_b"].to_numpy()))), len(m)


def select(
    scores: dict[str, dict[str, Any]],
    strategies: list[str],
    innovations: dict[str, list[float]],
    segment: str = "validation",
) -> Selection:
    """`scores[model]["scored"]` for each candidate (run.scoring.score)."""
    cut = config.load("cutoffs")["model_selection"]["particle_filter"]
    configured = set(config.load("layer1")["filter"]["particle"]["strategies"])
    routes: dict[str, str] = {}
    log: list[dict[str, Any]] = []
    s = {k: v["scored"] for k, v in scores.items()}
    for strategy in strategies:
        kept = layer1_kept(s[KALMAN], s["B2"], segment, strategy)
        log.append({"strategy": strategy, "rule": "layer1 vs B2 (D-26)", **kept})
        if kept["kept"]:
            route = KALMAN
            if strategy in configured:
                jb, kurt = gaussian_check(innovations.get(strategy, []))
                fails = needs_particles(
                    innovations.get(strategy, []),
                    cut["jarque_bera_p_below"],
                    cut["excess_kurtosis_above"],
                )
                better, n = _beats_on(s[PARTICLE], s[KALMAN], segment, strategy)
                log.append(
                    {
                        "strategy": strategy,
                        "rule": "particle vs Kalman",
                        "jarque_bera_p": jb,
                        "excess_kurtosis": kurt,
                        "gaussian_check_fails": fails,
                        "beats_kalman": better,
                        "n": n,
                    }
                )
                if fails and better:
                    route = PARTICLE
        else:
            better, n = _beats_on(s["B2"], s["B1"], segment, strategy)
            log.append({"strategy": strategy, "rule": "B2 vs B1", "beats": better, "n": n})
            route = "B2" if better else "B1"
        routes[strategy] = route
    net = network_kept(scores, CORRECTED, KALMAN, segment)
    log.append({"strategy": "all", "rule": "correction network (D-07)", **net})
    return Selection(routes, bool(net["kept"]), log)
