"""Render docs/spec/frozen-spec.md: every choice the data will later fill in, taken from the
configuration files the code actually reads."""

from __future__ import annotations

from typing import Any

import yaml

from pe_model import config
from pe_model.freeze import FROZEN

SECTIONS = [
    ("cutoffs", "Selection rules, cut-offs and circuit breakers"),
    ("thresholds", "Acceptance thresholds and synthetic tolerances"),
    ("backtest", "Validation scheme, leakage test and simulated venue"),
    ("baselines", "Baselines B0-B2"),
    ("layer1", "Layer 1: unsmoothing, factor model, holdings, filter, priors"),
    ("layer2", "Layer 2: pacing, solver, fallback, required-return models, pricer"),
    ("run", "Fitting: routing, calibration truth, lock"),
    (
        "ml",
        "Learned models, hyperparameter search, classifiers, challengers and evaluation",
    ),
    ("monitor", "Scoring kept records after the model is live: review levels (D-46)"),
]

ESTIMATION = """
## What is estimated, how, and how the choice is made

| Component | Parameters estimated | Method | Search and stopping | Kept if |
|---|---|---|---|---|
| Unsmoothing | GLM weights θ per strategy (Geltner φ fallback) | Pooled autocorrelations, simplex least squares | Four Nelder-Mead starts | Invertible; else Geltner |
| NAV reading in the filter | Smoothing weights per strategy | Reported returns on the strategy factor at lags 0-2 | Closed form (OLS) | Sum of lag betas > 0.2; else unsmoothing weights |
| Factor model | Fund alphas, betas, residual vol | Dimson OLS with HAC, per fund, falling back to the strategy's pooled fit | Closed form; a strategy is fitted only with enough distinct quarters and a full-rank design | Dimson is the estimator. Panel FE and hierarchical NumPyro are built and tested as benchmarks and reported beside it; neither is selected automatically (F-06: no variant helped on synthetic data) |
| Filter noise | NAV noise and shock scale per strategy | Maximum likelihood over the grid in `layer1.filter.noise_grid` | Full grid | — |
| Particle filter | None beyond the Kalman model's; Student-t ν fixed | Bootstrap filter, fixed seed | — | Strategy fails the Gaussian check **and** beats Kalman on validation |
| Holdings | Manager marking effects; venture haircut | Exit proceeds over marked-forward values, shrunk to strategy means | Closed form | — |
| Multiples and cap-rate ladders | Rungs 1-8, settings in `ml.ladder` (D-32) | Entity-grouped k-fold CV (`ml.ladder.folds`) | Rung chosen on first fit and every `reselect_every_fits` fits | Beats the current rung by the `beaten` rule |
| Hyperparameter search (D-32) | Tree, bagging, forest, boosting and network settings | Nested entity-grouped k-fold (`ml.search`); full grid up to `grid_max` settings, else seeded random draws | Simplest setting within one standard error of the best; run once, at the lock | Reported beside the frozen setting; eligible only if it beats it on validation by the `beaten` rule; adopted only by a logged decision (D-35) |
| Classifiers (D-33) | Write-off, exit, non-accrual, down-round and fund-trade probabilities | Base rate, logit, penalised logit, tree, bagging, forest, boosting, network (`ml.classifiers`); class weights or SMOTE inside training folds; isotonic or Platt calibration | Climbed on Brier loss by the `beaten` rule on grouped out-of-fold predictions | Reported only, never used in a valuation; eligible if it beats its benchmark on validation (D-35) |
| Fund-level benchmark (D-34) | Fund return since the last NAV | The multiples ladder on NAV pairs, grouped by manager (`ml.benchmark`) | Rung re-chosen every `reselect_every_fits` fits | Never adopted: a benchmark only (F-25) |
| SHAP values (D-36) | Per-prediction feature contributions of a chosen tree or network rung | Tree SHAP (exact); kernel SHAP for the network | — | Reported in the model evaluation; the record's `shap` field stays empty |
| Company feature and target challengers (D-38, D-39) | The multiples ladder on the full company feature list; a log EV/EBITDA ladder on profitable company-periods | The frozen ladder's rungs, missing values filled with training-fold medians (`ml.features`, `ml.challengers`) | Climbed by the `beaten` rule on the same grouped folds as the frozen design | Reported; eligible only if it beats the frozen design on validation (D-37) |
| Scaling and loss challengers (D-40) | Ridge, lasso, elastic-net and network rungs with level features quantile-transformed; Huber loss for the network | Quantile transform fitted inside each fold (`ml.challengers.levels`); Huber loss as a value of `ml.search.space.network.loss` | The same folds; the search of D-32 for the loss | Reported; eligible only if it beats the frozen rung on validation |
| Required-return feature challenger (D-41) | The ridge baseline, and the boosted model above its trade gate, with six further features | Time split of known trades, as for Layer 2 | — | Reported; eligible only if it beats the same model on the frozen features |
| Replicating portfolio of listed strips (D-42) | Bond-strip and gain-strip exposures and the call pattern, per strategy and age-year | Non-negative least squares on distributions per unit of commitment, pooled across strategies below `ml.replication.min_funds` | Closed form | Never adopted: an independent cross-check |
| Sensitivity surfaces and plots (D-43) | None | The frozen pacing model and price equation over the grid in `ml.sensitivity`; figures drawn from the finished evaluation | — | Reported |
| Correction network (D-07) | Bounded log correction to the filter | Keras ensemble (`network_ensemble_seeds`), MAE, L2 toward zero, early stopping (patience 30); target: next NAV unsmoothed and adjusted by the exit-estimated manager effect | Retrained every `layer1.correction.refit_every_fits` fits on its own logged out-of-sample estimates | Training pairs and exits ≥ cut-offs **and** beats the filter on validation, pooled across strategies, **and** the leakage test on its errors passes (`ml_rules.network_kept`) |
| Pacing | RC, RC after the investment period, growth, life, bow, market loading | Means of call rates; arithmetic growth; least squares for the distribution curve | Bounded least squares | — |
| Required return | Strategy and vintage effects, signed slopes, Heckman λ, listed effect | Hierarchical NumPyro (incumbent); listed pooling; boosted and network challengers (network pre-trained on listed vehicles); ridge reported as a baseline | NUTS as in `layer2.hierarchical`; time split of known trades, `layer2.selection.validation_share` | Pooling, then each challenger above its trade cut-off, replaces the incumbent only if it beats it; a strategy with ≥ 50 trades uses the winner only if it beats the fallback on that strategy's validation trades (`Layer2._select`) |
| How each strategy is valued (D-30; D-26) | — | Fixed: `run.routing` | — | `layer1_everywhere` (frozen): every strategy on the return-index Kalman filter, no correction network, no particle filter, baselines reported beside it; on real data the per-strategy rules can only be scored against a proxy truth (F-20, F-25) and are logged for information only. Under `rules`: Layer 1 if it beats B2, **or** B2 does not beat it and its realised leakage is lower; otherwise B2 if it beats B1, else B1 (`run.selection`) |
| Bands | Conformal quantiles per strategy-and-tier group, volatility-scaled | Conformalised quantile regression with adaptive α; a strategy on B1 or B2 takes Layer 1's band re-centred on the baseline's point, then calibrated (D-27); calibrated against `run.selection_truth` (D-28) | Step γ in `cutoffs.reporting` | Coverage checked by strategy, tier and stress; the calibrated band is the one emitted (`run.assembled`) |

The selection metric is mean absolute error (absolute log error for multiples and required
returns); "beaten" means a one-sided Diebold-Mariano test below the p cut-off **and** a
minimum relative loss reduction, both in `cutoffs.beaten`. Every specification tried on
validation data is appended to `logs/spec_trials.jsonl`.
"""


def features() -> list[str]:
    """Feature lists, read from the constants the models use."""
    from pe_model.evaluate.features import COMPANY_EXTRA, STAKE_EXTRA
    from pe_model.evaluate.tasks import EXIT_PROSPECTS, HOLDING_NUMERIC
    from pe_model.layer1.corrected import FEATURES as CORRECTION
    from pe_model.layer1.holdings.independent import RE_FEATURES, RE_MONOTONE
    from pe_model.layer1.multiples import BASE_FEATURES, MONOTONE
    from pe_model.layer2.features import NUMERIC, SIGNS, STRATEGIES

    def signed(cols: list[str], signs: dict[str, int]) -> str:
        mark = {1: " (+)", -1: " (−)", 0: ""}
        return ", ".join(f"`{c}`{mark[signs.get(c, 0)]}" for c in cols)

    return [
        "## Features",
        "",
        "(+) may only raise and (−) may only lower the output (monotone constraint or signed "
        "slope). Layer 2 numeric features are median-imputed with a missing flag, medians from "
        "the training rows; standardised features are winsorised at `layer2.winsorise_z`.",
        "",
        "| Model | Features |",
        "|---|---|",
        f"| Company multiples ladder | {signed(BASE_FEATURES, MONOTONE)}, plus sector dummies |",
        f"| Real-estate cap-rate ladder | {signed(RE_FEATURES, RE_MONOTONE)} |",
        f"| Required return (all Layer 2 models) | {signed(NUMERIC, SIGNS)}, plus strategy "
        f"dummies ({', '.join(STRATEGIES)}), inverse Mills ratio (hierarchical) and the listed "
        "indicator (pooling and network pre-training) |",
        f"| Layer 1 correction network | {signed(CORRECTION, {})} |",
        f"| Challenger: full company list (D-38) | the multiples ladder's features, plus "
        f"{signed(COMPANY_EXTRA, {})}, a missing flag for each, and region dummies |",
        f"| Challenger: required return (D-41) | the required-return features, plus "
        f"{signed(STAKE_EXTRA, {})}, and a missing flag for each |",
        f"| Holding classifiers (D-33) | {signed(HOLDING_NUMERIC, {})}, sector and strategy "
        f"dummies; the exit classifier adds {signed(EXIT_PROSPECTS, {})} |",
        "",
    ]


def render() -> str:
    frozen: dict[str, Any] = yaml.safe_load(FROZEN.read_text()) if FROZEN.exists() else {}
    lines = [
        "# Frozen specification",
        "",
        "Everything the data will later fill in, fixed before any "
        "real data is loaded. Generated from the configuration the code reads "
        "(`pe-model spec-doc`); the code and configuration are fingerprinted in "
        "`config/frozen.yaml`, and `pe-model fit` refuses to run if either has changed.",
        "",
    ]
    if frozen:
        lines += [
            f"Frozen as **{frozen['label']}** at {frozen['frozen_at']}; "
            f"specification hash `{frozen['spec_hash'][:16]}`.",
            "",
            "Library versions: " + ", ".join(f"{k} {v}" for k, v in frozen["libraries"].items()),
            "",
        ]
    else:
        lines += ["**Not yet frozen.**", ""]
    lines.append(ESTIMATION)
    lines += features()
    for name, title in SECTIONS:
        lines += [
            f"## {title} (`config/{name}.yaml`)",
            "",
            "```yaml",
            yaml.safe_dump(config.load(name), sort_keys=False).rstrip(),
            "```",
            "",
        ]
    lines += [
        "## Decisions, assumptions and findings",
        "",
        "Every design decision, with its reason, is in `logs/decisions.md`; "
        "every assumption and prior in `logs/assumptions.md`; synthetic results that "
        "shaped a choice in `logs/findings.md`.",
        "",
    ]
    return "\n".join(lines)
