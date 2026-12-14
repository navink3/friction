# Frozen specification

Everything the data will later fill in, fixed before any real data is loaded. Generated from the configuration the code reads (`pe-model spec-doc`); the code and configuration are fingerprinted in `config/frozen.yaml`, and `pe-model fit` refuses to run if either has changed.

Frozen as **spec-frozen-v6** at 2026-12-14T16:00:59+00:00; specification hash `72e3a62a03b826ff`.

Library versions: numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, statsmodels 0.15.0, scikit-learn 1.9.1, linearmodels 7.1, numpyro 0.22.0, jax 0.12.1, lightgbm 4.7.0, shap 0.54.1, mapie 1.6.0, tensorflow 2.21.0, keras 3.15.1, pandera 0.36.0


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

## Features

(+) may only raise and (−) may only lower the output (monotone constraint or signed slope). Layer 2 numeric features are median-imputed with a missing flag, medians from the training rows; standardised features are winsorised at `layer2.winsorise_z`.

| Model | Features |
|---|---|
| Company multiples ladder | `growth` (+), `margin` (+), `log_revenue`, `y10` (−), `private`, plus sector dummies |
| Real-estate cap-rate ladder | `real_yield` (+), `occupancy` (−), `walt_years` (−), `indexed_lease_share` (−) |
| Required return (all Layer 2 models) | `age`, `remaining_life` (+), `log_size`, `dpi`, `tvpi`, `rvpi`, `borrowing_share`, `unfunded_share` (+), `transfer_consent`, `staleness_days` (+), `fv_log_sd` (+), `y10`, `hy` (+), `vix` (+), `drawdown_1y` (+), `listed_discount` (+), `regime_stress` (+), plus strategy dummies (buyout, growth, venture, private_credit, real_estate, infrastructure), inverse Mills ratio (hierarchical) and the listed indicator (pooling and network pre-training) |
| Layer 1 correction network | `is_buyout`, `is_growth`, `is_venture`, `is_private_credit`, `is_real_estate`, `is_infrastructure`, `tier`, `log_sd`, `staleness_quarters`, `market`, `catch_up`, `holdings`, `look_through_share`, `age_years`, `log_fund_size`, `strategy_index_1q`, `hy_change_1q` |
| Challenger: full company list (D-38) | the multiples ladder's features, plus `growth_accel`, `margin_trend`, `operating_leverage`, `leverage`, `interest_cover`, `cash_conversion`, `recurring_share`, `ebit_margin`, `rule_of_40`, `burn_rate`, `runway_months`, `burn_multiple`, `loss_making`, `market_beta`, `rate_beta`, `revenue_cyclicality`, a missing flag for each, and region dummies |
| Challenger: required return (D-41) | the required-return features, plus `concentration`, `manager_tvpi`, `marking_gap`, `log_stake_nav`, `financial_conditions`, `log_secondary_volume`, and a missing flag for each |
| Holding classifiers (D-33) | `log_mark_to_cost`, `ownership_share`, `age_years`, `growth`, `log_revenue`, `ebitda_margin`, `leverage`, `interest_cover`, `runway_months`, `hy`, `eq_1y`, sector and strategy dummies; the exit classifier adds `sponsor_exit_rate`, `exit_volume_1y` |

## Selection rules, cut-offs and circuit breakers (`config/cutoffs.yaml`)

```yaml
model_selection:
  layer2_learned_min_trades_per_strategy: 50
  layer2_boosted_min_trades: 2000
  layer2_network_min_trades: 2000
  layer1_correction_min_truth_events: 500
  layer1_correction_min_exits: 100
  multiples_network_min_company_periods: 10000
  particle_filter:
    jarque_bera_p_below: 0.01
    excess_kurtosis_above: 3.0
  stack_max_error_correlation: 0.7
beaten:
  diebold_mariano_p_below: 0.05
  min_relative_loss_reduction: 0.02
circuit_breakers:
  staleness_days:
    wide_band: 200
    halt: 365
  proxy_move_vol_units:
    wide_band: 2.5
    halt: 4.0
  band_width_vs_median:
    wide_band: 1.5
    halt: 3.0
  tier3_status: wide_band
  fallback_status: wide_band
  wound_up_requires_past_term: true
flow_signal:
  one_way_share_of_units: 0.05
reporting:
  data_tier_rule: largest_nav_share
  leakage_test_p_below: 0.05
  leakage_min_dates: 20
  leakage_horizons:
  - intraday
  - daily
  - weekly
  stress_periods:
  - - 2008-07-01
    - 2009-12-31
  - - 2020-01-01
    - 2020-06-30
  - - 2022-01-01
    - 2022-12-31
  network_ensemble_seeds: 5
  adaptive_conformal_step: 0.005
  conformal_min_group: 50
  rolling_window_quarters: 20
  test_holdout_quarters: 8
  validation_quarters: 8
```

## Acceptance thresholds and synthetic tolerances (`config/thresholds.yaml`)

```yaml
layer1:
  mae_vs_b2_max_ratio: 0.8
  signed_error_p_min: 0.05
  coverage_80:
  - 0.77
  - 0.83
  leakage_p_min: 0.05
  pinball_below_baseline: true
  realised_leakage_below_b2: true
scoring:
  min_truth_share_of_commitments: 0.02
synthetic:
  unsmoothing_vol_recovery_rel: 0.2
  solver_required_return_abs: 0.0025
  learned_required_return_mae_max: 0.01
  filter_tracking_mae_vs_b2_max_ratio: 0.8
  coverage_80:
  - 0.77
  - 0.83
```

## Validation scheme, leakage test and simulated venue (`config/backtest.yaml`)

```yaml
splits:
  test_quarters: 8
  validation_quarters: 8
  embargo_quarters: 1
  rolling_window_quarters: 20
leakage_features:
  market_1d:
    instrument_id: EQ-MKT
    field: total_return_index
    kind: return
    days: 1
  market_5d:
    instrument_id: EQ-MKT
    field: total_return_index
    kind: return
    days: 5
  market_1q:
    instrument_id: EQ-MKT
    field: total_return_index
    kind: return
    days: 63
  market_1m:
    instrument_id: EQ-MKT
    field: total_return_index
    kind: return
    days: 21
  strategy_1q:
    strategy_index: true
    kind: return
    days: 63
  hy_change_1q:
    instrument_id: SPRD-HY
    field: level
    kind: change
    days: 63
leakage_horizons:
  daily:
  - market_1d
  weekly:
  - market_5d
  quarterly:
  - market_1q
  - market_1m
  - strategy_1q
  - hy_change_1q
venue:
  seed: 20261129
  informed_loading: 0.5
  noise_sd: 0.02
```

## Baselines B0-B2 (`config/baselines.yaml`)

```yaml
strategy_index:
  buyout:
    instrument_id: EQ-MKT
    field: total_return_index
  growth:
    instrument_id: EQ-MKT
    field: total_return_index
  venture:
    instrument_id: IDX-VC
    field: total_return_index
  private_credit:
    instrument_id: IDX-LL
    field: total_return_index
  real_estate:
    instrument_id: IDX-REIT
    field: total_return_index
  infrastructure:
    instrument_id: IDX-INFRA
    field: total_return_index
rollforward:
  add:
  - capital_call
  subtract:
  - distribution
  accrue_fees_when_no_fee_flows: true
```

## Layer 1: unsmoothing, factor model, holdings, filter, priors (`config/layer1.yaml`)

```yaml
unsmoothing:
  kind: glm
  min_obs_per_strategy: 40
factors:
  market:
    instrument_id: EQ-MKT
    field: total_return_index
    kind: return
  size:
    instrument_id: FAC-SIZE
    field: total_return_index
    kind: return
  vc:
    instrument_id: IDX-VC
    field: total_return_index
    kind: return
  reit:
    instrument_id: IDX-REIT
    field: total_return_index
    kind: return
  infra:
    instrument_id: IDX-INFRA
    field: total_return_index
    kind: return
  loans:
    instrument_id: IDX-LL
    field: total_return_index
    kind: return
  hy_change:
    instrument_id: SPRD-HY
    field: level
    kind: change
  rate_change:
    instrument_id: RATE-UST10Y
    field: level
    kind: change
  real_change:
    instrument_id: RATE-REAL10Y
    field: level
    kind: change
strategy_factors:
  buyout:
    market:
    - 0
    - 1
    - 2
    size:
    - 0
    hy_change:
    - 0
  growth:
    market:
    - 0
    - 1
    - 2
    rate_change:
    - 0
  venture:
    vc:
    - 0
    - 1
    - 2
    - 3
    - 4
  private_credit:
    loans:
    - 0
    - 1
    hy_change:
    - 0
  real_estate:
    reit:
    - 0
    - 1
    - 2
    real_change:
    - 0
  infrastructure:
    infra:
    - 0
    - 1
    - 2
    real_change:
    - 0
factor_model:
  min_obs_per_fund: 12
  hac_maxlags: 2
  hierarchical:
    vintage_bucket_years: 5
    prior_beta_sd: 1.0
    prior_tau_sd: 0.5
    prior_sigma_sd: 0.2
    warmup: 500
    samples: 500
    chains: 1
    seed: 20261129
holdings:
  idio_vol:
    buyout: 0.25
    growth: 0.25
    venture: 0.5
    real_estate: 0.1
    infrastructure: 0.06
  default_ownership:
    buyout: 0.7
    growth: 0.7
    real_estate: 0.75
    venture: 0.12
  max_elasticity: 10.0
  mark_noise_sd: 0.03
  credit:
    spread_index: SPRD-HY
    ref_rate_offset: -0.01
    spread_uncertainty: 0.2
    base_log_var: 0.0004
    non_accrual_log_var: 0.04
    recovery:
      first_lien: 0.65
      unitranche: 0.55
      second_lien: 0.4
      mezzanine: 0.3
      subordinated: 0.25
      default: 0.5
  infrastructure:
    rate_series: RATE-UST10Y
    rate_uncertainty: 0.005
    idio_vol: 0.06
    fallback_premium: 0.05
  marking:
    shrinkage_pseudo_obs: 4
    min_exits_per_strategy: 5
  venture_haircut:
    prior: 1.0
    prior_weight: 5
waterfall_defaults:
  carry: 0.2
  hurdle: 0.08
  compounding: compound
  catch_up: 1.0
  carry_type: whole_fund
filter:
  nav_weights: factor_lags
  nav_obs_sd: 0.04
  initial_log_sd: 0.15
  default_quarterly_sigma: 0.08
  bottom_up_floor_sd: 0.05
  calibrate_noise: true
  particle:
    strategies:
    - venture
    n: 2000
    nu: 4.0
    seed: 20261129
  noise_grid:
    nav_obs_sd:
    - 0.01
    - 0.02
    - 0.04
    - 0.08
    - 0.16
    q_scale:
    - 0.25
    - 0.5
    - 1.0
    - 2.0
peer:
  vintage_windows:
  - 2
  - 4
  - 8
  min_cohort: 3
  age_tolerance_years: 0.5
independent:
  min_rows: 200
  reselect_every_fits: 4
  disagreement_weight: 0.5
  flag_log_gap: 0.5
correction:
  bound: 0.2
  l2: 0.001
  refit_every_fits: 4
```

## Layer 2: pacing, solver, fallback, required-return models, pricer (`config/layer2.yaml`)

```yaml
solver:
  bracket:
  - -0.5
  - 3.0
pacing:
  defaults:
    rc: 0.25
    rc_post: 0.05
    growth: 0.08
    life: 12.0
    bow: 2.5
    ip_years: 5.0
    min_quarters: 40
scenarios:
  growth_shift: 0.04
  life_shift: 2.0
fallback:
  gap:
    buyout: 0.0241
    growth: 0.0568
    venture: 0.0509
    private_credit: 0.0483
    real_estate: 0.0933
    infrastructure: 0.0213
  sigma:
    buyout: 0.03
    growth: 0.05
    venture: 0.06
    private_credit: 0.03
    real_estate: 0.05
    infrastructure: 0.03
  hy_calm: 0.035
  k_hy: 1.08
  ref_stress: 0.027
  lpe_calm_start: '2015-01-01'
  lpe_calm_end: '2019-12-31'
  lpe_ref_start: '2022-07-01'
  lpe_ref_end: '2022-12-31'
hierarchical:
  strategy_sd: 0.05
  vintage_sd: 0.02
  slope_sd: 0.02
  sigma_sd: 0.05
  nu: 4
  warmup: 500
  samples: 500
  seed: 20261129
pricer:
  draws: 4000
  seed: 20261129
selection:
  validation_share: 0.3
listed:
  pool: true
  duration_years: 5.0
winsorise_z: 5.0
```

## Fitting: routing, calibration truth, lock (`config/run.yaml`)

```yaml
routing: layer1_everywhere
selection_truth: unsmoothed_nav
lock: start_of_test_window
```

## Learned models, hyperparameter search, classifiers, challengers and evaluation (`config/ml.yaml`)

```yaml
ladder:
  folds: 5
  ridge_alphas:
    log10_from: -3
    log10_to: 3
    n: 13
  lasso_n_alphas: 30
  elastic_net:
    l1_ratio:
    - 0.2
    - 0.5
    - 0.8
    n_alphas: 30
  linear_max_iter: 20000
  tree:
    min_samples_leaf: 20
  bagging:
    n_estimators: 50
    min_samples_leaf: 10
  forest:
    n_estimators: 200
    min_samples_leaf: 5
  boosting:
    n_estimators: 400
    learning_rate: 0.05
  network:
    hidden:
    - 64
    - 32
    dropout: 0.1
    l1: 1.0e-05
    l2: 0.0001
    epochs: 200
    batch_size: 32
    patience: 20
  random_state: 0
search:
  outer_folds: 5
  inner_folds: 3
  grid_max: 60
  random_draws: 40
  seed: 0
  space:
    tree:
      min_samples_leaf:
      - 100
      - 50
      - 20
      - 10
      - 5
      max_depth:
      - 3
      - 5
      - 8
      - null
    bagging:
      n_estimators:
      - 25
      - 50
      - 100
      - 200
      min_samples_leaf:
      - 20
      - 10
      - 5
      - 2
      max_samples:
      - 0.5
      - 0.8
      - 1.0
    forest:
      n_estimators:
      - 100
      - 200
      - 500
      min_samples_leaf:
      - 20
      - 10
      - 5
      - 2
      - 1
      max_features:
      - 0.33
      - 0.5
      - 1.0
    boosting:
      n_estimators:
      - 100
      - 200
      - 400
      - 800
      learning_rate:
      - 0.01
      - 0.03
      - 0.05
      - 0.1
      num_leaves:
      - 7
      - 15
      - 31
      min_child_samples:
      - 50
      - 20
      - 10
      subsample:
      - 0.7
      - 1.0
      reg_lambda:
      - 10.0
      - 1.0
      - 0.0
    network:
      hidden:
      - - 32
      - - 64
        - 32
      - - 128
        - 64
        - 32
      dropout:
      - 0.3
      - 0.2
      - 0.1
      - 0.0
      l2:
      - 0.001
      - 0.0001
      - 1.0e-05
      batch_size:
      - 64
      - 32
      - 16
      loss:
      - mae
      - huber
  huber_delta: 1.0
classifiers:
  folds: 5
  horizon_quarters: 4
  min_positives: 20
  min_positive_groups: 20
  min_rows: 200
  group_rate_prior_rows: 10
  network_min_rows: 10000
  imbalance: class_weight
  smote_k_neighbors: 5
  calibration:
    isotonic_min_minority: 250
    inner_folds: 3
  logit_c: 1.0e6
  penalised_logit_cs: 20
  tree:
    min_samples_leaf: 20
  bagging:
    n_estimators: 50
    min_samples_leaf: 10
  forest:
    n_estimators: 200
    min_samples_leaf: 5
  boosting:
    n_estimators: 300
    learning_rate: 0.05
    num_leaves: 15
    min_child_samples: 20
  network:
    hidden:
    - 64
    - 32
    dropout: 0.1
    l1: 1.0e-05
    l2: 0.0001
    epochs: 200
    batch_size: 32
    patience: 20
    seeds: 5
  random_state: 0
benchmark:
  max_gap_quarters: 3
  folds: 5
  reselect_every_fits: 4
  min_rows: 200
replication:
  max_age_years: 15
  min_funds: 8
  min_horizon_years: 10
  curve:
  - RATE-UST10Y
sensitivity:
  required_returns:
  - 0.06
  - 0.08
  - 0.1
  - 0.12
  - 0.14
  - 0.16
  - 0.18
  - 0.2
  - 0.22
  - 0.24
  life_shifts_years:
  - -2
  - -1
  - 0
  - 1
  - 2
evaluation:
  test_alpha: 0.05
  within:
  - 0.05
  - 0.1
  - 0.2
  calibration_bins: 10
  stationarity_min_obs: 20
  vif_high: 10.0
  direction_flat: 0.01
  band_coverage: 0.8
  overfit_gap: 0.25
  shap_max_rows: 2000
  shap_kernel_background: 100
features:
  market_instrument: EQ-MKT
  rate_instrument: RATE-UST10Y
  change_periods: 4
  operating_leverage_cap: 10.0
  runway_cap_months: 120
  burn_multiple_cap: 10.0
  beta_quarters: 12
  beta_min_quarters: 8
  beta_clip:
  - -1.0
  - 5.0
  rate_beta_clip:
  - -50.0
  - 50.0
  cyclicality_clip:
  - -5.0
  - 5.0
  full_exit_share: 0.99
  marking_gap_days: 180
  marking_gap_prior_exits: 4
challengers:
  levels:
    multiples:
    - log_revenue
    - y10
    cap_rate:
    - real_yield
    - walt_years
  quantile_max_quantiles: 1000
  ebitda_min_rows: 200
  layer2_min_trades: 40
```

## Scoring kept records after the model is live: review levels (D-46) (`config/monitor.yaml`)

```yaml
matching:
  max_gap_days: 7
recent_quarters: 8
triggers:
  p_below: 0.05
  bias_min_dates: 20
outside:
  answer_rate_min: 0.99
  disagreement_min_events: 10
```

## Decisions, assumptions and findings

Every design decision, with its reason, is in `logs/decisions.md`; every assumption and prior in `logs/assumptions.md`; synthetic results that shaped a choice in `logs/findings.md`.
