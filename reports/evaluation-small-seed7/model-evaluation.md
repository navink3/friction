# Model evaluation (validation window)

Scored window: **validation**. Known at 2023-04-01 00:00:00+00:00; lock 2023-04-01 00:00:00+00:00. Truth: unsmoothed_nav.

## Challengers eligible for adoption (D-35)

Each beat the frozen choice by the frozen rule. Adopting one is a separate step: a logged decision, a re-freeze and a fresh fit, before the test window is opened.

| kind | name | what |
|---|---|---|
| feature list | multiples | the full company feature list (ols rung) |

## What could not be tested

| part | why |
|---|---|
| classifiers/non_accrual | 20 positive cases from 7 groups in 590 training rows; needs 20 cases from 20 groups and 200 rows |
| classifiers/down_round | 21 positive cases from 11 groups in 52 training rows; needs 20 cases from 20 groups and 200 rows |
| classifiers/fund_trades | 85 positive cases from 10 groups in 602 training rows; needs 20 cases from 20 groups and 200 rows |

## 1. The emitted fund model

### In sample against out of sample

In sample: the filter fitted once at the lock and replayed over the events it learned from. Out of sample: the walk-forward, refitted each quarter on what was known then. Mean absolute relative error.

| truth | window | n | in sample | out of sample | gap | overfit |
|---|---|---|---|---|---|---|
| reported_nav | train | 582 | 0.057 | 0.069 | 0.012 | no |
| reported_nav | validation | 100 | 0.050 | 0.061 | 0.011 | no |
| unsmoothed_nav | train | 582 | 0.060 | 0.078 | 0.017 | no |
| unsmoothed_nav | validation | 100 | 0.057 | 0.066 | 0.009 | no |
| unsmoothed_nav_manager | train | 582 | 0.059 | 0.078 | 0.019 | no |
| unsmoothed_nav_manager | validation | 100 | 0.052 | 0.060 | 0.009 | no |

### Confusion matrices (validation window)

**Direction since the last report** (against B1, the mechanical roll-forward; a move within ±1% is flat):

| model | n | accuracy | balanced accuracy | macro F1 | kappa |
|---|---|---|---|---|---|
| emitted model | 98 | 0.704 | 0.652 | 0.635 | 0.507 |
| B2 | 98 | 0.612 | 0.609 | 0.561 | 0.400 |
| B1 | 98 | 0.102 | 0.333 | 0.185 | 0.000 |

emitted model:

| actual \ called | down | flat | up |
|---|---|---|---|
| **down** | 30 | 5 | 9 |
| **flat** | 3 | 5 | 2 |
| **up** | 6 | 4 | 34 |

B2:

| actual \ called | down | flat | up |
|---|---|---|---|
| **down** | 27 | 10 | 7 |
| **flat** | 3 | 6 | 1 |
| **up** | 6 | 11 | 27 |

B1:

| actual \ called | down | flat | up |
|---|---|---|---|
| **down** | 0 | 44 | 0 |
| **flat** | 0 | 10 | 0 |
| **up** | 0 | 44 | 0 |

**Band**: where the truth fell against the 80% band (10% expected each side).

| n | below | inside | above | Kupiec p | Christoffersen p |
|---|---|---|---|---|---|
| 100 | 10.0% | 79.0% | 11.0% | 0.804 | 0.110 |

| by | group | n | below | inside | above | Kupiec p |
|---|---|---|---|---|---|---|
| strategy | buyout | 51 | 9.8% | 82.4% | 7.8% | 0.670 |
| strategy | growth | 1 | 100.0% | 0.0% | 0.0% | 0.073 |
| strategy | infrastructure | 17 | 17.6% | 64.7% | 17.6% | 0.143 |
| strategy | private_credit | 14 | 0.0% | 100.0% | 0.0% | 0.012 |
| strategy | real_estate | 17 | 5.9% | 70.6% | 23.5% | 0.356 |
| tier | 1 | 34 | 5.9% | 82.4% | 11.8% | 0.728 |
| tier | 2 | 64 | 12.5% | 76.6% | 10.9% | 0.500 |
| tier | 3 | 2 | 0.0% | 100.0% | 0.0% | 0.345 |
| period | calm | 47 | 10.6% | 80.9% | 8.5% | 0.883 |
| period | stress 2022 | 53 | 9.4% | 77.4% | 13.2% | 0.636 |

**Flags**: the circuit-breaker status against whether the truth missed the band.

| status | inside | miss |
|---|---|---|
| tradeable | 64 | 17 |
| wide_band | 15 | 4 |
| halt | 0 | 0 |

| status | n | mean abs error | miss rate |
|---|---|---|---|
| tradeable | 81 | 0.058 | 21.0% |
| wide_band | 19 | 0.097 | 21.1% |
| halt | 0 | - | - |

A flag as a detector of misses: precision 0.211, recall 0.190, balanced accuracy 0.500.

**Regime**: stressed probability against the configured stress periods, 7 quarter ends; ROC-AUC 1.000, accuracy 0.571.

| actual \ called | calm | stressed |
|---|---|---|
| **calm** | 3 | 0 |
| **stressed** | 3 | 1 |

## 2. Fund-level benchmarks (D-34, D-42)

### The fund ladder

The model ladder on reported NAVs alone, predicting each fund's return since its last NAV. A benchmark only: never adopted (its target is the smoothed reported NAV, F-25).

| model | n | MAE | median abs | mean signed | within 10% |
|---|---|---|---|---|---|
| fund ladder | 98 | 0.075 | 0.043 | 0.035 | 72.4% |
| emitted model | 98 | 0.066 | 0.044 | 8.7e-04 | 77.6% |
| B2 | 98 | 0.062 | 0.044 | 0.007 | 79.6% |

Fund ladder against emitted model: Diebold-Mariano p 0.828, relative gain -13.1%, beats by the frozen rule: no.
Fund ladder against B2: Diebold-Mariano p 0.986, relative gain -20.2%, beats by the frozen rule: no.

### The replicating portfolio of listed strips

Each fund valued as the listed claims that match its remaining cash flows: bond strips priced on the government curve and gain strips priced at the strategy index. It reads no reported NAV and no mark, so it is an independent cross-check; it is never adopted and feeds no valuation.

Valued 88 of 101 events (a fund older than its strategy's horizon has no strips left to price).

| model | n | MAE | median abs | mean signed | within 10% |
|---|---|---|---|---|---|
| replication | 88 | 0.487 | 0.351 | -0.016 | 11.4% |
| emitted model | 88 | 0.070 | 0.049 | 4.7e-04 | 75.0% |
| B2 | 88 | 0.064 | 0.045 | 0.012 | 78.4% |

Replication against emitted model: Diebold-Mariano p 1.000, relative gain -597.8%, beats by the frozen rule: no.
Replication against B2: Diebold-Mariano p 1.000, relative gain -660.6%, beats by the frozen rule: no.

Strip exposures per unit of commitment, summed over the fund's life to the horizon (years estimated from the strategy's own funds; the rest are pooled):

| strategy | horizon, years | own years | bond strips | gain strips | calls |
|---|---|---|---|---|---|
| buyout | 14 | 5 | 0.439 | 0.595 | 0.693 |
| growth | 14 | 0 | 0.509 | 0.529 | 0.716 |
| infrastructure | 14 | 0 | 0.509 | 0.529 | 0.716 |
| private_credit | 14 | 0 | 0.509 | 0.529 | 0.716 |
| real_estate | 14 | 0 | 0.509 | 0.529 | 0.716 |
| venture | 14 | 0 | 0.509 | 0.529 | 0.716 |

## 3. Factor model (Dimson regressions)

| strategy | n | in-sample MAE | validation MAE | R² | overfit | unit root (ADF and KPSS) | Jarque-Bera p | Ljung-Box p | Breusch-Pagan p | max VIF |
|---|---|---|---|---|---|---|---|---|---|---|
| buyout | 138 | 0.064 | 0.088 | 0.693 | yes | none | 1.2e-23 | 0.315 | 0.276 | 3.226 |
| growth | 80 | 0.095 | 0.183 | 0.287 | yes | rate_change | 2.0e-06 | 0.275 | 0.906 | 1.174 |
| infrastructure | 133 | 0.023 | 0.028 | 0.300 | no | none | 1.8e-127 | 0.819 | 0.409 | 1.077 |
| private_credit | 63 | 0.012 | 0.010 | 0.505 | no | none | 0.089 | 0.586 | 0.140 | 72.892 |
| real_estate | 118 | 0.042 | 0.072 | 0.876 | yes | none | 0.000 | 0.555 | 0.866 | 1.034 |
| venture | 39 | 0.103 | - | 0.185 | - | none | 6.5e-31 | 0.807 | 0.860 | 1.093 |

## 4. Company models (the model ladder)

### multiples

715 training rows, 87 validation rows.

| rung | in sample | k-fold | k-fold sd | validation | gap | overfit |
|---|---|---|---|---|---|---|
| median_rule | 0.287 | 0.379 | 0.128 | 0.325 | 0.092 | no |
| ols | 0.267 | 0.341 | 0.123 | 0.286 | 0.074 | no |
| ridge | 0.267 | 0.342 | 0.122 | 0.286 | 0.075 | no |
| lasso | 0.279 | 0.356 | 0.119 | 0.301 | 0.076 | no |
| elastic_net | 0.280 | 0.360 | 0.112 | 0.301 | 0.080 | no |
| tree | 0.181 | 0.405 | 0.101 | 0.287 | 0.224 | yes |
| bagging | 0.161 | 0.360 | 0.104 | 0.302 | 0.199 | yes |
| forest | 0.123 | 0.338 | 0.073 | 0.285 | 0.214 | yes |
| boosting | 0.125 | 0.359 | 0.052 | 0.292 | 0.233 | yes |

**Hyperparameter search** (nested k-fold; one-standard-error rule):

| rung | search | frozen | tuned | nested MAE frozen | nested MAE tuned | validation frozen | validation tuned | eligible |
|---|---|---|---|---|---|---|---|---|
| tree | grid (20 of 20) | min_samples_leaf 20, max_depth None | min_samples_leaf 100, max_depth 3 | 0.405 | 0.376 | 0.287 | 0.322 | no |
| bagging | grid (48 of 48) | n_estimators 50, min_samples_leaf 10, max_samples 1.0 | n_estimators 25, min_samples_leaf 20, max_samples 0.5 | 0.360 | 0.369 | 0.302 | 0.312 | no |
| forest | grid (45 of 45) | n_estimators 200, min_samples_leaf 5, max_features 1.0 | n_estimators 100, min_samples_leaf 10, max_features 0.33 | 0.338 | 0.368 | 0.285 | 0.272 | no |
| boosting | random (40 of 864) | n_estimators 400, learning_rate 0.05, num_leaves 15, min_child_samples 20, subsample 1.0, reg_lambda 0.0 | n_estimators 100, learning_rate 0.01, num_leaves 15, min_child_samples 50, subsample 0.7, reg_lambda 10.0 | 0.359 | 0.409 | 0.292 | 0.342 | no |

SHAP: the chosen rung is ols, not a tree or network rung.

**Challengers to the frozen design** (D-38 to D-40), mean absolute error:

The frozen design's ladder chose the ols rung. Each challenger is scored on the same rows as the frozen design; one is eligible only if it beats it on validation by the frozen rule.

| challenger | k-fold frozen | k-fold challenger | validation frozen | validation challenger | validation rows | eligible |
|---|---|---|---|---|---|---|
| full company feature list (ols rung) | 0.341 | 0.238 | 0.286 | 0.126 | 87 | yes |
| EV/EBITDA, profitable rows (tree rung) | 0.339 | 0.393 | 0.286 | 0.295 | 87 | no |
| ridge, levels quantile-transformed | 0.342 | 0.360 | 0.286 | 0.290 | 87 | no |
| lasso, levels quantile-transformed | 0.356 | 0.365 | 0.301 | 0.310 | 87 | no |
| elastic_net, levels quantile-transformed | 0.360 | 0.366 | 0.301 | 0.311 | 87 | no |

## 5. Layer 2 required-return models

52 earlier and 22 later trades.

| model | in sample MAE | later trades MAE | gap | overfit |
|---|---|---|---|---|
| fallback | 0.071 | 0.042 | -0.030 | no |
| hierarchical | 0.039 | 0.074 | 0.035 | yes |
| hierarchical_pooled | 0.045 | 0.058 | 0.013 | no |

**Challenger: further required-return features** (D-41)

The same model on the frozen features and with the further features added, fitted on the earlier trades and scored on the later ones.

| model | later trades, frozen | later trades, challenger | trades | eligible |
|---|---|---|---|---|
| ridge | 0.068 | 0.071 | 22 | no |

Share of training trades on which each added feature is present: concentration 59.6%, manager_tvpi 46.2%, marking_gap 86.5%, log_stake_nav 100.0%, financial_conditions 0.0%, log_secondary_volume 100.0%.

## 6. Classifiers (D-33)

Rungs climb simplest first; one replaces the current choice only if it beats it on Brier loss by the frozen rule. A probability above the training base rate is called positive. Probabilities are reported, never used in a valuation.

### write_off

Holding written off within 4 quarters of a mark. Training 2,632 rows (73 positive, from 22 groups); validation 223 rows (3 positive).

| rung | k-fold AUC | k-fold Brier skill | k-fold bal. acc. | validation AUC | validation Brier skill | validation bal. acc. | overfit |
|---|---|---|---|---|---|---|---|
| benchmark | 0.498 | 0.004 | 0.506 | 0.525 | -0.019 | 0.491 | no |
| base_rate | 0.404 | -0.002 | 0.500 | 0.500 | -0.015 | 0.500 | no |
| logit | 0.672 | 0.002 | 0.692 | 0.748 | -0.019 | 0.686 | no |
| penalised_logit | 0.655 | 0.002 | 0.654 | 0.711 | -0.017 | 0.684 | no |
| tree | 0.637 | 0.001 | 0.643 | 0.830 | 0.123 | 0.822 | no |
| bagging | 0.789 | 0.028 | 0.731 | 0.795 | 0.151 | 0.717 | no |
| forest | 0.843 | -0.042 | 0.801 | 0.825 | 0.212 | 0.811 | yes |
| boosting | 0.722 | 0.055 | 0.677 | 0.851 | 0.411 | 0.679 | yes |

Chosen: **bagging**. Its validation confusion matrix:

| actual \ called | negative | positive |
|---|---|---|
| **negative** | 169 | 51 |
| **positive** | 1 | 2 |

Against the benchmark (structural) on validation: Diebold-Mariano p 0.075, Brier gain 16.7%. Eligible (D-35): no.

### exit

Holding sold (any exit but a write-off) within one quarter of a mark. Training 2,632 rows (101 positive, from 93 groups); validation 396 rows (13 positive).

| rung | k-fold AUC | k-fold Brier skill | k-fold bal. acc. | validation AUC | validation Brier skill | validation bal. acc. | overfit |
|---|---|---|---|---|---|---|---|
| benchmark | 0.471 | -3.2e-04 | 0.500 | 0.500 | -9.7e-04 | 0.500 | no |
| base_rate | 0.471 | -3.2e-04 | 0.500 | 0.500 | -9.7e-04 | 0.500 | no |
| logit | 0.778 | 0.031 | 0.708 | 0.719 | 0.025 | 0.636 | no |
| penalised_logit | 0.767 | 0.039 | 0.686 | 0.691 | 0.026 | 0.606 | no |
| tree | 0.633 | 0.023 | 0.645 | 0.349 | -0.063 | 0.336 | no |
| bagging | 0.765 | 0.049 | 0.674 | 0.503 | -0.012 | 0.530 | no |
| forest | 0.781 | 0.072 | 0.678 | 0.428 | -0.026 | 0.465 | yes |
| boosting | 0.762 | 0.072 | 0.677 | 0.504 | -0.040 | 0.494 | yes |

Chosen: **forest**. Its validation confusion matrix:

| actual \ called | negative | positive |
|---|---|---|
| **negative** | 238 | 145 |
| **positive** | 9 | 4 |

Against the benchmark (base_rate) on validation: Diebold-Mariano p 0.922, Brier gain -2.5%. Eligible (D-35): no.

### non_accrual

Not testable: 20 positive cases from 7 groups in 590 training rows; needs 20 cases from 20 groups and 200 rows

### down_round

Not testable: 21 positive cases from 11 groups in 52 training rows; needs 20 cases from 20 groups and 200 rows

### fund_trades

Not testable: 85 positive cases from 10 groups in 602 training rows; needs 20 cases from 20 groups and 200 rows

## 7. Diagnostic tests, adjusted for multiple testing

66 diagnostic tests, Holm-adjusted together at 0.05: 19 rejected after adjustment.

Rejections that point to a problem (the test's null hypothesis is the healthy case):

| test | finding | p | p (Holm) |
|---|---|---|---|
| factor_model/buyout/diagnostics/jarque_bera | residuals not normal | 1.2e-23 | 7.4e-22 |
| factor_model/growth/diagnostics/jarque_bera | residuals not normal | 2.0e-06 | 1.0e-04 |
| factor_model/infrastructure/diagnostics/jarque_bera | residuals not normal | 1.8e-127 | 1.2e-125 |
| factor_model/real_estate/diagnostics/jarque_bera | residuals not normal | 0.000 | 0.000 |
| factor_model/venture/diagnostics/jarque_bera | residuals not normal | 6.5e-31 | 4.2e-29 |

ADF rejections, which mean the series is stationary (a unit root is its null): 14: factor_model/buyout/diagnostics/stationarity/hy_change, factor_model/buyout/diagnostics/stationarity/market, factor_model/buyout/diagnostics/stationarity/size, factor_model/growth/diagnostics/stationarity/market, factor_model/infrastructure/diagnostics/stationarity/infra, factor_model/infrastructure/diagnostics/stationarity/real_change, factor_model/infrastructure/diagnostics/stationarity/return, factor_model/private_credit/diagnostics/stationarity/hy_change, factor_model/private_credit/diagnostics/stationarity/return, factor_model/real_estate/diagnostics/stationarity/real_change, factor_model/real_estate/diagnostics/stationarity/reit, factor_model/real_estate/diagnostics/stationarity/return, factor_model/venture/diagnostics/stationarity/return, factor_model/venture/diagnostics/stationarity/vc. Stationarity verdicts combine ADF with KPSS (section 3).

## 8. Sensitivity of price to required return and exit timing (D-43)

Price as a percentage of fair value for a representative stake of each strategy (100 of fair value, the strategy's median age and unfunded share), through the pacing model and the price equation. This describes the price equation; it is not a forecast.

| strategy | funds | age, years | unfunded / NAV | asset growth | price change per point of required return | per year of later exits (at 16%) |
|---|---|---|---|---|---|---|
| buyout | 9 | 5.2 | 15.0% | -1.9% | -1.70 | -1.26 |
| growth | 3 | 13.8 | 35.2% | 11.5% | -1.46 | -0.44 |
| infrastructure | 3 | 17.1 | 0.0% | 7.0% | -1.37 | -1.33 |
| private_credit | 4 | 7.0 | 0.4% | 4.9% | -0.99 | -1.35 |
| real_estate | 5 | 11.0 | 52.7% | 2.0% | -1.25 | -1.42 |
| venture | 1 | 17.2 | 0.0% | 21.5% | -2.17 | +1.26 |

**buyout**

| required return | exits -2y | exits -1y | as projected | exits +1y | exits +2y |
|---|---|---|---|---|---|
| 6% | 72.8 | 71.9 | 70.9 | 70.0 | 69.1 |
| 8% | 67.9 | 66.8 | 65.7 | 64.7 | 63.7 |
| 10% | 63.5 | 62.3 | 61.1 | 60.0 | 59.0 |
| 12% | 59.6 | 58.3 | 57.1 | 55.9 | 54.8 |
| 14% | 56.0 | 54.7 | 53.5 | 52.3 | 51.1 |
| 16% | 52.9 | 51.5 | 50.3 | 49.0 | 47.9 |
| 18% | 50.0 | 48.7 | 47.4 | 46.1 | 44.9 |
| 20% | 47.4 | 46.1 | 44.8 | 43.5 | 42.3 |
| 22% | 45.1 | 43.7 | 42.4 | 41.1 | 40.0 |
| 24% | 42.9 | 41.6 | 40.3 | 39.0 | 37.8 |

**growth**

| required return | exits -2y | exits -1y | as projected | exits +1y | exits +2y |
|---|---|---|---|---|---|
| 6% | 108.3 | 109.0 | 109.7 | 110.4 | 111.1 |
| 8% | 105.1 | 105.5 | 105.9 | 106.3 | 106.8 |
| 10% | 102.1 | 102.2 | 102.4 | 102.6 | 102.7 |
| 12% | 99.2 | 99.2 | 99.1 | 99.1 | 99.0 |
| 14% | 96.6 | 96.3 | 96.1 | 95.8 | 95.6 |
| 16% | 94.1 | 93.6 | 93.2 | 92.8 | 92.3 |
| 18% | 91.7 | 91.1 | 90.5 | 89.9 | 89.4 |
| 20% | 89.5 | 88.8 | 88.0 | 87.3 | 86.6 |
| 22% | 87.4 | 86.5 | 85.7 | 84.8 | 84.0 |
| 24% | 85.4 | 84.4 | 83.4 | 82.5 | 81.5 |

**infrastructure**

| required return | exits -2y | exits -1y | as projected | exits +1y | exits +2y |
|---|---|---|---|---|---|
| 6% | 101.4 | 101.6 | 101.7 | 101.9 | 102.1 |
| 8% | 98.6 | 98.4 | 98.2 | 98.0 | 97.8 |
| 10% | 96.0 | 95.5 | 94.9 | 94.4 | 93.9 |
| 12% | 93.5 | 92.7 | 91.9 | 91.1 | 90.2 |
| 14% | 91.2 | 90.1 | 89.0 | 87.9 | 86.8 |
| 16% | 89.0 | 87.7 | 86.4 | 85.0 | 83.7 |
| 18% | 86.9 | 85.4 | 83.8 | 82.3 | 80.8 |
| 20% | 84.9 | 83.2 | 81.5 | 79.8 | 78.0 |
| 22% | 83.1 | 81.2 | 79.3 | 77.4 | 75.5 |
| 24% | 81.3 | 79.2 | 77.2 | 75.1 | 73.1 |

**private_credit**

| required return | exits -2y | exits -1y | as projected | exits +1y | exits +2y |
|---|---|---|---|---|---|
| 6% | 99.0 | 98.8 | 98.6 | 98.5 | 98.3 |
| 8% | 97.1 | 96.7 | 96.2 | 95.8 | 95.3 |
| 10% | 95.4 | 94.6 | 93.9 | 93.2 | 92.5 |
| 12% | 93.7 | 92.7 | 91.8 | 90.8 | 89.9 |
| 14% | 92.1 | 90.9 | 89.7 | 88.6 | 87.5 |
| 16% | 90.6 | 89.1 | 87.7 | 86.4 | 85.2 |
| 18% | 89.1 | 87.5 | 85.9 | 84.4 | 83.0 |
| 20% | 87.7 | 85.9 | 84.1 | 82.5 | 80.9 |
| 22% | 86.3 | 84.3 | 82.4 | 80.7 | 78.9 |
| 24% | 85.0 | 82.9 | 80.8 | 78.9 | 77.1 |

**real_estate**

| required return | exits -2y | exits -1y | as projected | exits +1y | exits +2y |
|---|---|---|---|---|---|
| 6% | 93.8 | 93.3 | 92.7 | 92.2 | 91.6 |
| 8% | 91.1 | 90.3 | 89.5 | 88.7 | 88.0 |
| 10% | 88.5 | 87.5 | 86.5 | 85.5 | 84.6 |
| 12% | 86.0 | 84.9 | 83.7 | 82.6 | 81.5 |
| 14% | 83.7 | 82.4 | 81.1 | 79.8 | 78.6 |
| 16% | 81.6 | 80.1 | 78.7 | 77.2 | 75.9 |
| 18% | 79.5 | 77.9 | 76.4 | 74.8 | 73.4 |
| 20% | 77.6 | 75.9 | 74.2 | 72.6 | 71.0 |
| 22% | 75.8 | 73.9 | 72.2 | 70.5 | 68.8 |
| 24% | 74.0 | 72.1 | 70.3 | 68.5 | 66.8 |

**venture**

| required return | exits -2y | exits -1y | as projected | exits +1y | exits +2y |
|---|---|---|---|---|---|
| 6% | 125.9 | 130.3 | 135.1 | 140.3 | 145.9 |
| 8% | 121.8 | 125.4 | 129.3 | 133.5 | 138.0 |
| 10% | 118.0 | 120.9 | 124.0 | 127.3 | 130.8 |
| 12% | 114.4 | 116.7 | 119.1 | 121.6 | 124.3 |
| 14% | 111.0 | 112.7 | 114.5 | 116.4 | 118.3 |
| 16% | 107.8 | 109.0 | 110.2 | 111.5 | 112.9 |
| 18% | 104.8 | 105.6 | 106.3 | 107.1 | 107.9 |
| 20% | 102.0 | 102.3 | 102.6 | 102.9 | 103.3 |
| 22% | 99.4 | 99.3 | 99.2 | 99.1 | 99.0 |
| 24% | 96.8 | 96.4 | 96.0 | 95.5 | 95.1 |

## 9. Plots

![Band coverage, overall and by strategy, data tier and stress period.](model-evaluation-plots/coverage.png)

Band coverage, overall and by strategy, data tier and stress period.

![Left: how many estimates fall within each error of the truth (higher is better). Right: the running total of B2's absolute error less the emitted model's, which rises while the model is the more accurate.](model-evaluation-plots/error-curves.png)

Left: how many estimates fall within each error of the truth (higher is better). Right: the running total of B2's absolute error less the emitted model's, which rises while the model is the more accurate.

![Each rung of the ladder: its error on the rows it was fitted on and on grouped folds it did not see. A long line is a model that memorises.](model-evaluation-plots/in-and-out-of-sample.png)

Each rung of the ladder: its error on the rows it was fitted on and on grouped folds it did not see. A long line is a model that memorises.

![Each classifier's chosen rung on the validation window: rows grouped by predicted probability, against the share that happened. On the diagonal, a predicted probability means what it says.](model-evaluation-plots/calibration.png)

Each classifier's chosen rung on the validation window: rows grouped by predicted probability, against the share that happened. On the diagonal, a predicted probability means what it says.

![Price as a percentage of fair value for a representative stake of each strategy: the buyer's required return down, the timing of exits across. Red is a discount, blue a premium, grey fair value.](model-evaluation-plots/sensitivity.png)

Price as a percentage of fair value for a representative stake of each strategy: the buyer's required return down, the timing of exits across. Red is a discount, blue a premium, grey fair value.
