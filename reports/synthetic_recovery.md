# Synthetic recovery report (large profile, seed 7)

Truth is planted, so each part can be checked. Thresholds are those fixed in `config/thresholds.yaml` before this run.

## Recovery checks

| Check | Result | Threshold | Status |
|---|---|---|---|
| Unsmoothing recovers true volatility | 14.2% against 16.6% (reported 11.4%) | within 20.0% | met |
| Solver recovers the planted required return | max error 2.50e-13 | 0.0025 | met |
| Filter tracks true value: MAE / B2 MAE (common events) | 0.99 | ≤ 0.8 | **missed** |
| Learned required return, out-of-sample MAE | 0.0716 | ≤ 0.01 | **missed** |
| Layer 1 80% band coverage after conformal | 80.0% (raw 63.2%) | 77.0%-83.0% | met |
| Leakage test fires on a stale price (B0) | joint p = 7.8e-15 | < 0.05 | met |
| Leakage test quiet on Layer 1 | joint p = 0.03 | ≥ 0.05 | **missed** |
| Leakage test quiet with the correction network on | joint p = 0.00075 | ≥ 0.05 | **missed** |
| Engine: attribution adds up to the change in fair value | max gap 0.0e+00 of value | ≤ 1e-6 | met |
| Engine: no jump without new information (one minute, fast path) | max move 1.3e-06 | < 1e-4 | met |
| Engine: same moment, same answer | True | identical | met |
| Engine: Tier 3 stakes never tradeable | 0 tradeable | 0 | met |

## Metrics (synthetic truth; all segments, test window included)

| Model | Events | MAE | Mean signed | Signed p | Coverage 80 (calibrated) | Leakage p (daily / weekly / quarterly) | Realised leakage (bps) |
|---|---|---|---|---|---|---|---|
| B0 | 8495 | 23.0% | 3.2% | 0.033 | – | 0.91 / 0.31 / 8.9e-14 | 1228 |
| B1 | 8495 | 16.2% | 0.7% | 0.66 | – | 0.84 / 0.11 / 5.6e-12 | 1299 |
| B2 | 8495 | 13.6% | 0.8% | 0.32 | – | 0.69 / 0.53 / 0.0079 | 349 |
| midas | 8331 | 13.9% | 2.1% | 0.064 | – | 0.86 / 0.44 / 3.1e-07 | 622 |
| layer1-corrected | 10237 | 19.8% | 7.2% | 6.9e-16 | 79.9% | 0.81 / 0.71 / 0.00067 | 229 |
| layer1 | 10237 | 20.1% | 6.2% | 8.7e-18 | 80.0% | 0.77 / 0.077 / 0.051 | -35 |
| layer1-particle | 10237 | 20.2% | 6.0% | 3.8e-17 | 79.9% | 0.79 / 0.083 / 0.055 | -38 |
| ablation-no-holdings | 8715 | 13.6% | 3.5% | 2.3e-09 | 80.0% | 0.98 / 0.47 / 0.01 | -54 |

## Like-for-like accuracy (Tier 1-2 events every model valued)

| Model | Events | MAE | buyout | growth | infrastructure | private_credit | real_estate | venture |
|---|---|---|---|---|---|---|---|---|
| B0 | 8331 | 23.0% | 24.8% | 21.7% | 11.4% | 19.4% | 23.6% | 33.2% |
| B1 | 8331 | 16.4% | 18.6% | 12.6% | 6.3% | 5.7% | 17.6% | 30.1% |
| B2 | 8331 | 13.6% | 14.9% | 9.5% | 6.2% | 3.9% | 13.3% | 27.9% |
| midas | 8331 | 13.9% | 14.8% | 10.2% | 4.6% | 4.6% | 11.0% | 31.7% |
| layer1-corrected | 8331 | 13.3% | 14.7% | 10.8% | 4.5% | 3.9% | 11.8% | 27.5% |
| layer1 | 8331 | 13.6% | 15.0% | 10.7% | 4.5% | 4.1% | 11.3% | 29.1% |
| layer1-particle | 8331 | 13.7% | 15.0% | 10.7% | 4.5% | 4.1% | 11.3% | 29.9% |
| ablation-no-holdings | 8331 | 13.7% | 14.0% | 10.2% | 4.5% | 4.8% | 11.4% | 31.3% |

## Coverage of Layer 1's calibrated band by group

- strategy: buyout 81.7%, growth 80.5%, infrastructure 75.9%, private_credit 76.4%, real_estate 82.2%, venture 80.6%
- tier: 1 80.6%, 2 82.1%, 3 72.0%
- period: calm 80.3%, stress 2008 79.2%, stress 2020 71.3%, stress 2022 79.8%

## Layer 2

Trades: 672 for training, 288 held out (later in time).

| Model | Out-of-sample MAE of the required return |
|---|---|
| Naive mean | 0.1083 |
| Ridge | 0.1001 |
| Hierarchical | 0.0716 |
| Hierarchical pooled with listed vehicles | 0.0712 |

Price: mean absolute error of the mid against trade prices 26.9%; before conformal calibration the 80% band covers 80.9% and bid-ask covers 55.9% (target 50%).

Selection rule on the 465 training trades (validated on the latest 199): learned model **hierarchical**, used for venture; every other strategy uses the fallback.

- hierarchical_mae: 0.0748
- hierarchical_pooled_mae: 0.0760
- hierarchical_pooled_beats_hierarchical: False
- fallback_mae: 0.0698
- learned: hierarchical
- buyout_learned_beats_fallback (n=54): False
- growth_learned_beats_fallback (n=36): False
- infrastructure_learned_beats_fallback (n=55): False
- private_credit_learned_beats_fallback (n=9): False
- real_estate_learned_beats_fallback (n=21): False
- venture_learned_beats_fallback (n=24): True

## Selection by the frozen rules (validation segment)

- layer1 vs B2 / buyout (n=233): B2
- layer1 vs B2 / growth (n=119): B2
- layer1 vs B2 / infrastructure (n=123): layer1
- layer1 vs B2 / private_credit (n=84): B2
- layer1 vs B2 / real_estate (n=95): B2
- layer1 vs B2 / venture (n=126): layer1
- layer1-particle vs layer1 / buyout (n=283): layer1
- layer1-particle vs layer1 / growth (n=149): layer1
- layer1-particle vs layer1 / infrastructure (n=149): layer1
- layer1-particle vs layer1 / private_credit (n=106): layer1
- layer1-particle vs layer1 / real_estate (n=119): layer1
- layer1-particle vs layer1 / venture (n=142): layer1
- B2 vs B1 / buyout (n=233): B2
- B2 vs B1 / growth (n=119): B2
- B2 vs B1 / infrastructure (n=123): B1
- B2 vs B1 / private_credit (n=84): B2
- B2 vs B1 / real_estate (n=95): B2
- B2 vs B1 / venture (n=126): B1
- layer1-corrected vs layer1 / all strategies (n=948): layer1 (beats: False, leakage p = 0.0037)

## Correction network (D-07)

Trained at 20 of 26 scheduled refits; first trained at 2005-12-31 (cut-offs: training pairs and exits in `config/cutoffs.yaml`). On synthetic data a gain shows only what the simulator plants; the rule above decides on real data.

Engine replay at 2026-01-03 21:00: 246 records, statuses halt 36, tradeable 26, wide_band 184; 175 funds treated as wound up and not quoted (A-13).

## Ablations (like-for-like MAE)

- Without holdings (top-down filter only): 13.7% against 13.6% with them.
- Particle filter where configured: 13.7%.
- With the correction network: 13.3% against 13.6% without it.

Findings behind these numbers are in `logs/findings.md`.
