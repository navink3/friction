# Synthetic recovery report (small profile, seed 7)

Truth is planted, so each part can be checked. Thresholds are those fixed in `config/thresholds.yaml` before this run.

## Recovery checks

| Check | Result | Threshold | Status |
|---|---|---|---|
| Unsmoothing recovers true volatility | 12.9% against 15.3% (reported 9.6%) | within 20.0% | met |
| Solver recovers the planted required return | max error 2.44e-13 | 0.0025 | met |
| Filter tracks true value: MAE / B2 MAE (common events) | 0.93 | ≤ 0.8 | **missed** |
| Learned required return, out-of-sample MAE | 0.0712 | ≤ 0.01 | **missed** |
| Layer 1 80% band coverage after conformal | 81.1% (raw 62.0%) | 77.0%-83.0% | met |
| Leakage test fires on a stale price (B0) | joint p = 8.6e-12 | < 0.05 | met |
| Leakage test quiet on Layer 1 | joint p = 0.23 | ≥ 0.05 | met |
| Leakage test quiet with the correction network on | joint p = 0.26 | ≥ 0.05 | met |
| Engine: attribution adds up to the change in fair value | max gap 0.0e+00 of value | ≤ 1e-6 | met |
| Engine: no jump without new information (one minute, fast path) | max move 3.8e-07 | < 1e-4 | met |
| Engine: same moment, same answer | True | identical | met |
| Engine: Tier 3 stakes never tradeable | 0 tradeable | 0 | met |

## Metrics (synthetic truth; all segments, test window included)

| Model | Events | MAE | Mean signed | Signed p | Coverage 80 (calibrated) | Leakage p (daily / weekly / quarterly) | Realised leakage (bps) |
|---|---|---|---|---|---|---|---|
| B0 | 770 | 18.5% | -1.7% | 0.28 | – | 0.83 / 0.0044 / 2.3e-09 | 1080 |
| B1 | 770 | 11.9% | -1.2% | 0.37 | – | 0.28 / 0.031 / 5.1e-05 | 1053 |
| B2 | 770 | 9.9% | -1.7% | 0.02 | – | 0.75 / 0.41 / 0.05 | 120 |
| midas | 637 | 8.9% | -1.8% | 0.022 | – | 0.33 / 0.39 / 0.26 | 295 |
| layer1-corrected | 808 | 10.5% | -2.6% | 0.00061 | 81.2% | 0.74 / 0.26 / 0.16 | 44 |
| layer1 | 808 | 10.6% | -2.5% | 0.0018 | 81.1% | 0.69 / 0.28 / 0.15 | 3 |
| layer1-particle | 808 | 10.6% | -2.6% | 0.00097 | 81.1% | 0.59 / 0.29 / 0.4 | -1 |
| ablation-no-holdings | 773 | 10.6% | 0.1% | 0.88 | 81.0% | 0.84 / 0.21 / 0.092 | 75 |

## Like-for-like accuracy (Tier 1-2 events every model valued)

| Model | Events | MAE | buyout | growth | infrastructure | private_credit | real_estate | venture |
|---|---|---|---|---|---|---|---|---|
| B0 | 637 | 17.2% | 18.4% | 27.6% | 8.4% | 14.9% | 18.3% | 30.0% |
| B1 | 637 | 11.0% | 12.8% | 13.8% | 7.9% | 2.7% | 11.2% | 30.3% |
| B2 | 637 | 9.5% | 10.4% | 13.9% | 8.5% | 2.5% | 7.2% | 30.0% |
| midas | 637 | 8.9% | 10.8% | 13.0% | 6.6% | 2.6% | 6.1% | 30.5% |
| layer1-corrected | 637 | 8.6% | 10.0% | 16.4% | 6.4% | 2.5% | 4.9% | 26.4% |
| layer1 | 637 | 8.8% | 10.8% | 16.4% | 6.3% | 2.5% | 4.9% | 26.4% |
| layer1-particle | 637 | 8.8% | 10.8% | 16.4% | 6.3% | 2.5% | 4.9% | 25.4% |
| ablation-no-holdings | 637 | 8.9% | 10.8% | 15.8% | 6.0% | 2.6% | 4.7% | 32.3% |

## Coverage of Layer 1's calibrated band by group

- strategy: buyout 83.1%, growth 78.0%, infrastructure 81.5%, private_credit 91.3%, real_estate 78.7%, venture 57.1%
- tier: 1 82.8%, 2 81.8%, 3 54.3%
- period: calm 82.5%, stress 2008 77.4%, stress 2020 62.1%, stress 2022 75.4%

## Layer 2

Trades: 61 for training, 27 held out (later in time).

| Model | Out-of-sample MAE of the required return |
|---|---|
| Naive mean | 0.0497 |
| Ridge | 0.0565 |
| Hierarchical | 0.0712 |
| Hierarchical pooled with listed vehicles | 0.0489 |

Price: mean absolute error of the mid against trade prices 26.1%; before conformal calibration the 80% band covers 77.8% and bid-ask covers 37.0% (target 50%).

Selection rule: no strategy has the trades the learned model needs (`layer2_learned_min_trades_per_strategy`), so every stake uses the fallback.


## Selection by the frozen rules (validation segment)

- layer1 vs B2 / buyout (n=50): B2
- layer1 vs B2 / growth (n=1): B2
- layer1 vs B2 / infrastructure (n=17): layer1
- layer1 vs B2 / private_credit (n=14): layer1
- layer1 vs B2 / real_estate (n=16): B2
- layer1-particle vs layer1 / buyout (n=51): layer1
- layer1-particle vs layer1 / growth (n=1): layer1
- layer1-particle vs layer1 / infrastructure (n=17): layer1
- layer1-particle vs layer1 / private_credit (n=14): layer1
- layer1-particle vs layer1 / real_estate (n=24): layer1
- B2 vs B1 / buyout (n=50): B2
- B2 vs B1 / growth (n=1): B1
- B2 vs B1 / infrastructure (n=17): B1
- B2 vs B1 / private_credit (n=14): B1
- B2 vs B1 / real_estate (n=16): B2
- layer1-corrected vs layer1 / all strategies (n=107): layer1 (beats: False, leakage p = 0.23)

## Correction network (D-07)

Trained at 5 of 19 scheduled refits; first trained at 2020-03-30 (cut-offs: training pairs and exits in `config/cutoffs.yaml`). On synthetic data a gain shows only what the simulator plants; the rule above decides on real data.

Engine replay at 2025-01-03 21:00: 26 records, statuses wide_band 26; 15 funds treated as wound up and not quoted (A-13).

## Ablations (like-for-like MAE)

- Without holdings (top-down filter only): 8.9% against 8.8% with them.
- Particle filter where configured: 8.8%.
- With the correction network: 8.6% against 8.8% without it.

Findings behind these numbers are in `logs/findings.md`.
