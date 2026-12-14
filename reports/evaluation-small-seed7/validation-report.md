# Validation report

Dataset `small-seed7` (content hash `f3d44b8590fd`, synthetic). Specification `d179053a4740`, matching the frozen `spec-frozen-v5`.

The test window is locked: nothing below used data known after 2023-04-01, and no estimate in the test window was made. `pe-model final-report` opens it once.

| Window | Dates |
|---|---|
| Train | 2006-06-30 to 2020-12-31 |
| Validation | 2021-06-30 to 2022-12-30 |
| Test (locked) | from 2023-04-01 |

The band is calibrated against the **unsmoothed NAV** (D-28). Every metric is also given against the other truths: no fund-level truth is unbiased on real data (F-20).

## How each strategy is valued

Every strategy is valued by Layer 1, the return-index Kalman filter, with no correction network (D-30). The per-strategy rules still run on validation events and are shown for information only: on real data they can only be scored against a proxy truth, which pulls them towards stale models (F-20, F-25).

| Strategy | Route | The rules would choose | Why |
|---|---|---|---|
| buyout | layer1 | layer1 | ties B2 on error, lower realised leakage (MAE 8.7% against B2 7.7%, n = 50) |
| growth | layer1 | layer1 | ties B2 on error, lower realised leakage (MAE 37.2% against B2 27.9%, n = 1); **decided on 1 event** |
| infrastructure | layer1 | a baseline | ties B2, leakage not lower (MAE 2.9% against B2 4.3%, n = 17); **decided on 17 events** |
| private_credit | layer1 | a baseline | ties B2, leakage not lower (MAE 0.9% against B2 0.9%, n = 14); **decided on 14 events** |
| real_estate | layer1 | layer1 | ties B2 on error, lower realised leakage (MAE 7.4% against B2 7.0%, n = 16); **decided on 16 events** |
| venture | layer1 | a baseline | no validation events; **decided on 0 events** |

Correction network: not used (by its rule: beats the filter no; leakage p = 0.482).

## The emitted model on validation events

| Truth | Events | MAE | Mean signed (p) | 80% band coverage (raw) | Leakage p (daily / weekly / quarterly) | Realised leakage, bps (B2) |
|---|---|---|---|---|---|---|
| reported NAV | 100 | 6.1% | -0.5% (–) | 83.0% (79.0%) | – / – / – | -196.6 (-60.75) |
| unsmoothed NAV (selection) | 100 | 6.6% | 0.0% (–) | 79.0% (78.0%) | – / – / – | -35.19 (102.3) |
| unsmoothed NAV with manager effect | 100 | 6.0% | -0.7% (–) | 82.0% (80.0%) | – / – / – | -94.14 (41.85) |

Against the unsmoothed NAV, by group:

| Group | Events | MAE | Coverage |
|---|---|---|---|
| strategy buyout | 51 | 8.5% | 82.4% |
| strategy growth | 1 | 37.2% | 0.0% |
| strategy infrastructure | 17 | 2.9% | 64.7% |
| strategy private_credit | 14 | 0.9% | 100.0% |
| strategy real_estate | 17 | 7.1% | 70.6% |
| tier 1 | 34 | 5.1% | 82.4% |
| tier 2 | 64 | 7.5% | 76.6% |
| tier 3 | 2 | 3.1% | 100.0% |
| period calm | 47 | 5.9% | 80.9% |
| period stress 2022 | 53 | 7.2% | 77.4% |

## Acceptance thresholds, provisionally on validation

The final report decides on the test window; these show where the model stands.

| Check | Result | Threshold | Met |
|---|---|---|---|
| MAE | 6.6% against B2 6.2% | ≤ 0.8 × B2 | no |
| Mean signed error | 0.0%, p = – | p ≥ 0.05 | not testable: 7 valuation dates, needs 20 |
| 80% band coverage | 79.0% | 77% to 83% | yes |
| Leakage test | p = – | p ≥ 0.05 | not testable: 7 valuation dates, needs 20 |
| Realised leakage | -35.19 bps | below B2 (102.3 bps) | yes |

## Layer 2

Trades labelled (before the lock, funds with a known NAV, D-23): 74 (buyout 16, growth 14, infrastructure 19, private_credit 6, real_estate 15, venture 4).
Every strategy prices on the rule-based fallback (no strategy has a learned model that beat it, or enough trades for one); status at best `wide_band`.

## Specifications tried

5 specifications were scored on validation data (`spec_trials.jsonl`). Read every significance level above with that count in mind.
