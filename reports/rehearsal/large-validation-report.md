# Validation report

Dataset `large-full` (content hash `8f666c7d7213`, synthetic). Specification `16e544e44915` (**not frozen**: allowed only because the data is synthetic).

The test window is locked: nothing below used data known after 2024-04-01, and no estimate in the test window was made. `friction final-report` opens it once.

| Window | Dates |
|---|---|
| Train | 2000-03-31 to 2021-12-31 |
| Validation | 2022-06-30 to 2023-12-29 |
| Test (locked) | from 2024-04-01 |

Selection and calibration score against the **unsmoothed NAV with manager effect** (D-28). Every metric is also given against the other truths: no fund-level truth is unbiased on real data (F-20).

## What the rules chose

| Strategy | Route | Why |
|---|---|---|
| buyout | layer1 | ties B2 on error, lower realised leakage (MAE 18.6% against B2 20.6%, n = 233) |
| growth | layer1 | ties B2 on error, lower realised leakage (MAE 11.3% against B2 10.9%, n = 119) |
| infrastructure | layer1 | beats B2 (MAE 4.2% against B2 8.7%, n = 123) |
| private_credit | B2 | B2 beats it (MAE 2.9% against B2 1.6%, n = 84) |
| real_estate | layer1 | ties B2 on error, lower realised leakage (MAE 12.6% against B2 14.6%, n = 95) |
| venture | B1 | ties B2, leakage not lower (MAE 18.6% against B2 18.3%, n = 126) |

Correction network: kept (beats the filter: yes; leakage p = 0.0915).

## The emitted model on validation events

| Truth | Events | MAE | Mean signed (p) | 80% band coverage (raw) | Leakage p (daily / weekly / quarterly) | Realised leakage, bps (B2) |
|---|---|---|---|---|---|---|
| reported NAV | 803 | 10.9% | 5.6% (–) | 80.6% (78.2%) | – / – / – | -1025 (-438.3) |
| unsmoothed NAV | 803 | 12.4% | 6.1% (–) | 78.2% (76.3%) | – / – / – | -607.9 (-17.41) |
| unsmoothed NAV with manager effect (selection) | 803 | 10.7% | 2.0% (–) | 80.6% (80.8%) | – / – / – | -387.1 (170.7) |

Against the unsmoothed NAV with manager effect, by group:

| Group | Events | MAE | Coverage |
|---|---|---|---|
| strategy buyout | 242 | 16.9% | 78.9% |
| strategy growth | 120 | 10.1% | 86.7% |
| strategy infrastructure | 129 | 4.3% | 77.5% |
| strategy private_credit | 84 | 1.6% | 77.4% |
| strategy real_estate | 98 | 10.7% | 91.8% |
| strategy venture | 130 | 12.2% | 74.6% |
| tier 1 | 319 | 10.2% | 82.1% |
| tier 2 | 461 | 11.1% | 79.2% |
| tier 3 | 23 | 11.4% | 87.0% |
| period calm | 467 | 8.8% | 83.1% |
| period stress 2022 | 336 | 13.4% | 77.1% |

## Acceptance thresholds, provisionally on validation

The final report decides on the test window; these show where the model stands.

| Check | Result | Threshold | Met |
|---|---|---|---|
| MAE | 10.7% against B2 14.1% | ≤ 0.8 × B2 | yes |
| Mean signed error | 2.0%, p = – | p ≥ 0.05 | not testable: 7 valuation dates, needs 20 |
| 80% band coverage | 80.6% | 77% to 83% | yes |
| Leakage test | p = – | p ≥ 0.05 | not testable: 7 valuation dates, needs 20 |
| Realised leakage | -387.1 bps | below B2 (170.7 bps) | yes |

## Layer 2

Trades labelled (before the lock, funds with a known NAV, D-23): 862 (buyout 247, growth 138, infrastructure 166, private_credit 76, real_estate 108, venture 127).
Learned required return used for: infrastructure, real_estate (hierarchical); every other strategy prices on the rule-based fallback, status at best `wide_band`.

| Rule | Result |
|---|---|
| n_train | 603 |
| n_validation | 259 |
| hierarchical_mae | 0.0668 |
| hierarchical_pooled_mae | 0.0662 |
| hierarchical_pooled_beats_hierarchical | no |
| fallback_mae | 0.0698 |
| learned | hierarchical |
| buyout_learned_beats_fallback (n=79) | no |
| growth_learned_beats_fallback (n=45) | no |
| infrastructure_learned_beats_fallback (n=51) | yes |
| private_credit_learned_beats_fallback (n=24) | no |
| real_estate_learned_beats_fallback (n=26) | yes |
| venture_learned_beats_fallback (n=34) | no |

## Specifications tried

8 specifications were scored on validation data (`spec_trials.jsonl`). Read every significance level above with that count in mind.
