# Results report

Run `data/rehearsal-large/runs/large-full` on `data/rehearsal-large/large-full` (content hash `8f666c7d7213`, synthetic data), specification `16e544e44915` (not frozen).

The test window (2024-06-28 to 2025-12-31) was opened once, at 2026-12-03T19:01:05+00:00. Everything below on it was computed then and is only re-rendered here.

Routes chosen by the fit (not re-selected): buyout layer1, growth layer1, infrastructure layer1, private_credit B2, real_estate layer1, venture B1; correction network kept.

## Acceptance thresholds on the test window (unsmoothed NAV with manager effect)

| Check | Result | Threshold | Met |
|---|---|---|---|
| MAE | 9.0% against B2 11.1% | ≤ 0.8 × B2 | no |
| Mean signed error | 0.2%, p = – | p ≥ 0.05 | not testable: 7 valuation dates, needs 20 |
| 80% band coverage | 80.1% | 77% to 83% | yes |
| Leakage test | p = – | p ≥ 0.05 | not testable: 7 valuation dates, needs 20 |
| Realised leakage | 125 bps | below B2 (49.71 bps) | no |

A two-year window of quarter-end NAVs has too few valuation dates for the date-clustered tests (F-22). Over every out-of-sample estimate of the walk-forward, train through test (8716 events, 99 dates): mean signed error 0.3% (p = 0.558), leakage test p = 0.00185, 80% coverage 80.4%.

## Every model on the test window, against every truth

### reported NAV

| Model | Events | MAE | Mean signed (p) | 80% coverage | Leakage p (d / w / q) | Realised leakage, bps |
|---|---|---|---|---|---|---|
| assembled | 730 | 10.1% | 4.0% (–) | 79.3% | – / – / – | -11.04 |
| layer1 | 730 | 11.5% | 2.0% (–) | 77.7% | – / – / – | -310.7 |
| layer1-corrected | 730 | 10.0% | 3.6% (–) | 82.2% | – / – / – | -46.65 |
| layer1-particle | 115 | 20.9% | -13.1% (–) | 57.4% | – / – / – | -794.5 |
| B2 | 730 | 8.2% | -2.5% (–) | – | – / – / – | -89.82 |
| B1 | 730 | 8.8% | -1.9% (–) | – | – / – / – | 366.9 |
| B0 | 730 | 16.0% | 5.5% (–) | – | – / – / – | 596.4 |

### unsmoothed NAV

| Model | Events | MAE | Mean signed (p) | 80% coverage | Leakage p (d / w / q) | Realised leakage, bps |
|---|---|---|---|---|---|---|
| assembled | 730 | 11.2% | 4.5% (–) | 74.5% | – / – / – | 135.8 |
| layer1 | 730 | 12.3% | 2.5% (–) | 73.4% | – / – / – | -163.5 |
| layer1-corrected | 730 | 11.2% | 4.2% (–) | 77.1% | – / – / – | 100.3 |
| layer1-particle | 115 | 21.0% | -13.1% (–) | 55.7% | – / – / – | -789.5 |
| B2 | 730 | 10.0% | -1.9% (–) | – | – / – / – | 57.16 |
| B1 | 730 | 11.1% | -1.1% (–) | – | – / – / – | 513.3 |
| B0 | 730 | 17.2% | 6.0% (–) | – | – / – / – | 742.6 |

### unsmoothed NAV with manager effect (selection truth)

| Model | Events | MAE | Mean signed (p) | 80% coverage | Leakage p (d / w / q) | Realised leakage, bps |
|---|---|---|---|---|---|---|
| assembled | 730 | 9.0% | 0.2% (–) | 80.1% | – / – / – | 125 |
| layer1 | 730 | 10.2% | -1.8% (–) | 80.1% | – / – / – | -161.4 |
| layer1-corrected | 730 | 8.9% | -0.2% (–) | 82.5% | – / – / – | 90.96 |
| layer1-particle | 115 | 21.0% | -13.1% (–) | 55.7% | – / – / – | -789.5 |
| B2 | 730 | 11.1% | -5.7% (–) | – | – / – / – | 49.71 |
| B1 | 730 | 11.7% | -5.0% (–) | – | – / – / – | 486.1 |
| B0 | 730 | 17.4% | 1.9% (–) | – | – / – / – | 705.4 |

## The emitted model by group (test window)

| Group | Events | MAE | 80% coverage | Leakage p | Realised leakage, bps |
|---|---|---|---|---|---|
| strategy buyout | 235 | 11.8% | 83.0% | – | – |
| strategy growth | 94 | 8.4% | 80.9% | – | – |
| strategy infrastructure | 133 | 3.6% | 82.0% | – | – |
| strategy private_credit | 61 | 3.2% | 45.9% | – | – |
| strategy real_estate | 92 | 7.4% | 95.7% | – | – |
| strategy venture | 115 | 14.1% | 77.0% | – | – |
| tier 1 | 275 | 9.3% | 78.8% | – | – |
| tier 2 | 455 | 8.8% | 80.8% | – | – |
| period calm | 730 | 9.0% | 80.1% | – | 125 |

Normal and stress periods are the `period` rows above.

## Holdings

Exits in the test window, against the model and the manager's mark:

| Lag | Exits | MAE model | MAE mark | Mean model | Mean mark |
|---|---|---|---|---|---|
| lag 1 | 79 | 21.0% | 20.6% | -6.8% | 1.8% |
| lag 2 | 79 | 22.2% | 21.9% | -6.4% | 1.2% |

Multiples model (all periods): 4942 out-of-sample company-periods (430 private); R² against the sector-and-period median 0.379 (private deals 0.42); MAE 0.274 against 0.337; the cumulative error difference rose in 71.7% of quarters.

| α | 0.01 | 0.02 | 0.05 | 0.1 | 0.15 | 0.2 | 0.25 | 0.33 |
|---|---|---|---|---|---|---|---|---|
| model | 0.321 | 0.304 | 0.267 | 0.222 | 0.185 | 0.154 | 0.126 | 0.0826 |
| median rule | 0.394 | 0.371 | 0.321 | 0.263 | 0.218 | 0.18 | 0.146 | 0.0963 |

By size: large 0.222 against 0.305 (n 1647); mid 0.274 against 0.305 (n 1647); small 0.325 against 0.399 (n 1648).

By sector: consumer 0.276 against 0.342 (n 810); energy 0.231 against 0.297 (n 820); healthcare 0.295 against 0.422 (n 844); industrials 0.277 against 0.317 (n 818); services 0.333 against 0.333 (n 822); technology 0.229 against 0.306 (n 828).

By profit: loss-making 0.531 against 0.609 (n 78); profitable 0.269 against 0.332 (n 4864).

By company: seen 0.263 against 0.318 (n 4512); unseen 0.387 against 0.535 (n 430).

Multiples model (test window): 298 out-of-sample company-periods (10 private); R² against the sector-and-period median 0.323 (private deals 0.557); MAE 0.263 against 0.307; the cumulative error difference rose in 60.0% of quarters.

| α | 0.01 | 0.02 | 0.05 | 0.1 | 0.15 | 0.2 | 0.25 | 0.33 |
|---|---|---|---|---|---|---|---|---|
| model | 0.307 | 0.291 | 0.256 | 0.214 | 0.18 | 0.148 | 0.121 | 0.0803 |
| median rule | 0.362 | 0.341 | 0.295 | 0.244 | 0.203 | 0.169 | 0.136 | 0.0895 |

By size: large 0.215 against 0.252 (n 99); mid 0.271 against 0.344 (n 99); small 0.301 against 0.324 (n 100).

By sector: consumer 0.229 against 0.321 (n 48); energy 0.23 against 0.257 (n 52); healthcare 0.347 against 0.446 (n 51); industrials 0.299 against 0.324 (n 50); services 0.307 against 0.226 (n 49); technology 0.159 against 0.262 (n 48).

By profit: loss-making 0.767 against 0.959 (n 3); profitable 0.258 against 0.3 (n 295).

By company: seen 0.257 against 0.296 (n 288); unseen 0.422 against 0.597 (n 10).

## Layer 2 on test-window trades

| Required return from | Required return MAE | Mid price MAE | 80% band coverage | Bid-ask coverage (target 50%) |
|---|---|---|---|---|
| selected | 0.0564 | 20.3% | 75.2% | 54.3% |
| fallback only | 0.0623 | 22.4% | 68.6% | 43.8% |

The 'fallback only' row is the secondary-trades ablation.

## Ablations (Kalman filter with one signal removed)

Validation window:

| Removed | Events | MAE with | MAE without | Loss |
|---|---|---|---|---|
| no-holdings | 803 | 12.7% | 13.7% | 0.9% |
| no-unsmoothing | 803 | 12.7% | 12.4% | -0.3% |
| no-pooling | 803 | 12.7% | 14.6% | 1.9% |
| rolling | 803 | 12.7% | 12.9% | 0.2% |

Test window:

| Removed | Events | MAE with | MAE without | Loss |
|---|---|---|---|---|
| no-holdings | 730 | 10.2% | 10.5% | 0.3% |
| no-unsmoothing | 730 | 10.2% | 10.0% | -0.2% |
| no-pooling | 730 | 10.2% | 10.8% | 0.6% |
| rolling | 730 | 10.2% | 10.4% | 0.2% |

A positive loss means the signal earns its place; `rolling` compares the rolling window with the expanding one.

## Specifications tried

8 specifications were scored on validation data before the test window was opened.

## Completion checklist

Items 1 to 6 were settled before any data; 7 is the data audit, reviewed before the fit; 8 is the first table above; 9 to 12 are this report with the logs.

- Data contract and synthetic data generator delivered
- No-look-ahead test passes
- Baselines reproduced in the harness
- Waterfall engine passes its unit tests
- All model code passes its recovery tests on synthetic data
- Specification frozen before any real data is loaded
- Data audit delivered and reviewed
- Layer 1 meets the acceptance thresholds on the held-out period
- Layer 2, or its fallback, produces calibrated bid, mid and ask
- Leakage test and realised leakage reported for normal and stress periods
- Every output record carries attribution, tier and status
- Results report, assumption log and decision log delivered
