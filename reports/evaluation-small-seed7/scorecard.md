# Scorecard: the prospective record

Model version `pe-model 0.1.0, run small-seed7` (specification `72e3a62a03b8`). 208 valuation records from 2023-03-31 to 2024-12-31, scored against data `f3d44b8590fd`.

104 reported NAVs arrived after a record that stood at their date (at most 7 days earlier, and before the NAV was known). Truth: unsmoothed NAV. Each value below was emitted before its truth existed; nothing was refitted to produce this page.

## Acceptance thresholds, last 8 quarters

| Check | Result | Threshold | Met |
|---|---|---|---|
| MAE | 12.0% against B2 11.8% | ≤ 0.8 × B2 | no |
| Mean signed error | 4.7%, p = – | p ≥ 0.05 | not testable: 8 valuation dates, needs 20 |
| 80% band coverage | 80.8% | 77% to 83% | yes |
| Leakage test | p = – | p ≥ 0.05 | not testable: 8 valuation dates, needs 20 |
| Realised leakage | -286.4 bps | below B2 (323.9 bps) | yes |

104 events on 8 valuation dates. B2 on the same events: MAE 11.8%; last NAV unchanged (B0): 16.5%.

| Group | Events | MAE | 80% coverage |
|---|---|---|---|
| strategy: buyout | 56 | 10.8% | 78.6% |
| strategy: growth | 8 | 63.0% | 62.5% |
| strategy: infrastructure | 8 | 2.7% | 75.0% |
| strategy: private_credit | 16 | 1.6% | 93.8% |
| strategy: real_estate | 16 | 6.0% | 87.5% |
| tier: 1 | 32 | 7.1% | 81.2% |
| tier: 2 | 72 | 14.2% | 80.6% |
| period: calm | 104 | 12.0% | 80.8% |

## Acceptance thresholds, since the first record

| Check | Result | Threshold | Met |
|---|---|---|---|
| MAE | 12.0% against B2 11.8% | ≤ 0.8 × B2 | no |
| Mean signed error | 4.7%, p = – | p ≥ 0.05 | not testable: 8 valuation dates, needs 20 |
| 80% band coverage | 80.8% | 77% to 83% | yes |
| Leakage test | p = – | p ≥ 0.05 | not testable: 8 valuation dates, needs 20 |
| Realised leakage | -286.4 bps | below B2 (323.9 bps) | yes |

104 events on 8 valuation dates. B2 on the same events: MAE 11.8%; last NAV unchanged (B0): 16.5%.

| Group | Events | MAE | 80% coverage |
|---|---|---|---|
| strategy: buyout | 56 | 10.8% | 78.6% |
| strategy: growth | 8 | 63.0% | 62.5% |
| strategy: infrastructure | 8 | 2.7% | 75.0% |
| strategy: private_credit | 16 | 1.6% | 93.8% |
| strategy: real_estate | 16 | 6.0% | 87.5% |
| tier: 1 | 32 | 7.1% | 81.2% |
| tier: 2 | 72 | 14.2% | 80.6% |
| period: calm | 104 | 12.0% | 80.8% |

## Triggers

| Trigger | State | Evidence |
|---|---|---|
| Predictable error | not testable: 8 valuation dates, needs 20 | leakage test, since the first record |
| Bands drifting | clear | coverage 80.8% on 104 events, Kupiec p = 0.844 |
| Bias | not testable: 8 valuation dates, needs 20 | mean signed error, since the first record |
| Accuracy lost | clear | model 12.02% against B2 11.80% on 104 events |

Predictable error and bias are read since the first record; bands and accuracy on the recent window. The triggers for a stress period, a broken feed and funds on new ground are read from the data audit and the records, not from this page. A trigger is a reason to review. It changes no record and no status.

## Trades of stakes on record

None to score: 32 trades of stakes on record, 0 with a record standing when they traded.

## Other valuers on the same events

None supplied.
