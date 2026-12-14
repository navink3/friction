# Rehearsal: synthetic data treated as real

Synthetic data treated as real: generated, exported the way a vendor might deliver it
(renamed columns, millions, percent, cumulative flows, labels, vendor codes, London times),
then taken through the training runbook's commands exactly as written
(`rehearse.py`). The pipeline never reads the planted truth; `compare.py` and
`truth_options.py` score the results against it afterwards.

## Small profile (30 funds): every variant

| Variant | Data check | Fit | Final report | Value |
|---|---|---|---|---|
| Full data | passed | done | test window opened once | 26 records |
| No holdings | passed | done (Tier 2 and 3 only) | done | done |
| No trades | passed | done (Layer 2 on its fallback) | done; "no trades in the test window" | done |
| Fund descriptors only | **refused**: no NAVs or cash flows | refused, audit written | – | – |
| Short history (26 quarters) | **refused**: 18 held out, 12 needed | refused, audit written | – | – |

Nothing crashed; every variant ends in a report saying what could not be tested
(`rehearsal-small.json`, `compare-small.json`).

## Large profile (300 funds), full data

Fit 6.6 hours (walk-forward 3.3, Layer 2 labels 3.3), final report 3.7 hours with four
ablation walk-forwards. Two defects found and fixed: the boosting rung's loss could not be
saved (F-23) and a baseline route could value a paid-out fund below zero (F-24).

What the reports show, against the selection truth (`large-results-report.md`): test MAE 9.0%
against B2 11.1%, coverage 80.1%, bias +0.2%. What the planted truth shows
(`compare-large.json`): MAE 13.6% against B2 13.6% (test 14.8% against 13.5%), bias +5.2%,
coverage 70.5%, leakage test failed (p = 2e-8). The proxy truth the rules and the band were
tuned to is itself biased (+5.1%), and the reports grade the model against the same proxy
(F-25).

Six ways to route and calibrate, from the same walk-forward, against the true value
(`truth_options.json`):

| Option | MAE (all / test) | Bias | Coverage | Leakage p | Realised leakage (all / test) |
|---|---|---|---|---|---|
| As built: rules on unsmoothed NAV + manager effect, network kept | 13.6% / 14.2% | +5.3% | 70.5% | 2e-8 | +278 / +347 bps |
| Same routes, no network, band on unsmoothed NAV | 13.6% / 14.2% | +4.8% | 71.9% | 2e-5 | −8 / +128 |
| **Layer 1 everywhere, no network, band on unsmoothed NAV** | **13.5% / 13.2%** | **+2.5%** | **76.1%** | **0.002** | **−87 / +48** |
| Layer 1 everywhere, band on reported NAV | 13.5% / 13.2% | +2.5% | 73.8% | 0.002 | −87 / +48 |
| Layer 1 everywhere, band on unsmoothed NAV + manager effect | 13.5% / 13.2% | +2.5% | 75.8% | 0.002 | −87 / +48 |
| v1 routes (B2 for four strategies), band on unsmoothed NAV | 13.5% / 11.8% | −0.6% | 71.5% | 3e-5 | +475 / +321 |
