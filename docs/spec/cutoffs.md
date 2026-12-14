# Cut-offs

Status: **decided 29 Nov 2026.** Every choice that depends on the data is written as a
rule with a stated cut-off, not left to judgement. The design named these cut-offs without
giving them values. The values are in `config/cutoffs.yaml`, frozen with the specification,
and any later change is logged with its reason.

## Which model runs

| Choice | Rule | Reason |
|---|---|---|
| Layer 2: learned or fallback, per strategy | Hierarchical model when the strategy has **≥ 50 LP trades** in the training window **and** beats the fallback on validation pinball loss; otherwise the fallback | Below about 50, a strategy-level intercept plus a few slopes cannot be separated from noise; pooling across strategies still helps the rest. |
| Layer 2: boosted quantile challenger | **≥ 2,000 LP trades** across all strategies | The design's condition is "once trades number in the thousands". |
| Layer 2: required-return network | **≥ 2,000 LP trades**, plus listed-vehicle pre-training | Same bar as the boosted challenger, which it must beat. |
| Layer 1: correction network | **≥ 500 truth events**, of which **≥ 100 exits**, in the training window | Exits are the cleanest truth; a correction trained mostly on smoothed NAVs would learn the smoothing. |
| Multiples network | **≥ 10,000 company-periods** of listed data | The network is used only where data is plentiful. |
| Particle filter instead of Kalman, per strategy | Standardised Kalman innovations fail normality (Jarque–Bera p < 0.01 **or** excess kurtosis > 3), **and** the particle filter then beats Kalman on validation | Expected for venture; the rule decides it for every strategy. |
| Stacked ensemble (rung 8) | Correlation of rung 6 and rung 7 validation errors **< 0.7** | "Only if their errors are weakly correlated." |

## What counts as "beaten"

A model replaces the simpler one only if both hold on validation data:

1. a one-sided Diebold–Mariano test on the loss differences, with HAC errors, gives
   **p < 0.05**; and
2. the loss falls by **at least 2%**.

Otherwise the simpler model stays ("when the gain is within noise, keep the simpler one").
Every comparison is counted in `logs/spec_trials.jsonl`.

## Status: circuit breakers

| Trigger | `wide_band` | `halt` |
|---|---|---|
| `staleness_days` (age of newest private data point) | > 200 | > 365 |
| Strategy proxy move since the last private data point, in units of that strategy's unsmoothed quarterly volatility | > 2.5 | > 4 |
| Relative band width `(fv_p90 − fv_p10) / fv_point`, against the median for the same strategy and tier | > 1.5 × median | > 3 × median |
| Tier 3 | always | |
| Layer 2 price from the fallback | always | |

Why 200 days: a quarterly NAV received up to 90 days late can be 180 days old just before
the next one arrives. Beyond that, a report has been missed.

## Flow signal

Flag `one_way_flow` when net buying or net selling in a fund within one dealing window
exceeds **5%** of that fund's stake units outstanding on the venue.

## Reporting

| Choice | Rule |
|---|---|
| `data_tier` when holdings mix tiers | The tier covering the largest share of the last reported NAV; `tier_mix` always gives the full split |
| Leakage test | Joint Wald test of all coefficients, HAC errors, fails at **p < 0.05**; run at intraday, daily and weekly horizons |
| Stress periods | 2008-07-01 to 2009-12-31; 2020-01-01 to 2020-06-30; 2022-01-01 to 2022-12-31 |
| Seeds per network ensemble | 5 |
| Adaptive conformal step size | 0.005 |
| Rolling window | 20 quarters |
| Held-out test | the most recent 8 quarters |
