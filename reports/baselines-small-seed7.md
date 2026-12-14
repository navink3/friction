# Backtest: B0, B1, B2 on small-seed7 (synthetic truth, expanding)

## Overall

| Model | Events | MAE | Mean signed | Signed p | Coverage 80 | Pinball | Leakage joint p | Realised leakage (bps) |
|---|---|---|---|---|---|---|---|---|
| B0 | 679 | 18.70% | -1.23% | 0.483 | – | – | 2.51e-12 | 1.12e+03 |
| B1 | 679 | 11.83% | -0.42% | 0.765 | – | – | 8e-06 | 1.1e+03 |
| B2 | 679 | 9.78% | -1.26% | 0.086 | – | – | 0.0431 | 61.1 |

## By period

| Model | Group | Events | MAE | Mean signed |
|---|---|---|---|---|
| B0 | calm | 564 | 18.19% | -2.25% |
| B0 | stress 2008 | 36 | 31.34% | 4.88% |
| B0 | stress 2020 | 26 | 20.46% | 13.45% |
| B0 | stress 2022 | 53 | 14.66% | -1.75% |
| B1 | calm | 564 | 10.87% | -2.54% |
| B1 | stress 2008 | 36 | 26.49% | 17.38% |
| B1 | stress 2020 | 26 | 11.74% | 7.95% |
| B1 | stress 2022 | 53 | 12.23% | 5.90% |
| B2 | calm | 564 | 9.52% | -1.80% |
| B2 | stress 2008 | 36 | 15.81% | 5.74% |
| B2 | stress 2020 | 26 | 9.08% | -5.15% |
| B2 | stress 2022 | 53 | 8.82% | 1.63% |

## By strategy

| Model | Group | Events | MAE | Mean signed |
|---|---|---|---|---|
| B0 | buyout | 187 | 20.11% | -0.86% |
| B0 | growth | 84 | 25.11% | 3.79% |
| B0 | infrastructure | 153 | 9.80% | -7.04% |
| B0 | private_credit | 78 | 18.11% | -5.58% |
| B0 | real_estate | 136 | 18.96% | 0.89% |
| B0 | venture | 41 | 32.58% | 9.77% |
| B1 | buyout | 187 | 13.85% | 2.52% |
| B1 | growth | 84 | 13.42% | -4.12% |
| B1 | infrastructure | 153 | 7.97% | -7.68% |
| B1 | private_credit | 78 | 2.79% | -1.91% |
| B1 | real_estate | 136 | 11.71% | 2.73% |
| B1 | venture | 41 | 31.41% | 13.15% |
| B2 | buyout | 187 | 10.49% | -0.35% |
| B2 | growth | 84 | 11.95% | -4.26% |
| B2 | infrastructure | 153 | 8.56% | -8.43% |
| B2 | private_credit | 78 | 2.47% | -0.79% |
| B2 | real_estate | 136 | 7.67% | 2.27% |
| B2 | venture | 41 | 27.62% | 14.86% |

## Leakage test coefficients

| Model | Feature | Coefficient | p |
|---|---|---|---|
| B0 | const | -0.0116 | 0.346 |
| B0 | market_1q | -0.3427 | 0.197 |
| B0 | market_1m | -0.1726 | 0.61 |
| B0 | strategy_1q | -0.9771 | 0.00345 |
| B0 | hy_change_1q | 0.4370 | 0.627 |
| B1 | const | -0.0024 | 0.776 |
| B1 | market_1q | -0.4881 | 0.0111 |
| B1 | market_1m | 0.2308 | 0.419 |
| B1 | strategy_1q | -0.9617 | 0.00211 |
| B1 | hy_change_1q | -0.0682 | 0.959 |
| B2 | const | -0.0135 | 0.0599 |
| B2 | market_1q | -0.4196 | 0.00578 |
| B2 | market_1m | 0.1334 | 0.523 |
| B2 | strategy_1q | 0.2926 | 0.0868 |
| B2 | hy_change_1q | -1.4439 | 0.0551 |

## Acceptance (against B2)

| Model | Check | Result |
|---|---|---|
| B0 | mae_20pct_below_b2 | fail |
| B0 | signed_error_not_significant | pass |
| B0 | coverage_77_83 | – |
| B0 | leakage_not_significant | fail |
| B0 | realised_leakage_below_b2 | fail |
| B1 | mae_20pct_below_b2 | fail |
| B1 | signed_error_not_significant | pass |
| B1 | coverage_77_83 | – |
| B1 | leakage_not_significant | fail |
| B1 | realised_leakage_below_b2 | fail |
