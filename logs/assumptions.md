# Assumption and imputation log

No data is invented or imputed silently: every assumption and every imputation is recorded
and delivered with the results. No real data has been loaded yet, so this log holds
modelling assumptions and environment facts. When a source is taken in, the assumptions its
mapping makes are written to that dataset's `intake-log.md`, and imputations are added here.
The rows are cited as A-nn in the code and the documents.

## Modelling assumptions

| ID | Assumption | Where | Status |
|---|---|---|---|
| A-01 | Typical cash-weighted durations used to calibrate the fallback gaps: buyout 3.5, growth 4.5, venture 5, credit 2, real estate 4, infrastructure 5 years | `docs/spec/layer2-fallback.md` | Set 29 Nov 2026; unsourced |
| A-02 | Uncertainty of the fallback's required return, σ_r: 3 pp (buyout, credit, infrastructure), 5 pp (growth, real estate), 6 pp (venture) | same | Set 29 Nov 2026; reasoned from the age dispersion of prices |
| A-03 | US high-yield spread near 6% at the 2022 peak and near 20% at the 2008–09 peak; calm level 3.5% | same | Set 29 Nov 2026. From memory; the data audit verifies them, and the formula fixes any recalculation |
| A-04 | Published average discounts (to reported NAV) are used as upper bounds of the liquidity gap | same | Decided 29 Nov 2026: kept unchanged as upper bounds for every strategy, no haircut |
| A-05 | Idiosyncratic volatility priors for holdings: buyout and growth 25%, venture 50%, real estate 10%, infrastructure 6% a year. They size each holding's band, not its value; conformal calibration corrects bands built on them | `config/layer1.yaml` holdings | Prior, 29 Nov 2026 |
| A-06 | Where a mark has no ownership share: buyout and growth 70%, real estate 75%, venture 12%. Every use is listed in the holding's `imputed` field | same | Prior, 29 Nov 2026 |
| A-07 | Loan recovery on non-accrual by seniority: first lien 65%, unitranche 55%, second lien 40%, mezzanine 30%, subordinated 25%. First-lien recovery in this range is the usual industry figure; not yet checked against a named source | same | Prior; to be sourced in the data audit |
| A-08 | When no floating reference-rate series exists, the loan reference rate is the 10-year government yield less 1 point (floored at 0). Real data should supply SOFR or the loan's own index | same | Stand-in, 29 Nov 2026 |
| A-09 | Infrastructure discount premium: implied from each holding's own mark; 5% when the mark cannot be inverted | same | Fallback, 29 Nov 2026 |
| A-10 | Missing fund terms default to 20% carry, 8% compounding hurdle, full catch-up, whole-fund carry; deal-by-deal funds without visible holdings are treated as whole-fund. Every use is recorded | `config/layer1.yaml` waterfall_defaults | Fallback, 29 Nov 2026 |
| A-11 | Venture haircut starts at 1.0 with the weight of 5 exits; manager marking effects shrink toward the strategy mean with the weight of 4 exits, and need 5 exits per strategy | `config/layer1.yaml` holdings | Prior, 29 Nov 2026 |
| A-12 | A loan's market spread today is its spread at the first report scaled by the move in high-yield spreads since; the first report can trail origination by up to a quarter | `src/friction/layer1/holdings/mark_forward.py` | Approximation, 29 Nov 2026 |
| A-13 | A fund past its first close plus term and extensions that has filed no NAV for longer than the staleness halt (365 days) is wound up: its stakes are listed as wound up, not quoted. Real funds that run past their extensions keep reporting; a fund that stopped reporting after its term has distributed what it had, but the data carry no explicit final-distribution flag, so without this rule the filter rolls a stale gap forward for years (found in the synthetic proof: F0003 on the small profile, last NAV 2017, quoted in 2025) | `src/friction/engine/replay.py` (`Engine._wound_up`), `config/cutoffs.yaml` | Rule, 30 Nov 2026 (F-14) |

## Environment

| ID | Fact | Why it matters |
|---|---|---|
| E-01 | Python 3.12, uv's download cache and the environment all live under `.uv/` and `.venv/` in the project folder (`uv.toml`, `Makefile`) | Nothing outside the folder is changed; uv itself is the only tool installed outside it |
| E-02 | LightGBM's macOS wheel needs `libomp.dylib`, normally from Homebrew (not installed). `make sync` links scikit-learn's bundled copy into the project's Python `lib` folder. One OpenMP runtime is then shared; a smoke test checks it | Two OpenMP runtimes in one process can crash |
| E-03 | TensorFlow 2.21 (Keras 3.15) and JAX 0.12 run in one process; Keras uses its TensorFlow backend | Planned fallback to the JAX backend was not needed |
| E-04 | Resolved versions are pinned in `uv.lock` (numpy 2.5, pandas 3.1, scipy 1.18, statsmodels 0.15, scikit-learn 1.9, LightGBM 4.7, MAPIE 1.6, NumPyro 0.22) | Reproducibility |
