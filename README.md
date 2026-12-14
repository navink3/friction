# pe-stake-model

A model that values a limited partner's stake in a private fund every day instead of once a
quarter.

A private fund reports a net asset value (NAV) each quarter, weeks after the quarter ends,
and the reported figure is smoothed. Between reports, someone holding a stake, lending
against it or buying it on the secondary market has no current number. For any stake at
any moment, this model gives two, each with a band around it:

- **Fair value (Layer 1):** what the stake is worth now, from the last report, what public
  markets have done since, and the fund's own holdings and cash flows.
- **Tradeable price (Layer 2):** what a secondary buyer would pay now, from the fair value,
  the cash flows still to come and the return buyers currently require.

## Status

- **The model code is written and tested:** about 23,000 lines of Python in 119 source
  files, and 469 tests. The parts of the original design that are left out or simplified are
  logged with the reason ([logs/decisions.md](logs/decisions.md): D-38, D-41, D-44, D-45).
- **No real data has been loaded.** Fund data has to be licensed and has not been bought
  yet. Every result in this repository comes from a synthetic world that the code
  generates, in which the true value of every fund is known. Those results show whether
  the code recovers what was planted. They say nothing yet about real funds.
- **The specification is frozen.** Every parameter, cut-off, search range and acceptance
  threshold was fixed and fingerprinted before any real data
  ([docs/spec/frozen-spec.md](docs/spec/frozen-spec.md)). Training refuses to run on real
  data if the code or configuration has changed since.
- **Training is one command** once the data arrives: `python train.py --data <folder>`.

## How it works

1. **Data contract and point-in-time store.** 24 typed input tables. Every record carries
   the moment it became known, and a valuation at time *t* can read only what was known at
   *t*. A test fails if any feature reads a later record.
2. **Fair value.** Reported returns are unsmoothed (Getmansky, Lo and Makarov; Geltner). A
   factor model with lagged betas carries each fund forward with public markets. Holdings
   are revalued bottom-up by strategy: buyout, growth, venture, private credit, real estate
   and infrastructure. A Kalman filter on a return index fuses these signals, and a fee and
   carry waterfall turns gross value into what the limited partner receives.
3. **Bands.** Conformal calibration, so that an 80% band holds the truth 80% of the time.
4. **Price.** A cash-flow pacing model projects calls and distributions. The required
   return comes from a rule fitted to published secondary pricing, or from a hierarchical
   model with a selection correction once enough trades exist. A root-finder solves for
   the price.
5. **Controls.** Circuit breakers for stale data and large market moves, a test for whether
   a counterparty could have traded against the model's price at a profit ("leakage"), and
   an output record that carries its data tier, its status and what moved the value.

## What keeps it honest

- **Baselines first.** B0 is the last reported NAV. B1 rolls it forward for cash flows.
  B2 also applies the strategy's public index. Each learned component stays only if it
  beats the simpler alternative out of sample, by a Diebold-Mariano test and a minimum
  gain.
- **Walk-forward testing.** The model is refitted each quarter on what was known then. The
  latest two years are held out and opened once.
- **Challengers are reported, not adopted.** Tuned settings, classifiers, wider feature
  lists and alternative targets are fitted beside the frozen model and marked eligible
  only if they beat it on validation. Adopting one means a logged decision, a new freeze
  and a fresh fit.
- **Everything is logged:** 47 design decisions
  ([logs/decisions.md](logs/decisions.md)), 13 assumptions
  ([logs/assumptions.md](logs/assumptions.md)) and 34 findings
  ([logs/findings.md](logs/findings.md)), including those that went against the model.

## Results so far (synthetic data only)

From the full proof on a synthetic world of 300 funds
([reports/synthetic_recovery.md](reports/synthetic_recovery.md)). Thresholds were fixed
before the run. 8 of 12 recovery checks were met; the main ones are below. The fourth
miss is the same leakage test with a correction network switched on; the network was then
switched off (D-30).

| Check | Result | Target | |
|---|---|---|---|
| 80% band coverage after calibration | 80.0% (63.2% before) | 77% to 83% | met |
| Solver recovers a planted required return | error 2.5e-13 | 0.0025 | met |
| Unsmoothing recovers true volatility | 14.2% against 16.6% true (11.4% reported) | within 20% | met |
| Leakage test catches a stale price | p = 7.8e-15 | below 0.05 | met |
| Fair-value error against the best baseline (B2) | 0.99 of B2's error: a tie | at most 0.8 | **missed** |
| Learned required return, out-of-sample error | 7.2 points | at most 1 point | **missed** |
| Leakage test quiet on the model's own value | p = 0.03 | at least 0.05 | **missed** |

What the misses mean, in plain terms:

- **On accuracy the model ties a simple index roll-forward.** What it adds on synthetic
  data is a calibrated band and lower leakage: −35 basis points against +349 for B2 in a
  simulated venue.
- **The price layer falls back to its rule** for every strategy but one, because the
  learned required-return model does not beat the rule on the trades available.
- **A rehearsal showed the model's own reports can flatter it.** On the held-out window,
  scored against the proxy truth that real data allows, the model beat B2 (9.0% against
  11.1% error). Scored against the planted truth, it did not (14.8% against 13.5%). The
  selection rule was changed because of this (F-25, D-28, D-30).

Whether any of this holds on real funds is the open question, and the reason the next step
is data.

## Run it

Needs [uv](https://docs.astral.sh/uv/). Python, uv's cache and the environment stay inside
this folder. Nothing connects to a network after the install.

```
make sync                                    # Python 3.12 and the locked libraries
make check                                   # lint, type checks and every test (about 12 minutes)
uv run pe-model synth --profile small --seed 7             # a synthetic world of 30 funds
uv run python train.py --data data/synth/small-seed7       # freeze check, data audit, fit (about 12 minutes)
```

The last command writes to `runs/small-seed7/`:

- `validation-report.md`: what the selection rules chose and how the model scored.
- `model-evaluation.md`: every model in and out of sample, confusion matrices,
  classifiers, the hyperparameter search, challengers, sensitivity tables and plots.

An example of that output is in
[reports/evaluation-small-seed7](reports/evaluation-small-seed7/), so the reports can be
read without running anything. One of its plots, the share of true values that fell inside
the model's 80% band on the validation window, by group:

![Band coverage on the small synthetic world](reports/evaluation-small-seed7/model-evaluation-plots/coverage.png)

Overall coverage is 79%. The small groups scatter widely (growth has a single event),
which is why 30 funds prove that the code runs and nothing more.

Other commands:

```
uv run pe-model freeze --verify              # code and configuration match the frozen specification
uv run pe-model templates --out templates    # blank CSV templates and the data dictionary
uv run pe-model ingest --mapping mappings/<source>.yaml --raw <folder> --out data/<name>
uv run pe-model check-data --data data/<name>
uv run pe-model final-report --run runs/<name> --open-test-window   # opens the held-out window, once
uv run pe-model value --run runs/<name> --at 2024-12-31T21:00:00+00:00
uv run pe-model scorecard --records runs/<name>/valuations --data data/<newer>   # kept values against later truths
```

## Where things are

| Path | What |
|---|---|
| `docs/spec/` | Data contract, frozen specification, fallback pricing rule, splits, cut-offs |
| `docs/reference/` | Data requirements, model cards, training runbook |
| `docs/guides/` | The machine-learning techniques and how to use them; the ideal dataset; the evaluation rubric |
| `config/` | Every parameter, prior, cut-off and threshold the code reads |
| `logs/` | Design decisions, assumptions, findings, count of specifications tried |
| `reports/` | Synthetic recovery reports, the rehearsal, an example of the training output |
| `mappings/` | How a data source's files map to the contract; an example for FRED series |
| `train.py` | One script: freeze check, data audit, fit and evaluation |
| `src/pe_model/contract/`, `store/` | Typed input tables, output record, point-in-time store |
| `src/pe_model/synth/` | Synthetic world with planted truth |
| `src/pe_model/layer1/`, `waterfall/` | Fair value; fee and carry engine |
| `src/pe_model/layer2/` | Pacing, required return, price solver |
| `src/pe_model/calibration/`, `controls/` | Conformal bands, leakage test, circuit breakers |
| `src/pe_model/backtest/`, `ml/` | Walk-forward harness, baselines, the model ladder |
| `src/pe_model/intake/` | Templates, mapping-driven ingest, data audit |
| `src/pe_model/run/` | Fit, selection rules, reports, valuation records, the scorecard of kept records |
| `src/pe_model/evaluate/` | Metrics, statistical tests, classifiers, search, challengers, plots |
| `src/pe_model/output/`, `engine/` | Valuation records and the replay engine |

## What needs real data

1. Licensed fund data: NAVs, cash flows, holdings and secondary trades.
   [docs/guides/ideal-data.md](docs/guides/ideal-data.md) describes the market, fund and
   company data to obtain, and
   [docs/reference/data-requirements.md](docs/reference/data-requirements.md) lists the volumes
   each model needs and the questions for each vendor.
2. One mapping file per source, then `ingest` and `check-data`.
3. `python train.py`, then a review of the validation report and the model evaluation.
   [docs/guides/machine-learning.md](docs/guides/machine-learning.md) explains every
   technique that runs and how to read its results.
4. `final-report`, which opens the held-out two years once.
5. A verdict by [docs/guides/evaluation-rubric.md](docs/guides/evaluation-rubric.md).
6. After that, `value` at each quarter end and `scorecard` as NAVs and trades arrive: every
   value the model emitted is scored against the truth that came later, and so are the
   answers of any outside model supplied as a file beside it.

The steps are in [docs/reference/training-runbook.md](docs/reference/training-runbook.md).
