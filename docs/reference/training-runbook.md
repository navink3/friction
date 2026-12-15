# Training runbook

From raw files to the results report, on frozen code. Every command below is run, exactly as
written, by the rehearsal on synthetic data (`reports/rehearsal/`), so they are known to work.

The model was written, tested and frozen before any real data (`docs/spec/frozen-spec.md`).
Training changes no code. If something must change, log the decision, re-freeze,
and fit again from scratch.

You decide at three points, marked **Decision**.

## 0. Check the freeze

```
make sync
friction freeze --verify
```

The second command must print `matches the frozen specification`. `friction fit` refuses
real data otherwise.

## 1. Get the data

Read `docs/guides/ideal-data.md` (the market, fund and company data to obtain, and how to
deliver it) and `docs/reference/data-requirements.md`: what to obtain, what each table unlocks, the
volumes the frozen cut-offs need, and the questions to settle with each source (above all:
does the source record **when** each NAV became known?).

## 2. Map each source

```
friction templates --out templates
```

writes one blank CSV per contract table, the data dictionary (`data-dictionary.md`, with
the meaning, type, unit and an example of every field) and `mapping.yaml`, a mapping that
reads the templates as filled in.

For a source that delivers its own files, write `mappings/<source>.yaml` instead: column
names, units, currency, dates and time zones, identifier maps, and the rule that sets each
row's knowledge date. The format, with an example, is in `src/friction/intake/mapping.py`.
Mapping files sit outside the frozen fingerprint, so adding a source never changes the
specification.

Public series (government yields, the high-yield spread, the volatility index, a
financial-conditions index) come in the same way: download each series as a CSV from its
publisher and map it. `mappings/examples/fred.yaml` is a worked example for FRED files
(D-11). Nothing in the repository downloads data or connects to a network.

## 3. Ingest

```
friction ingest --mapping mappings/<source>.yaml --raw <raw folder> --out data/<dataset>
```

Repeat `--mapping` for several sources. The intake never guesses: an unknown label, an
unmapped identifier, a non-number or a broken table stops it, and nothing is written.
Every assumption it makes (a knowledge date from a lag, a time zone, a time of day, a
constant) is listed with the rows it touched in `data/<dataset>/intake-log.md`. Read it.

## 4. The data audit

```
friction check-data --data data/<dataset>
```

writes `data/<dataset>/audit/check-data.md`. Errors stop the fit; fix them in the source or
the mapping and ingest again.

| Check | Level | Means | Do |
|---|---|---|---|
| `missing_core_table` | error | funds, NAVs, cash flows or public series are absent | obtain them; nothing trains without them |
| `schema` | error | a field breaks the contract (type, range, label) | fix the mapping or the source |
| `orphan_id` | error | an identifier points at nothing | complete the reference table or the id map |
| `currency_mismatch` | error | rows in a currency other than the one the models take the table to be in: the fund's, the company's, or the instrument's own series' (F-32) | convert the amounts, or correct the label |
| `rate_not_decimal` | error | a yield or spread that is not a decimal (0.04 = 4%) | list the value under `percent` in the mapping file |
| `future_time` | error | a date after today | fix the source's dates or time zone |
| `missing_series`, `missing_fx` | error | a public series a model reads is absent | add it to the market data |
| `no_strategy_index` | error | a strategy's funds cannot run above Tier 3 | add the strategy's index |
| `short_history` | error | the held-out windows leave too little to train on | more history, or wait |
| `size_in_several_currencies` | warning | revenue is in more than one currency; the multiples model's size input is not converted | deliver revenue in one currency where currencies differ widely in value |
| `no_reporting_lag` | warning | NAVs "known" on the day they describe | establish real knowledge dates; a backtest without them overstates accuracy |
| `very_late_nav`, `flow_known_early` | warning | unusual knowledge dates | check the source |
| `series_starts_late`, `series_ends_early` | warning | public series shorter than the fund history | extend them if possible |
| `leakage_untestable` | warning | too few valuation dates for the leakage test | report says so |
| `no_stakes` | warning | funds can be valued, stakes cannot | add stakes and their accounts |

The report also shows coverage, the tier each fund can reach, every public series the
models read, and every frozen cut-off against this data ("required return for buyout: 12
trades, needs 50, so fallback").

**Decision 1: review the data audit** (an item of the completion checklist: data audit
delivered and reviewed).

## 5. Fit

```
python train.py --data data/<dataset>
```

checks the freeze, runs the data audit and then the fit, stopping at the first failure. It
is the same as `friction check-data` followed by:

```
friction fit --data data/<dataset> --out runs/<dataset>
```

Stages: data check, walk-forward of every candidate model over the training and validation
windows, the selection rules, composition and band calibration, Layer 2 labels, Layer 2, the
saved state, the validation report, and the model evaluation. An interrupted fit resumes at
the stage it stopped in; `--fresh` starts again. The test window (the most recent two years) is locked: nothing
the fit uses was known after it opens. On the large synthetic profile the walk-forward takes
about 1.5 hours and the Layer 2 labels about as long again.

Read `runs/<dataset>/validation-report.md`: what the rules chose and why, the emitted model
on validation against every truth, where it stands against the acceptance thresholds, Layer
2's trades and choices, and how many specifications were tried.

Read `runs/<dataset>/model-evaluation.md` beside it (every setting it uses
is in `config/ml.yaml` and `docs/reference/model-cards.md`):

- **Challengers eligible for adoption**: a tuned setting, a classifier, a feature list, a
  target or a scaling that beat the frozen choice on validation by the frozen rule (D-35,
  D-37). None is adopted automatically.
- **What could not be tested**, and why (a table absent, too few rows or positive cases).
- The emitted fund model in sample against out of sample, and its confusion matrices:
  direction since the last report, band (with Kupiec and Christoffersen), flags, regime.
- The fund-level benchmark (D-34) and the replicating portfolio of listed strips (D-42),
  each against the emitted model and B2.
- The factor regressions with ADF, KPSS, Jarque-Bera, Ljung-Box, Breusch-Pagan and VIFs.
- Each company model rung in sample, k-fold and on validation; the hyperparameter search;
  SHAP values of the chosen rung (`runs/<dataset>/shap/`); and the challengers to the frozen
  design: the full company feature list, EV/EBITDA for profitable companies and
  quantile-transformed level features (D-38 to D-40).
- Layer 2's required-return models, and the same models with further features
  (D-41); the five classifiers with ROC-AUC, Brier skill and confusion matrices.
- Every diagnostic test, Holm-adjusted together.
- The sensitivity of price to required return and exit timing, per strategy (D-43).
- Plots, in `runs/<dataset>/model-evaluation-plots/`: band coverage, error curves, error in
  and out of sample, classifier calibration and the sensitivity surfaces. Every value
  plotted is also in a table of the report.

On the small synthetic profile `train.py` takes about 12 minutes, 7 of them the evaluation
stage. Its largest part is the hyperparameter search (715 company-periods, every range in
`config/ml.yaml`), which grows with the rows of each company table and runs once per fit.

`docs/guides/machine-learning.md` explains each technique in these reports, and
`docs/guides/evaluation-rubric.md` is the checklist for scoring them.

**Decision 2: review the validation report and the model evaluation before opening the
test window.** Adopting an eligible challenger is decided here: a logged decision, a
re-freeze and a fresh fit. Nothing about the model may change after this point without a
logged decision, a re-freeze and a new fit.

## 6. The final report

```
friction final-report --run runs/<dataset> --open-test-window
```

Opens the test window, once. The opening is recorded before anything is computed; later
calls only re-render the saved results. `--no-ablations` skips the ablation walk-forwards
(each about as long as a fit's walk). It writes `runs/<dataset>/results-report.md`: section
11 thresholds on the test window, every model against every truth, normal and stress
periods, exits, the multiples model, Layer 2 on test-window trades, ablations, and the
"Done means" list. It also writes `model-evaluation-test.md`: the measures of the model
evaluation on the test window, with every company, factor, Layer 2 and classifier model
refitted on what was known before it.

**Decision 3: review the results report** against `docs/guides/evaluation-rubric.md`, with `logs/assumptions.md`,
`logs/decisions.md`, `logs/findings.md` and the run's `intake-log.md`.

## 7. Value stakes

```
friction value --run runs/<dataset> --at 2024-12-31T21:00:00+00:00
```

writes one record per stake (`.jsonl`, every field of the output record) and a one-line
summary per stake (`.csv`) under `runs/<dataset>/valuations/`. `--data` points at a newer
dataset folder for live use; `--stake` limits it to given stakes. The code must be the code
the run was fitted with.

## 8. Score the kept records as truths arrive

Keep every file under `runs/<dataset>/valuations/`. Once newer data holds NAVs or trades
dated after those records:

```
friction scorecard --records runs/<dataset>/valuations --data data/<newer dataset>
```

writes `runs/<dataset>/scorecard/scorecard.md`: the acceptance thresholds on the last 8
quarters and since the first record, by strategy, tier and period; four triggers; and the
trades of stakes on record against the bid and ask that stood when they traded. A record is
scored against a NAV when it was valued on or before the NAV's date, at most 7 days earlier,
and before the NAV was known. So value the stakes at each quarter end, at least.

`--other <name>=<answers.csv>` scores another valuer's answers on the same events, and
`--cutoff <name>=<time>` leaves out its answers up to the end of its training data. The
file's columns and what the scores mean are in
[../guides/evaluation-rubric.md](../guides/evaluation-rubric.md), Uses 2 and 3. Nothing is
sent anywhere: the answers are a file someone supplies.

## Rules

- Real data and runs never enter the repository: `data/` and `runs/` are ignored.
- Never edit `src/` or `config/` between the freeze and the final report. `friction fit`
  refuses real data on changed code.
- Every assumption, imputation and design decision goes in the logs, with its reason.
