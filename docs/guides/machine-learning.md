# Machine learning: the techniques and how to use them

This guide is for the day real data arrives. It names every statistical and
machine-learning technique in the model, the job each one has, the data it needs, how to
run it and how to read what it reports.

All of it is already written and tested on synthetic data. None of it has seen real data.
Using it needs no new code: one command fits every model below and writes the reports.

Related documents:

- [ideal-data.md](ideal-data.md): the data to obtain.
- [evaluation-rubric.md](evaluation-rubric.md): how the fitted models are judged, at first
  and as new data keeps arriving.
- [../reference/training-runbook.md](../reference/training-runbook.md): the commands, step by step.
- [../reference/model-cards.md](../reference/model-cards.md): every setting of every model.
- `config/ml.yaml`: the settings themselves, the ranges searched and the cut-offs.

## 1. Five rules every technique follows

The code enforces these. They are the reason a good score can be believed.

1. **Only what was known.** Every record carries the moment it became available. A model
   fitted or scored at time *t* reads nothing that became known after *t*. A test fails if
   any feature does.
2. **Time order.** The most recent 8 quarters are the test window, opened once at the end.
   The 8 quarters before them are the validation window. Everything earlier is training.
   One quarter is left out after each boundary. Models are refitted every quarter on what
   was known then ("walk-forward").
3. **No company or manager on both sides.** Cross-validation uses 5 folds. Company models
   keep each company wholly inside one fold. Fund and trade models keep each manager
   wholly inside one fold. Otherwise a model can score well by remembering a company
   instead of learning a pattern.
4. **Simplest first.** Models are tried from the simplest to the most complex. A model
   replaces the one before only if it *beats* it on held-out data. "Beats" has one meaning
   everywhere: a one-sided Diebold-Mariano test with p below 0.05 **and** a mean absolute
   error at least 2% lower.
5. **Settings are frozen.** Every setting was fixed before any real data. Tuned settings
   and alternative designs are fitted beside the frozen model as *challengers* and
   reported. None is adopted automatically (section 7).

Every specification that is fitted on validation data is counted in the run's
`spec_trials.jsonl`, and the reports state the count. With enough tries something always
looks significant by luck.

## 2. How to run it

```
uv run friction freeze --verify                      # code and settings match the frozen specification
uv run friction ingest --mapping mappings/<source>.yaml --raw <raw folder> --out data/<dataset>
uv run friction check-data --data data/<dataset>     # the data audit
uv run python train.py --data data/<dataset>         # fits everything in this guide
```

`train.py` writes two reports to `runs/<dataset>/`:

| File | Holds |
|---|---|
| `validation-report.md` | How the emitted model scored on the validation window against each baseline and each acceptance threshold |
| `model-evaluation.md` | Every technique in this guide: in sample against out of sample, the ladders, the search, the classifiers, the diagnostic tests, the challengers, and plots |

After those two reports are reviewed, and only then:

```
uv run friction final-report --run runs/<dataset> --open-test-window
```

opens the test window once and writes `results-report.md` and `model-evaluation-test.md`.

Once the model is in use, `friction value` writes the records and `friction scorecard`
scores the kept ones against the NAVs and trades that arrive later
([evaluation-rubric.md](evaluation-rubric.md), Use 2).

On the small synthetic dataset (30 funds) `train.py` takes about 12 minutes. On the large
one (300 funds) the walk-forward alone takes about 1.5 hours and the price-layer labels
about as long again. The hyperparameter search grows with the number of company rows.

## 3. The techniques

### 3.1 Preparing the data

Nothing here is run by hand. It happens inside the fit.

| Technique | What it does here |
|---|---|
| Point-in-time joins | Lines each NAV, mark or trade up with the market data known on that date |
| Log transform | Values, multiples and cap rates are predicted in logs, so an error is a percentage and large companies do not dominate |
| Standardisation | Puts inputs on one scale inside the penalised linear models and the networks. Trees do not need it |
| Quantile transform | Reshapes level features (size, yields) to a normal distribution. Tested as a challenger against plain standardisation |
| Median imputation with a missing flag | Keeps a row that lacks a field: the gap is filled with the training median and a 0/1 column records that it was missing. The median is taken inside each training fold |
| Outliers kept | Extreme values are often true and are not deleted. They are capped only inside linear models and networks |
| Stationarity tests (ADF, KPSS) | Check each series before a time-series regression, so two trending series are not mistaken for a relationship. Needs 20 observations |

### 3.2 The models behind fair value (Layer 1)

These produce the value the model emits.

| Technique | Job | Least data | With less |
|---|---|---|---|
| Return unsmoothing (Getmansky, Lo and Makarov; Geltner as fallback) | Undo the smoothing in reported NAVs, to recover true volatility and market sensitivity | 40 reported quarterly returns per strategy | The strategy takes weights pooled over all strategies; below that overall, no unsmoothing |
| Dimson lagged-beta regression with HAC standard errors | Each fund's sensitivity to public factors, including the part that shows up in later quarters | 12 quarters for a fund's own betas | The fund takes its strategy's pooled betas |
| Panel regression and hierarchical Bayesian regression | Benchmarks for the Dimson estimate. Reported, not used | as the Dimson regression | not fitted |
| State-space model with a Kalman filter | Fuses the reported NAV, public markets and the holdings value into one live estimate with a variance | One reported NAV and the strategy's index | The fund is valued from its peer cohort (Tier 3) |
| MIDAS regression | A simpler nowcast from the strategy index's last six monthly returns, which the filter is expected to beat. Benchmark only | Reported quarterly returns and the strategy's index | not fitted |
| Comparable mark-forward and strategy sub-models | Revalue each holding from its listed comparables, or by its strategy's own method (multiples, last round, loan pricing, discounted cash flows, income over cap rate) | The Tier 1 fields of the holding ([ideal-data.md](ideal-data.md), section 4) | The holding's share of NAV runs top-down |
| Manager marking effects, shrunk to the strategy mean | How far each manager's marks sit from what its exits fetched | 5 exits per strategy | Marks are taken at face value |
| Merton structural model | Values a levered company's equity as an option on its enterprise value, and gives the probability that the value stays above the debt | The holding's mark, its net debt and its comparables' volatility | Net debt is taken as zero and the holding's record lists it as imputed |
| Conformal calibration, adaptive over time | Sets the width of the 80% band so that it holds the truth 80% of the time | 30 known truths; 50 per strategy-and-tier group | Until 30, the model's own band, flagged; a small group shares pooled scores |

### 3.3 The models behind price (Layer 2)

| Technique | Job | Least data | With less |
|---|---|---|---|
| Cash-flow pacing model | Projects the calls and distributions still to come | 40 reported quarters per strategy | Default pacing settings |
| Root-finding (Brent's method) | Solves for the price given a required return, and for the return a past trade implied. The implied returns are the training labels | One trade with its reference NAV date | No labels |
| Rule-based required return | The fallback: a formula on published secondary pricing and credit spreads | None | Always available; status at best `wide_band` |
| Hierarchical Bayesian regression (NumPyro, NUTS sampler) with a Heckman selection term | Learns the required return by strategy and vintage, with slopes that may only push one way. The selection term corrects for which funds trade at all | 50 labelled trades per strategy | The fallback for that strategy |
| Gradient boosting and a neural network on trades | Challengers to the hierarchical model | 2,000 labelled trades each | Not fitted |
| Markov regime switching (two states) | The probability that credit markets are in a stressed state, used as a feature. Only the probability known at the time is used | Month-end high-yield spreads | Feature absent |
| Listed private-equity vehicles | Their discount to NAV is a daily stress signal and a second market to learn from | Vehicle prices and published NAVs | Feature absent |

A learned required-return model is used for a strategy only if it beats the fallback on
that strategy's own validation trades.

### 3.4 The model ladder

The ladder is used wherever a value is predicted from features across many companies or
properties: the enterprise-value multiple of buyout and growth holdings (log EV/revenue),
the cap rate of real estate, and the fund-level benchmark. Every rung is fitted; the
simplest one that is not beaten is kept. The choice is made again every 4 quarterly fits.

| Rung | Technique | Frozen setting | What to expect |
|---|---|---|---|
| 1 | Sector-and-period median | none | The rule practitioners use. The benchmark for every rung above |
| 2 | Ordinary least squares | none | Transparent; coefficients unstable when inputs move together |
| 3 | Ridge, lasso, elastic net | Penalty chosen by inner cross-validation on standardised inputs | Ridge copes with correlated inputs; lasso shows which inputs matter |
| 4 | Decision tree | 20 rows per leaf | Expected to lose. A diagnostic for variance |
| 5 | Bagging, then random forest | 50 trees with 10 rows per leaf; 200 trees with 5 rows per leaf | Lower variance than one tree |
| 6 | Gradient boosting (LightGBM) with monotonic constraints | 400 rounds, learning rate 0.05, median (pinball) loss | The expected winner on tables of this size. A constrained input can only push the way economics allows |
| 7 | Feed-forward neural network (Keras) | Layers of 64 and 32, ReLU, dropout 0.1, L1 and L2 penalties, Adam, MAE loss, early stopping, 5 seeds averaged | Joins only with 10,000 rows or more |
| 8 | Stack of rungs 6 and 7 | Their average | Only if their errors are weakly correlated (below 0.7) |

**Least data:** 200 company-periods for the multiples ladder and 200 property observations
for the cap-rate ladder. With fewer, holdings get no independent revaluation.

**Where to read it:** section 4 of `model-evaluation.md`. One row per rung, with its error
in sample, across the 5 folds (mean and spread) and on the validation window.

### 3.5 Hyperparameter search

The frozen settings in the table above were fixed before data. The search tests whether
other settings would have done better.

- **Ranges:** `search.space` in `config/ml.yaml`, for the tree, bagging, forest, boosting
  and network rungs. Each range is written from the simplest value to the most complex.
- **Method:** a full grid when a rung has at most 60 combinations; otherwise 40 random
  draws with a fixed seed.
- **Scoring:** nested cross-validation. Each setting is scored on 3 inner folds inside
  each of 5 outer folds, all grouped by company, so the score of the winner is honest.
- **Choice:** the one-standard-error rule. Of the settings within one standard error of
  the best, the simplest wins.
- **When:** once per fit, at the start of the test window, on the training window.

**Where to read it:** the "Hyperparameter search" table in section 4. It shows the frozen
setting, the tuned one, both nested errors, both validation errors and whether the tuned
setting is eligible.

### 3.6 Classifiers

Five yes-or-no questions, each answered with a calibrated probability.

| Task | One row is | Positive when | Compared with |
|---|---|---|---|
| `write_off` | a holding's mark | written off within 4 quarters | Merton default probability |
| `exit` | a holding's mark | sold within one quarter (any exit but a write-off) | base rate |
| `non_accrual` | a loan report | goes on non-accrual within 4 quarters | rate by grade |
| `down_round` | a venture round | the next round prices below this one | base rate |
| `fund_trades` | a fund at quarter end | its interests trade in the next quarter | the Heckman logit |

- **Models:** base rate, logit, penalised logit, decision tree, bagging, random forest,
  gradient boosting, and a network with 10,000 rows or more. Same simplest-first rule,
  judged on Brier loss.
- **Rare outcomes:** class weights by default. SMOTE is the alternative
  (`classifiers.imbalance`); it resamples inside training folds only, never the rows a
  model is scored on.
- **Calibration:** Platt scaling while the rarer class has fewer than 250 rows, isotonic
  regression above. Fitted on inner folds.
- **The call:** a probability above the training base rate is called positive. For rare
  events a cut-off of one half would call almost nothing positive.
- **Reported:** in the report, ROC-AUC, Brier skill and balanced accuracy for every rung
  in cross-validation and on validation, the chosen rung's confusion matrix and a
  calibration plot. Precision, recall, F1, precision-recall AUC and the calibration
  table are in `model-evaluation.json`.
- **Least data:** 200 training rows and 20 positive cases from 20 different companies (or
  managers). Repeated reports of one default count as one event. With fewer, the task is
  reported as "not testable" with its counts.

Classifier probabilities are reported. They are not used in any valuation.

### 3.7 Checking the models

| Check | What it shows | Where |
|---|---|---|
| In sample against out of sample | Error on the rows a model was fitted on, on each fold, and on the validation window. A model whose in-sample error is more than 25% below its out-of-sample error is flagged as overfitted | sections 1, 3, 4, 5 |
| Confusion matrix: direction | Did the model call the fund's value up, flat (within 1%) or down since the last report, against what happened | section 1 |
| Confusion matrix: band | Did the truth fall below, inside or above the 80% band. Kupiec tests whether misses are as frequent as stated; Christoffersen tests whether they cluster | section 1 |
| Confusion matrices: flags, regime | Do records flagged `wide_band` carry the large errors; were stressed periods called | section 1 |
| Jarque-Bera, Ljung-Box, Breusch-Pagan | Residuals of the factor regressions: normal, free of autocorrelation, of even variance | section 3 |
| Variance inflation factors | Inputs that move together; above 10 is flagged | section 3 |
| Holm adjustment | Every diagnostic p-value is adjusted together, at the 5% level, so that many tests do not produce false alarms | section 7 |
| Leakage test | Whether public information known at the valuation time predicts the model's error. If it does, a counterparty could trade against the price. Needs 20 distinct valuation dates | `validation-report.md` |

The acceptance thresholds are in `config/thresholds.yaml`: mean absolute error at most
0.80 of the index roll-forward baseline (B2), a mean signed error not significantly
different from zero, 80% band coverage between 77% and 83%, and a leakage test that is
not significant.

### 3.8 Explaining a value

- **SHAP values**, for each prediction of a tree, ensemble or network rung: how much each
  input moved it. Exact for trees, kernel SHAP for the network. Written to
  `runs/<dataset>/shap/`. A linear rung needs none: its coefficients are the explanation.
- **Attribution** on every valuation record: the change since the last record split into
  cash flows, public markets, holdings news, currency, fees and carry, and a residual.
- **Monotonic constraints** in the boosted models and the required-return model.
- **Sensitivity surfaces:** price as a percentage of fair value over a grid of required
  returns (6% to 24%) and exits moved up to two years earlier or later. Section 8.

### 3.9 Challengers and cross-checks

Each is fitted beside the frozen design on the same rows. None changes an emitted value.

| Challenger | What differs | Least data |
|---|---|---|
| Full company feature list | 16 further features: growth acceleration, margin trend, leverage, interest cover, cash conversion, burn rate, runway, market and rate betas, and others | as the multiples ladder |
| EV/EBITDA target | Predicts log EV/EBITDA for profitable companies instead of log EV/revenue | 200 profitable company-periods |
| Quantile-transformed levels | The linear and network rungs with level features quantile-transformed | as the ladder |
| Huber loss | A value in the network's search range, for when MAE trains unstably | as the network rung |
| Further required-return features | Concentration, manager track record, marking conservatism, stake size, financial conditions, secondary volume | 40 labelled trades |
| Fund-level benchmark | The ladder predicting each fund's return since its last NAV. Never adopted: its target is the reported NAV, which is smoothed | 200 pairs of NAVs |
| Replicating portfolio of listed strips | Values a fund from its age, commitment and public markets alone, reading no NAV. A cross-check on the level | 8 funds that have completed each year of fund age, out to 10 years |

## 4. What to read, in order

1. **`data/<dataset>/audit/check-data.md`** (the data audit). It lists every cut-off
   above against this dataset, for example "required return for buyout: 12 trades, needs 50, so fallback".
   This says, before any fit, which techniques will run.
2. **`validation-report.md`.** The emitted model against the baselines and the
   thresholds, and how many specifications were tried.
3. **`model-evaluation.md`,** top of the file:
   - *Challengers eligible for adoption*: what beat the frozen choice.
   - *What could not be tested*: each with the count it had and the count it needs.
4. **The sections,** looking for three things:
   - `overfit: yes` on the rung that was chosen. An overfitted rung that was not chosen
     is expected (a deep tree always is) and harmless.
   - A chosen rung far up the ladder on few rows. The rule guards against it, but check
     the fold spread: a wide spread means the ranking is fragile.
   - Diagnostic tests that fail after the Holm adjustment.

A result on a small sample is weak evidence in either direction. The example in
[reports/evaluation-small-seed7](../../reports/evaluation-small-seed7/) shows one eligible
challenger that is an artifact of the synthetic generator (F-29).

## 5. Data volumes at a glance

| To run | Rows needed |
|---|---|
| Any fit at all | 30 quarters of NAV history |
| A fund's own factor betas | 12 quarters of that fund |
| Unsmoothing and pacing per strategy | 40 reported quarters in the strategy |
| Band calibrated per strategy and tier | 50 known truths in the group |
| Leakage test | 20 distinct valuation dates |
| Multiples ladder; cap-rate ladder | 200 company-periods; 200 property observations |
| Network rung of a ladder or a classifier | 10,000 rows |
| A classifier | 200 rows, 20 positive cases from 20 companies or managers |
| Isotonic calibration of a classifier | 250 rows of the rarer class |
| Learned required return, per strategy | 50 labelled trades |
| Boosted or network required return | 2,000 labelled trades |
| Manager marking effects | 5 exits per strategy |
| Fund-level benchmark | 200 pairs of NAVs |

## 6. When a technique reports "not testable"

It means the data was short of a cut-off in section 5, and the report gives both counts.
There are two responses: obtain more of that data and fit again, or accept that the
technique does not run. Lowering a cut-off to make something run is a change to the frozen
specification and follows section 7.

## 7. Adopting a challenger

A challenger marked eligible is a candidate. Adopting one is a deliberate decision,
taken after the validation reports and **before** the test window is opened.

1. Record the decision and its reason in `logs/decisions.md`.
2. Make the change. A tuned setting is a change to the rung's values under `ladder` in
   `config/ml.yaml`. A feature list, a target or a scaling is a change to the model code,
   which is larger: the files frozen in the first version may change only by a decision
   recorded in `tests/test_freeze_lineage.py`.
3. Keep the record of the freeze being replaced, then freeze again under a new label
   and regenerate the documents:

   ```
   cp config/frozen.yaml docs/spec/frozen-v<N-1>.yaml
   uv run friction freeze --label spec-frozen-v<N>
   uv run friction spec-doc
   uv run friction model-docs
   make check
   ```

4. Fit again from scratch: `uv run python train.py --data data/<dataset> --fresh`.
5. Review the new reports. Only then open the test window.

Adopting several challengers at once makes it impossible to say which one helped. Adopt
one, or record why several belong together.

## 8. Rules for whoever runs it

- Do not edit `src/` or `config/` between the freeze and the final report. `train.py`
  refuses real data on changed code.
- Do not open the test window to "have a look". It is recorded the first time and cannot
  be reopened as new.
- Do not choose a model by its test-window score. That turns the test window into a
  second validation window and leaves nothing honest to report.
- Do not delete outliers or fill gaps by hand in the data. The intake keeps a gap empty
  and the models flag it.
- Do not use a neural network on fund-level tables. A few hundred funds with four
  observations a year cannot support one; the 10,000-row and 2,000-trade gates enforce it.
- Keep every assumption in `logs/assumptions.md` and every change in `logs/decisions.md`,
  with the reason.
