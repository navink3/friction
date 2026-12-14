# Evaluation rubric: judging any valuer, at acceptance and continuously

This rubric says how a valuation model is judged: what to look at, where to find it, and
what counts as a pass. It has three uses.

1. **Acceptance.** The first time the model is trained on real data: is it fit to use?
2. **Continuous evaluation.** Every time market, fund or company data arrives afterwards:
   is it still fit to use?
3. **Outside valuers.** If an open-source or frontier model is asked to value the same
   stakes beside our model as a sense check: is that second opinion worth having?

The same tests apply in all three. A *valuer* here is anything that, given only what was
known at a moment, returns for a stake a fair value, an 80% band around it and, where it
prices, a bid, mid and ask. Our model is one valuer. The baselines are others. An outside
model is another.

It was written on 12 Dec 2026, before any real data, so that the standard cannot bend to
the result. It has two kinds of criterion:

- **Frozen.** A threshold from `config/thresholds.yaml` or `config/cutoffs.yaml`, fixed
  with the specification. The reports decide these themselves.
- **Review.** A level this rubric sets where the specification has no threshold. It is
  the reviewer's judgement made explicit. Changing one after the data has been seen is
  recorded in `logs/decisions.md`, like any other change.

Related: [machine-learning.md](machine-learning.md) explains each technique;
[ideal-data.md](ideal-data.md) the data;
[../reference/training-runbook.md](../reference/training-runbook.md) has the commands.

## Terms

- **Truth.** Value is seen only when a NAV is reported, a holding is sold or a stake
  trades. A valuer is scored at those moments, on the estimate that stood immediately
  before. Three truths are used and all are reported: exit proceeds (the cleanest), the
  next reported NAV adjusted for cash flows (smoothed, so biased), and trade prices (for
  price only).
- **B2.** The baseline that rolls the last NAV forward with the strategy's public index.
  B0 and B1 are simpler baselines.
- **Beats.** One meaning everywhere: a one-sided Diebold-Mariano test with p below 0.05
  and a mean absolute error at least 2% lower. Two valuers neither of which beats the
  other are a tie.
- **Scores.** Each criterion is **pass**, **concern**, **fail** or **not testable**. "Not
  testable" means the data was short of a cut-off and the report gives both counts. It is
  not a pass.

---

# Use 1. Acceptance

1. Run `train.py`. Score Part A, and Parts C to I on the **validation** reports
   (`validation-report.md`, `model-evaluation.md`).
2. Decide on any challenger (Part I). Adopting one means a new freeze and a fresh fit,
   and this step starts again.
3. Open the test window with `final-report`. Score Parts B to H on the **test** reports
   (`results-report.md`, `model-evaluation-test.md`). These scores are the result.
4. Fill in the scoring sheet and record the verdict.

The test window is opened once. Nothing may be changed in response to a test-window score;
if a score is bad, the finding is that the model is not good enough yet.

## Part A. Is the evaluation itself valid?

Every item must pass. If one fails, the scores below mean nothing: fix it and fit again.

| | Criterion | Where | Pass when |
|---|---|---|---|
| A1 | The code is the frozen code | `pe-model freeze --verify`; the first lines of both reports | The command prints `matches the frozen specification`, and both reports name the same specification hash and frozen label |
| A2 | The tests pass on that code | `make check` | All pass, including the tests that fail if any feature reads a record from the future |
| A3 | The data audit is clean and was reviewed | `data/<dataset>/audit/check-data.md` | No errors. Every warning is resolved, or accepted in writing with the reason |
| A4 | Knowledge dates are real | the audit; `data/<dataset>/intake-log.md` | No `no_reporting_lag` warning. Every knowledge date set by a lag rule is listed in the intake log and in `logs/assumptions.md` |
| A5 | The test window was opened once, after review | the header of `results-report.md` | It states one opening time, later than the review of the validation reports |
| A6 | The number of specifications tried is stated | "Specifications tried" in both reports | A count is given |
| A7 | The fit repeats | a second `train.py --fresh` on the same data | It writes an identical `model-evaluation.md` |
| A8 | The logs are complete | `logs/assumptions.md`, `logs/decisions.md`, `logs/findings.md`, the intake log | Every assumption, imputation and change since the freeze has an entry with its reason |

## Part B. Fair value against the frozen thresholds

All frozen. Read them from "Acceptance thresholds" in `results-report.md`, which prints
each result, its threshold and whether it was met. The criteria are numbered T1 to T6.

| | Criterion | Pass when |
|---|---|---|
| T1 | Accuracy | Mean absolute error at most 0.80 of B2's |
| T2 | No systematic bias | Mean signed error not significantly different from zero (p at least 0.05) |
| T3 | Honest bands | The 80% band holds the truth between 77% and 83% of the time |
| T4 | No predictable error | The leakage test is not significant (p at least 0.05) |
| T5 | Realised leakage | Lower than under B2 with the same simulated flows |
| T6 | Quality of the quantiles | Pinball loss below a quantile baseline. **Not decided by the report today:** the baselines emit no quantiles, so there is nothing to compare with. The model's own pinball loss is in `final-results.json` (finding F-31) |

T2 and T4 need 20 distinct valuation dates. A two-year window of quarter-end NAVs has
fewer, so the report decides them over every out-of-sample estimate of the walk-forward
and says so.

The leakage test (T4) asks whether public information known at the valuation time
predicts the valuer's error. If it does, someone can trade against the price, and the
holders who stay pay for it. It matters more than accuracy.

## Part C. Is the fair-value result robust?

All review. A valuer can meet every threshold on average and still fail where it matters.

| | Criterion | Where | Pass | Concern | Fail |
|---|---|---|---|---|---|
| C1 | The same answer on every truth | "Every model on the test window, against every truth" | The model's error is below B2's against the reported NAV, the unsmoothed NAV and the unsmoothed NAV with manager effect | Below on some, above on others | Above on all three |
| C2 | Exits, the cleanest truth | "Holdings": exits against the model and the manager's mark | With 10 exits or more: the model's error is below the mark's one and two quarters before the exit | Below at one of the two | Above at both |
| C3 | Bands hold group by group | Band table by strategy, tier and period in `model-evaluation-test.md`, section 1 | Kupiec p at least 0.05 overall and in every group with 50 events or more; Christoffersen p at least 0.05 | One group fails | The overall test fails, or two or more groups fail |
| C4 | Stress periods | The `period` rows of the same table and of "The emitted model by group" | The band holds (Kupiec p at least 0.05) in every stress period present | A stress period has fewer than 50 events, so its band cannot be judged | The band fails in a stress period |
| C5 | Not overfitted | `model-evaluation.md`, section 1, "In sample against out of sample" | `overfit: no` on every row | `yes` against one truth only | `yes` against the selection truth |
| C6 | Direction | Direction matrix, section 1 | The model's balanced accuracy is above B2's | Equal to within 0.02 | Below B2's |
| C7 | Flags mean something | Flags table, section 1 | Records flagged `wide_band` have a higher mean absolute error than `tradeable` ones | No difference | Lower |
| C8 | Every signal earns its place | "Ablations" in `results-report.md` (run `final-report` without `--no-ablations`) | Removing each signal in turn raises the error | Removing one changes nothing: a candidate to cut | Removing one lowers the error |

If no stress period falls inside the test window, score C4 on the whole walk-forward and
write that down. Record each period's realised leakage beside the score. A model that
works only in calm markets fails when liquidity is wanted.

C1 exists because of finding F-25: in rehearsal the model beat B2 against the proxy truth
that real data allows and lost against the planted truth. Agreement across truths is the
only defence real data offers.

## Part D. Company models

Review, from the holdings-level tests. Read "Holdings" in `results-report.md` and
section 4 of the model evaluation. D1 to D5 are printed for the multiples model. For the
cap-rate model the reports print the ladder table only: score D6, and note whether its
chosen rung's validation error is below the median rule's.

| | Criterion | Pass | Concern | Fail |
|---|---|---|---|---|
| D1 | Beats the rule practitioners use | Out-of-sample R² against the sector-and-period median is positive, on all rows and on private deals alone | Positive on all rows only | Not positive |
| D2 | Not one lucky period | The cumulative error difference rose in more than half of the quarters | In about half | In fewer than half |
| D3 | Tails | The truncated standard deviation is below the median rule's at every truncation level | Below from 10% truncation upward only: the core is sound and the tails fail | Above in the core |
| D4 | By size, sector and profitability | The model's error is below the median rule's in every group of 10 rows or more | Above in one group | Above in several |
| D5 | Companies it has never seen | Error on unseen companies below the median rule's | Tie | Above: the model is remembering companies |
| D6 | The chosen rung | Chosen by the beaten rule and not flagged `overfit` | Flagged, with a narrow spread across folds | Flagged, with a wide spread |

Expect small companies to price worst (D4). That alone is a concern, not a fail.

## Part E. Price

Review. Read "Layer 2 on test-window trades" in `results-report.md`. With fewer than 10
trades in the window, E1 to E3 are not testable.

Coverage on a few trades is noisy, so E1 and E2 allow two standard errors around the
target. For *n* trades the allowed range is the target plus or minus 2 × √(p(1−p)/n):

| Trades | 80% band may cover | Bid-to-ask may cover |
|---|---|---|
| 25 | 64% to 96% | 30% to 70% |
| 50 | 69% to 91% | 36% to 64% |
| 100 | 72% to 88% | 40% to 60% |
| 400 | 76% to 84% | 45% to 55% |

| | Criterion | Pass | Concern | Fail |
|---|---|---|---|---|
| E1 | The 80% price band is honest | Coverage inside the range above | Outside by less than one more standard error | Further outside |
| E2 | Bid and ask are honest | Half of trades fall between bid and ask, inside the range above | Outside by less than one more standard error | Further outside |
| E3 | A learned model earns its place | The "selected" row's errors are at or below the "fallback only" row's | Above by less than 2% | Above by 2% or more |
| E4 | Fallback prices are marked | In the valuation records (`pe-model value`), every price from the fallback has status `wide_band` or `halt` | | Any is `tradeable` |
| E5 | Sensitivities make sense | In section 8 of the model evaluation, price falls as the required return rises, for every strategy | | It rises anywhere |

## Part F. Classifiers

Review. Section 6 of the model evaluation, one score per task. Classifier probabilities
are reported and never used in a valuation, so a fail here does not block a verdict. It
means that probability should not be quoted.

| | Criterion | Pass | Concern | Fail |
|---|---|---|---|---|
| F1 | Better than its benchmark | Eligible against its benchmark by the beaten rule on validation, and Brier skill still positive on the test window | Brier skill positive on both windows, not eligible | The base rate was chosen, or Brier skill is zero or negative on the test window |
| F2 | Ranks cases | ROC-AUC above 0.5 on both windows, and above the benchmark's | Above 0.5, not above the benchmark's | At or below 0.5 |
| F3 | Probabilities can be read as numbers | In the calibration plot (`calibration.png`; its numbers are in `model-evaluation.json`), observed rates rise with predicted probability | Rise, with one bin out of order | No relationship |
| F4 | Finds the cases | The confusion matrix shows more than half of the positive cases called | Fewer than half | None |

## Part G. Diagnostics of the factor model

Review. Sections 3 and 7 of the model evaluation.

| | Criterion | Pass | Concern | Fail |
|---|---|---|---|---|
| G1 | Series are stationary | "unit root: none" for every strategy | One factor in one strategy | Several |
| G2 | Inputs do not move together | Largest variance inflation factor below 10 | 10 or above in one strategy | In several |
| G3 | Residuals | No Ljung-Box or Breusch-Pagan rejection after the Holm adjustment | Rejections in one strategy. The standard errors already allow for both | In most strategies |
| G4 | Normal residuals | No Jarque-Bera rejection | Rejections. Expected for venture (F-07); the band calibration makes no normality assumption | |

## Part H. Records and controls

Frozen behaviour; the check is that it held on real data. Write records with
`pe-model value --run runs/<dataset> --at <moment>`.

| | Criterion | Pass when |
|---|---|---|
| H1 | Every record is complete | Each has all six attribution components, a data tier, a status, the model version and the specification hash |
| H2 | No jump without news | Valuing the same stakes twice at the same moment gives identical records |
| H3 | Stale funds are flagged | No fund whose last NAV is older than 200 days is `tradeable`; one older than 365 days has status `halt` |
| H4 | Peer-only funds are not tradeable | No Tier 3 stake has status `tradeable` |

## Part I. Challengers (before the test window is opened)

Review. For each entry under "Challengers eligible for adoption" in `model-evaluation.md`:

| | Question | Adopt only if |
|---|---|---|
| I1 | Is the sample large enough to believe? | The validation rows number in the hundreds, not the tens |
| I2 | Does it hold in cross-validation too? | Its k-fold error is also below the frozen design's |
| I3 | Is there a reason it should work? | The mechanism is one that holds for real companies. F-29 is an eligible challenger that was an artifact of how the synthetic data was built |
| I4 | Is it one change? | It is adopted alone, or the reason several belong together is written down |

An eligible challenger that fails any of these stays reported and is not adopted.

## Verdicts

**Fair value.** Decided on the test window.

| Verdict | When |
|---|---|
| **Accepted** | Part A passes; T1 to T5 are met; no fail in Part C |
| **Usable, with a stated limit** | Part A passes; T2, T3, T4 and T5 are met; T1 is missed but B2 does not beat the model; no fail in C3 or C4. The limit to state wherever the value is used: it adds an honest band and protection against leakage, and no accuracy over an index roll-forward |
| **Not accepted** | Anything else. In particular: bands that do not hold (T3), predictable error (T4), or B2 beating the model |

The middle verdict follows the selection rule of D-26: keep the model
where it ties B2 on error with lower realised leakage.

**Price.** Per strategy.

| Verdict | When |
|---|---|
| **Learned price** | 50 or more labelled trades; the learned model was selected; E1 to E5 pass |
| **Fallback price, wide band** | The fallback was selected, or E3 is not a pass; E4 and E5 pass |
| **Not quoted** | E4 or E5 fails, or the fair value under it was not accepted |

**Company models.** A model that passes D1 and D5 is used as the independent check on
manager marks. One that fails either is reported and not relied on.

---

# Use 2. Continuous evaluation

Acceptance is a judgement on the past. Once the model is live, every value it emits
before a truth arrives is a test that nobody could have tuned on. That record is better
evidence than any backtest, and it grows with every NAV, exit and trade. This part says
how to keep it and how to read it.

## The prospective record

Every valuation record is kept, never overwritten, with its moment, model version and
specification hash (the record carries all three). When a truth arrives, it is matched
to the value that stood at the date the truth describes. For a NAV dated 30 June and
received on 20 August, that is the last record valued on or before 30 June, at most 7
days earlier, and made before 20 August. A value made after 30 June is an estimate of a
later date and is not scored against that NAV. The matched pairs are the prospective
record. Nothing is ever removed from it: not a bad quarter, not a fund that failed.

```
uv run pe-model scorecard --records runs/<run>/valuations --data data/<newer dataset>
```

writes `scorecard.md`, `scorecard.json` and the matched pairs themselves
(`prospective-record.parquet`) beside the records. It fits nothing and changes no record.

## What is checked, and when

| When | Data arriving | Check | Criteria |
|---|---|---|---|
| Every delivery | Any | Ingest, then the data audit. Is every series current, every identifier mapped, every knowledge date real, every row in the currency and scale the models expect? Has a source's reporting lag changed? | A3, A4 |
| Every valuation run | Market data, daily | Records complete; no jump without news; stale and peer-only stakes flagged | H1 to H4 |
| When a NAV arrives | Fund data | Add the truth to the prospective record. Was it inside the band? | T3 |
| When an exit completes | Company data | Add it. Compare proceeds with the model's value and the manager's mark one and two quarters before | C2 |
| When a stake trades | Trades | Add it. Was the price inside the band, and between bid and ask? | E1, E2 |
| When a predicted outcome resolves | Company data | A write-off, a non-accrual, a down round: compare with the probability given | F1 to F4 |
| Quarterly, once most NAVs are in | All | The scorecard below, with the leakage test at its daily, weekly and quarterly horizons | T1 to T5, C1 to C4, C6, C7, E1 to E4 |
| Yearly, or on a trigger | All | Refit and repeat Use 1 on a new frozen version | everything |

## The quarterly scorecard

Score the criteria twice: on the last 8 quarters of the prospective record, and on all of
it since the model went live. Put both beside the acceptance scores. A level that was a
pass at acceptance and is a concern now is a drift, whatever its cause.

The two are not the same measurement. The backtest fits once a quarter, on what was known
a quarter before; the live model fits at the moment it values, so its fit is one quarter
fresher (finding F-33). Only the prospective record scores what was actually emitted.

Report every score by strategy, by tier, and for calm and stress periods separately, with
the number of events beside it. Thin evidence stays thin however often it is looked at.

## Triggers

Review levels. Each trigger names what happens next, so that the response is decided
before the bad quarter and not during it.

| Trigger | Level | Response |
|---|---|---|
| Predictable error | The leakage test is significant (p below 0.05) at any horizon | The most serious trigger: someone can trade against the price. Stop treating the affected stakes as tradeable until a refit clears it. This is a decision about use; the record's own status does not change |
| Bands drifting | Coverage of the 80% band outside 77% to 83% on the last 8 quarters, with Kupiec p below 0.05 | Between refits the band's width follows market volatility, but new truths enter its calibration only at a refit. Refit if the trigger holds for two quarters running |
| Bias | Mean signed error significant (p below 0.05) over 20 or more valuation dates | Find the cause before refitting: a changed reporting lag and a market regime look the same in this number |
| Accuracy lost | B2 beats the model on the last 8 quarters | The fair-value verdict drops to "not accepted" for the groups where it holds. Refit |
| Stress | A stress period begins | Score that period on its own from its first quarter. Do not wait for the yearly review |
| Data | A required series stops, coverage of NAVs falls, or a source's lag lengthens | Fix the feed first. A model scored on broken data tells nothing |
| New ground | Funds of a strategy, currency or vintage the model was not fitted on | They are valued from peers (Tier 3) with wide bands until a refit includes them |

One bad quarter is not a trigger unless it meets a level above. Changing the model
because a quarter looked wrong is tuning on the test set by another name.

## Refitting

- A refit is a new version: a logged reason, a new freeze label, a fresh fit on
  everything known at that date, and Use 1 again.
- The new version runs beside the old one for a quarter before it replaces it. It
  replaces it only if the old one does not beat it on the truths of that quarter and its
  own acceptance verdict is at least as good.
- The old version's prospective record is kept. A record of versions that were retired
  for poor scores is part of the evidence, not something to tidy away.
- The count of specifications tried carries on across versions. It never resets.

## What exists for this today

| Step | Today |
|---|---|
| Ingest and audit each delivery | `pe-model ingest`, `pe-model check-data` |
| Value stakes on newer data with the fitted model | `pe-model value --run <run> --data <newer dataset> --at <moment>` |
| Statuses for stale data and large market moves; a band whose width follows market volatility | In the model |
| New truths entering the band's calibration | Only at a refit |
| Refit and full reports on the longer history | `python train.py` |
| Matching kept records to NAVs and trades that arrive later; the thresholds T1 to T5 on the last 8 quarters and since the first record, by strategy, tier and period; four triggers (predictable error, bands, bias, accuracy) | `pe-model scorecard` (D-46). The baselines are valued at the same moments from what was known then |
| Exits against kept records (C2) | Not built: a record holds no holding-level value. Exits are scored at a refit, in the final report |
| The triggers for a stress period, a broken feed and funds on new ground | Read by a person from the data audit and the records |
| A schedule | Not built. The commands are run by hand |

---

# Use 3. Outside valuers

An open-source or frontier model may be asked to value the same stakes beside our model.
Its job is a sense check: a second opinion that was formed a different way. It is scored
by the same rubric, and by six further criteria that only an outside model needs.

## The rule of equal treatment

An outside valuer gets **the same information at the same moment** and must return **the
same output**:

- Input: only what the point-in-time store returns for that moment. Nothing later, and
  nothing typed in by hand.
- Output, for every stake: a fair value, its 10th and 90th percentiles and, if it prices,
  a bid, mid and ask. A valuer that gives no band can be scored on accuracy only and
  cannot be used where a band is needed.

Anything that meets the harness's interface (`FundValuer` in
`src/pe_model/backtest/interface.py`: a `fit` and a `value` that see one snapshot) is
scored by the same harness, on the same events, against the same truths and the same
baselines. Its scores for T1 to T5, C1 to C4, C6 and E1 to E2 then mean exactly what ours
mean. Parts D, F and G describe the inside of our model and do not apply.

## Further criteria for an outside model

| | Criterion | Pass when |
|---|---|---|
| K1 | It has not read the future | It is scored only on valuation dates after its training cut-off. A frontier model has read the financial press up to its cut-off, so a backtest before that date proves nothing: for such a model the only valid evidence is the prospective record of Use 2 |
| K2 | Its version is pinned | Every record names the exact model and version. A provider's update starts a new valuer with an empty record |
| K3 | It repeats | The same input five times gives values whose whole range lies inside its own 80% band. If it does not repeat exactly, the median of the five is its value and the range is reported |
| K4 | It always answers, in form | At least 99 in 100 requests return a value with an ordered band. A refusal or a malformed answer counts as a failure. It is never dropped from the score |
| K5 | It invents nothing | In a sample of 30 answers, every figure it cites is in the input it was given |
| K6 | The data may go there | The data licence allows sending the inputs to that model's provider. If not, only a model run on our own machines may be used. Nothing in this repository connects to a network today |

Also record, without a pass mark: the cost and the time per valuation, and the share of
stakes it declines to value.

## Is the second opinion worth having?

A second opinion earns its place in one of two ways.

| | Question | How to tell |
|---|---|---|
| K7 | Is it independent? | The correlation between its errors and our model's errors is below 0.7, the level the specification already uses to decide whether two models are worth combining. Above that it is the same opinion twice |
| K8 | Does disagreement mean something? | Take the events where its value fell outside our 80% band. If our error on those events is larger than on the rest, its disagreement is a warning worth raising. "Larger" uses the levels of the beaten rule: at least 2% larger, one-sided p below 0.05 (Welch's test), with 10 events or more on each side |

## Verdicts for an outside valuer

| Verdict | When | What it may be used for |
|---|---|---|
| **Useful second opinion** | K1 to K6 pass; K7 or K8 holds; T4 is not failed | Shown beside our value. A disagreement is recorded on the stake |
| **Not useful** | K1, K4 or K6 fails; or neither K7 nor K8 holds | Not shown |
| **Candidate to replace or combine** | It beats our model on the prospective record and passes T1 to T5 itself | Nothing yet. Using it in the emitted value is a new model: Use 1 in full, a logged decision and a new freeze |

Two limits hold whatever the verdict:

- An outside value is never blended into the emitted value by hand or by rule of thumb.
  The model reports fair value and price separately and blends neither with anything.
- A disagreement does not change a status or widen a band on its own. Letting it do so is
  a change to the controls and goes through the decision log.

## What exists for this today

The interface and the harness exist and are used by every model in the repository, and
the scorecard scores an outside valuer's answers from a file:

```
uv run pe-model scorecard --records runs/<run>/valuations --data data/<newer dataset> \
    --other <name>=<answers.csv> --cutoff <name>=<end of its training data, with time zone>
```

The file has one row per request: `stake_id`, `valued_at` (with its time zone),
`fv_point`, `fv_p10` and `fv_p90` if it gives a band, and `model_version`. A request the
model refused or answered out of form stays in the file with the value left empty, so
that K4 counts it. The scorecard then gives K1 (only values after the cut-off are
scored), K2 (each version is a valuer of its own), K4, K7 and K8, and the valuer's error
and coverage beside ours and B2's on the events both valued. An earlier version of our
own model, whose records are kept beside the current one's, is compared the same way.

K3, K5 and K6 are checked by a person. An adapter that sends a snapshot to an outside
model and reads its answer back is **not built**, and neither is anything that connects
to a network: how the answers are obtained is outside this repository, and K6 decides
whether the data may be sent at all.

---

# Scoring sheets

Copy the one that applies into the run folder and fill it in.

```
ACCEPTANCE
Dataset:                 Specification:                 Reviewed by:            Date:

Part A  validity         A1 __ A2 __ A3 __ A4 __ A5 __ A6 __ A7 __ A8 __      all pass? ____
Part B  thresholds       T1 __ T2 __ T3 __ T4 __ T5 __ T6 not decided
Part C  robustness       C1 __ C2 __ C3 __ C4 __ C5 __ C6 __ C7 __ C8 __
Part D  multiples        D1 __ D2 __ D3 __ D4 __ D5 __ D6 __
        cap rates        D6 __   validation error below the median rule's? ____
Part E  price            E1 __ E2 __ E3 __ E4 __ E5 __        (per strategy if trades allow)
Part F  classifiers      write_off __  exit __  non_accrual __  down_round __  fund_trades __
Part G  diagnostics      G1 __ G2 __ G3 __ G4 __
Part H  records          H1 __ H2 __ H3 __ H4 __
Part I  challengers      eligible: ______________   adopted: ______________   why: ________

Not testable, with the counts the report gave:

Verdict, fair value:      accepted / usable with a stated limit / not accepted
Verdict, price:           per strategy: learned / fallback, wide band / not quoted
Verdict, company models:  relied on / reported only
Limits to state wherever the model is used:
```

```
QUARTERLY SCORECARD
Quarter:            Model version:            Truths added: NAVs __  exits __  trades __

                     at acceptance    last 8 quarters    since live    events
T1 error against B2      ____             ____              ____        ____
T2 signed error (p)      ____             ____              ____        ____
T3 band coverage         ____             ____              ____        ____
T4 leakage (p)           ____             ____              ____        ____
T5 realised leakage      ____             ____              ____        ____
C2 exits                 ____             ____              ____        ____
C3 bands by group        ____             ____              ____        ____
C4 stress periods        ____             ____              ____        ____
E1 price band            ____             ____              ____        ____
E2 bid to ask            ____             ____              ____        ____

Triggers met:                               Response taken:
Verdict unchanged?  yes / no, now:
```

```
OUTSIDE VALUER
Model and version:              Training cut-off:              Scored from:        to:

K1 __ K2 __ K3 __ K4 __ K5 __ K6 __        cost per valuation ____   time ____   declined ____
T1 __ T2 __ T3 __ T4 __ T5 __   C1 __ C2 __ C3 __ C4 __ C6 __   E1 __ E2 __
K7 error correlation with our model ____       K8 our error when it disagrees ____ against ____

Verdict:  useful second opinion / not useful / candidate (goes to Use 1)
```

# What this rubric does not do

- It does not replace the reports. Every score points at a number the reports print.
- It does not make thin evidence strong. A pass on 30 events is a weak pass; write the
  count beside the score.
- It does not judge the data. A valuer can pass every part on data that leaves out failed
  funds. Part A checks dates and audit errors, not coverage; see
  [ideal-data.md](ideal-data.md), section 1.
