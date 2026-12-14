# Validation splits

Status: **decided 29 Nov 2026.** The design asks both for walk-forward in time and for no
fund, manager or company on both sides of a split. A fund's own betas can only be learned
from its own past, so the split depends on the model type (D-03).

## Time, for every model

- **Walk forward one quarter at a time.** At each quarter-end `t`, train on everything known
  by `t` (by `known_at`), and score the estimates standing just before each truth event in
  `(t, t + 1 quarter]`.
- **Two windows, both reported:** expanding, and rolling over the last 20 quarters.
- **Three sets in time order.** The most recent 8 quarters (two years) are the test set,
  looked at once in the final report. The 8 quarters before them are
  validation, used for tuning and early stopping. Everything earlier is training.
- **Purging.** An observation whose measurement window crosses a boundary is dropped: a
  return from NAV `t−1` to NAV `t`, an exit measured against a mark two quarters earlier, a
  trade whose reference NAV date falls on the other side. One quarter of embargo follows
  each boundary.

## Entities, by model type

| Model | What it learns | Entity split |
|---|---|---|
| Unsmoothing parameters, factor betas, manager marking bias, filter noise | A parameter belonging to this fund or manager | **None.** Tested forward in time on the same funds. These models exist to learn the entity's own behaviour. |
| Multiples ladder, cap-rate ladder, survival and hazard classifiers | A function of company features | **Grouped by company.** A company held by several funds sits wholly in one group. |
| Required-return models (all rungs and the Layer 2 network) | A function of fund, stake and market features | **Grouped by manager.** Funds of one manager share marking style and track record, so splitting by fund would still leak. |
| Layer 1 correction network | A function of fund features and filter state | **Grouped by manager**, for the same reason. |

For grouped models, each walk-forward step runs 5-fold grouped cross-validation on the
training window for tuning, and scores on held-out groups in the next quarter. The score on
seen groups is also reported, beside it, so the gap shows how much memorisation would have
flattered the model.

## Counting specifications

Every specification fitted on validation data is appended to `logs/spec_trials.jsonl`
(time, model, hyperparameters, feature set, score). The final report states the count next
to every significance claim (with a hundred tries at the 5% level, something
will look significant by luck).
