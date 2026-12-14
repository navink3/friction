# Example output: the small synthetic world (30 funds, seed 7)

What `python train.py --data data/synth/small-seed7` writes, copied here so the reports can
be read without running anything. The run was made on the frozen code (`spec-frozen-v5`).

- [validation-report.md](validation-report.md): what the selection rules chose and how the
  model scored on the validation window.
- [model-evaluation.md](model-evaluation.md): every model in and out of sample, confusion
  matrices, classifiers, the hyperparameter search, challengers, sensitivity tables and
  the plots in `model-evaluation-plots/`.
- [scorecard.md](scorecard.md): what `pe-model scorecard` writes. The fitted model valued
  every stake at the eight quarter ends of the held-out window, each time from what was
  known then, and those kept records are scored here against the NAVs that arrived later.
  The model version in it names the run folder it came from.

This is synthetic data. It shows what the reports contain and that the code runs end to
end. It is not a result about real funds, and 30 funds are too few to judge any model:
several sections say "not testable" for that reason, and F-29 in `logs/findings.md`
explains why the one eligible challenger here is an artifact of the generator.

To reproduce it:

```
uv run pe-model synth --profile small --seed 7
uv run python train.py --data data/synth/small-seed7
uv run pe-model value --run runs/small-seed7 --at 2023-03-31T21:00:00+00:00   # and at each later quarter end
uv run pe-model scorecard --records runs/small-seed7/valuations --data data/synth/small-seed7
```

The scorecard has eight valuation dates, so the two tests that need twenty say "not
testable". Its figures differ a little from the final report's on the same NAVs because the
two fit at different moments: F-33 in `logs/findings.md`.

Two runs write identical files.
