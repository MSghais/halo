# Plan 2. Build one set of comparison rows

[Roadmap](2026-12-12-eval-00-roadmap.md) · Use the saved comparison and its run metadata to supply Trackio and the card. Keep the original JSON immutable.

1. Extend [comparison checks](../experiments.py) and the [evaluation output](../modal/release_app.py) to carry eligible counts and sample fingerprints for each metric. Preserve the existing checks on seeds, settings, task versions and finite scores.
2. Produce one row per experiment, stage, task version, split, metric and seed. Include the run ID, checkpoint revision, method, adapter type, unit, preferred direction, eligible count, baseline, tuned score and signed difference. Keep the raw metric name including its filter.
3. Compute each difference as tuned minus base. Average matched pairs at full precision. Keep per-seed rows separate from means. Convert fractions to percentages only for display and label differences in percentage points. Show loss in its own units.
4. Read old reports without rewriting them. Show unknown counts as unavailable unless the exact evaluated split can be verified. Mark limited and single-seed previews clearly. Never manufacture missing counts or scores.
5. Feed both the single-stage and intermediate-stage paths in [the runner](../modal/experiment_app.py) through the same conversion. Label a second-stage comparison with its actual starting checkpoint.

## Acceptance checks

Extend [comparison tests](../tests/test_experiments.py) and [runner tests](../tests/test_experiment_runner.py). Use small synthetic fixtures that can ship in Git.

- Reject mismatched seeds, sample hashes, eligibility, task versions and nonfinite scores. Keep a genuine zero.
- Test a negative delta, a lower-is-better metric, a limited run and a two-stage run.
- Replay the five private comparisons locally. Keep v1 and v2 distinct. Confirm the full-precision values match each source file and all five remain experimental.
- Give plans 3 and 4 the same fixture and expected rows. Neither consumer should parse rounded Markdown or recover benchmark scores from training loss.
