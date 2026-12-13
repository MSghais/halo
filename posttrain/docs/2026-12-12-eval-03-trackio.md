# Plan 3. Add benchmark results to Trackio

[Roadmap](2026-12-12-eval-00-roadmap.md) · Start with a disposable local project. Keep the per-run training databases and saved comparisons available for recovery.

1. Check what the installed Trackio version can log and what its dashboard displays. Test a table and grouped bars with two synthetic scores. If native grouped bars are unavailable, log the chart from [plan 4](2026-12-12-eval-04-card.md) as an image alongside searchable scalar metrics.
2. Add a comparison writer after [the runner](../modal/experiment_app.py) saves a verified report. Give each evaluation a stable identity from experiment ID, stage and comparison digest. Record the training run ID, domain, method, seed set, task version and preview status.
3. Log base, tuned and delta for each task and metric. Include a table of eligible counts and paired scores. Group by method and task version. Keep training steps, individual seeds and aggregate scores in separate views.
4. Make replay safe. Skip an identical completed export, retain changed versions, and retry incomplete writes. Record export errors against the experiment so a retry needs no training or inference.
5. Review [the launcher](../modal/halo_app.py) and [shared publication](../launch.py). Keep unique run history. Promote a successful replacement only after validation. Serialize shared database updates through one writer across Modal containers, including volume reload and commit.
6. Replay the five reports into a scratch project first. Compare the rows against the source, then test on isolated Modal storage. Preserve the existing shared database until the new copy passes verification.

## Acceptance checks

Extend [Trackio tests](../tests/test_trackio_domain.py). Replay twice and confirm one completed export per comparison. Simulate a failed retry and two simultaneous completions. Reopen the pulled SQLite copy, check integrity and verify that both completed runs remain visible.

Open the dashboard and check that a zero baseline, a regression and a missing value look different. Confirm that the training curves still open and that no preview appears among final results.
