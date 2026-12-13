# Modal evaluation and Trackio roadmap

Start with the saved Insurance-FR comparison. The first milestone is a local preview with the same base and tuned scores in Trackio, a chart and the model card. It needs no new training or public upload.

## What we have on 12 December

The private Modal volume `halo-competition-runs` contains five matched comparisons. Four used Insurance-FR v1 with 11 items. One used v2 with 456 items. Each used seed 1234. Keep these versions separate.

The v2 experiment is `mistral-20261212T000745Z-451c6baf`. Its `experiments/<id>/comparison.json` records 0/456 for Ministral 3 8B Instruct and 448/456 for SFT LoRA under strict scoring. Treat this as a diagnostic until we understand the base failures. The [earlier audit](2026-12-12-posttrain-audit.md) describes the previous scorer and pilot.

Both shared SQLite databases passed integrity checks. The eight Mistral runs and two Gemma runs contain training metrics. Benchmark scores live separately in experiment files. The latest generated card has a comparison table and lacks a training image.

## Order of work

| Plan | Start when | Deliverable | Compute |
| --- | --- | --- | --- |
| [1. Validate the evaluation](2026-12-12-eval-01-validation.md) | Now | Frozen task, scoring checks and eligible counts | Local, GPU only for missing predictions |
| [2. Build comparison rows](2026-12-12-eval-02-results.md) | Now with saved reports | One tested input for all displays | Local |
| [3. Record results in Trackio](2026-12-12-eval-03-trackio.md) | Plan 2 defines the fields | Replayable dashboard with benchmark bars | Local, then Modal storage check |
| [4. Render the model card](2026-12-12-eval-04-card.md) | Same as plan 3 | Chart, table and training curves | Local |
| [5. Verify the submission](2026-12-12-eval-05-submission.md) | Plans 1 and 2 pass for scoring | Matched GPU evidence and release checklist | Modal GPU and clean checkout |

Run plans 1 and 2 together. Plans 3 and 4 can use the same test data independently. Start the final evaluations as soon as the task and comparison checks pass. Finish the displays while the GPU runs.

If time runs short, prioritize valid paired scores, reproducibility and the results table. Defer dashboard history cleanup and optional charts. The cutoff is 14 December at 07:59 UTC. Leave time for the participant to review the public release and for the competition App to see the push.
