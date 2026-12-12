# Plan 5. Verify the GPU results and prepare the submission

[Roadmap](2026-12-12-eval-00-roadmap.md) · Use the existing checkpoint for evaluation once its identity, data and training provenance are verified. Reporting changes alone need no retraining.

## Before reserving a GPU

1. Confirm the [track](../tracks/mistral/POSTTRAINING.md), pinned base revision, adapter digest, training recipe, data hashes and image version. Modal uses the Halo code in the image. Check that the intended evaluation files reach the container.
2. Freeze the primary task, fresh items, a French retention task and a general capability check before viewing final scores. Select three distinct evaluation seeds and record the training seed separately.
3. Verify that one command can score either model with the same settings. Check the [Modal instructions](../modal/README.md) for automatic Hub uploads before running any stage. Keep publication disabled during verification.

## Run and reconcile

1. Run the base and tuned model on each matched seed in the same job. Save sample fingerprints, logs, output summaries, hardware, runtime and exact commands. Reject stale cached results when any input differs.
2. Check every task, seed and eligible count before aggregating. Report regressions and failed checks. Deterministic decoding can repeat the same outputs across seeds. State this limitation and avoid treating repeats as independent examples.
3. Rebuild the comparison, Trackio preview and card. Confirm that they agree with the raw summaries. Repeat the reproduction check from a clean checkout using the pinned data and model.

## Prepare for participant review

- Fill the [manifest](../../competition/submission.yaml) and [one-page description](../../competition/SUBMISSION.md) together from verified evidence. Check the template keys and value types. Confirm reused work with the participant.
- Record the actual agent models and platform use. Review artifact sizes, licenses, secrets and any required redacted trajectories. Confirm the public fork App installation.
- Follow the [competition checklist](../../AGENTS.md#before-the-final-submission) one item at a time. Leave final review and publication to explicit participant approval. This includes the public fork, Hub model and datasets, writeup and X post.

A rendered card alone cannot qualify a run. Keep incomplete evidence marked experimental and leave unmeasured manifest fields empty.
