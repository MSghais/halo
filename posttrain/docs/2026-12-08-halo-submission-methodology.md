# Halo competition submission methodology

Keep the reusable post-training workflow on private `work`, and prepare each judged track on its own
submission branch descended from `work`. Freeze the source and inputs for each experiment before
launching it. A completed training job alone does not establish submission readiness.

This dated methodology records the audit of workshop commit `fb6f4b50` and the proposed workflow.
The audit made no launcher fixes and ran no GPU jobs. Follow the
[Competition Terms](https://whitecircle.com/halo/competition/terms.md) and the newest organizer
[competition rules](https://github.com/whitecircle/halo/blob/competition/AGENTS.md) if they change.

The fetched organizer branch extends the cutoff to December 13, 2026, 11:59 PM Pacific:
December 14 at 07:59 UTC or 08:59 Paris time. The deadline and repository setup described in the
[December 2 submission note](2026-12-02-how-to-submit.md) are historical. Recheck the organizer branch
before publishing; that older note's fallback for an empty public fork must not be used.

## Audited setup

The private remote is `MSghais/halo-private`; the public remote is `MSghais/halo`, a direct fork of
`whitecircle/halo`. The current `work` branch descends from the recorded competition base.
The acknowledgment names `@MSghais` and December 5. The private remote has three branches.
The audit did not independently verify the App installation on the public fork or team membership.

| Workshop selection | Competition track | Model direction | Evidence available |
| --- | --- | --- | --- |
| `mistral` | `ft-mistral` | Ministral 3 8B Instruct BF16 | Saved baseline, training and trained-evaluation stages; no saved final comparison in the inspected experiment |
| `qwen` | `ft-hf` | Qwen3.5 9B, with smaller candidates | Track notes record parse checks; GPU path remains unverified |

Qwen has no named partner track. Several Qwen candidates still compete for one judged `ft-hf`
submission. Modal is a best-use partner entry on the same submission, declared in `partner_tracks`,
section 6 of the manifest and the writeup's Platforms used section.

## Shared development and submission branches

```text
competition base
       |
      work -------- shared pipeline, data tools, evaluators and track recipes
       |\
       | submit/ft-mistral
       |   competition manifest, description and Mistral evidence
       |
       submit/ft-hf
           competition manifest, description and Qwen evidence
```

Create submission branches from a tested `work` commit. Never start competition work from `main`.
Use separate Git worktrees for active submissions so switching branches cannot change an experiment's
files. Keep all work private until the participant explicitly authorizes publication.

1. Make reusable changes on `work` in focused commits. Keep its draft manifest stable while it serves
   as the integration branch; it currently names Mistral.
2. Merge tested shared changes from `work` into each submission branch. Review any manifest conflict
   field by field; preserve that branch's model, results, commands and artifact references.
3. Keep each branch's `competition/submission.yaml` and `competition/SUBMISSION.md` together in every
   submission update. The description names that branch as the eventual public submission branch.
4. Bring reusable fixes discovered on a submission branch back as isolated commits. Do not merge its
   submission metadata into `work` or another entry.
5. Push private branches regularly so the competition App can record them. Keep the private copy at
   no more than 50 branches. The App sends no receipt, and pull requests are not submissions.

Merging the team's own shared changes does not move `base_commit`. Adopting a newer organizer
competition tip follows the organizer's separate merge, base-update and remeasurement procedure.
Do not rebase or rewrite recorded experiment history to make ancestry appear valid.

## Track isolation

Set `POSTTRAIN_TRACK` explicitly for Modal commands. The workshop already refuses to guess when
multiple track directories exist. Each track owns its registry, templates, recipes and evaluation
specifications; shared data and evaluation code remain outside those directories.

The proposed launch preflight should check the selected track, config ownership, exact model Hub ID,
GPU/image pairing and branch manifest before submission measurements. Shared development may validate
candidate tracks without changing `work`'s manifest, but it must not label those runs as ready for that
branch's submission. Keep final results attached to the branch and commit that produced them.

## Open audit findings

These are pending changes or checks, not implemented guarantees.

| Finding | Required action before relying on the workflow |
| --- | --- |
| Modal mount exclusions omit `.env` and `.env.*`; `posttrain/.env` exists | Exclude credential files before deploying. The audit did not read contents or prove a prior upload. |
| `llm-judge` is absent, but the included release app registers a function requiring it | Make judged evaluation optional or configure its secret when needed. Failure during app deployment remains untested. |
| Config resolution accepts an existing YAML outside the selected track | Reject accidental cross-track configs and verify model/manifest consistency. |
| Direct-launch IDs use a config stem and timestamp to seconds | Include track and a unique ID to prevent collisions on shared run storage. Experiment IDs already do this. |
| Baseline cache identity omits GPU type | Record actual hardware and use fresh matched baselines for final evidence. |
| Experiment fingerprints cover every track and shared dataset file | Keep a frozen worktree for resume. Narrowing fingerprints requires tracking all actual dependencies. |
| Raw training launcher defaults to a private Hub upload | Make uploading opt-in. The experiment runner explicitly disables it. |
| GPU/RAM/disk capacity and existing volume versions are unverified | Check capacity inside the intended runtime and confirm suitable persistent storage before training. |

The relevant owners are `posttrain/layout.py`, `posttrain/modal/halo_app.py`,
`posttrain/modal/release_app.py` and `posttrain/modal/experiment_app.py`.
Per-run Trackio files should remain the authoritative logs; shared aggregation needs verification
across Modal containers before concurrent writers are trusted.

## Experiment process

Modal authentication works, and the `huggingface` secret, `hf-cache` volume and
`halo-competition-runs` volume exist. Both configured tracks select H100 with the Hopper 1.3.0 image.
Secret presence alone does not verify its permissions or access to a selected model.

The Modal apps mount the workshop beside the Halo installed in the published image. They do not
execute local changes under `halo/`. Verify model-specific fixes in that runtime, especially Qwen3.5
backward on Hopper. The [Modal guide](../modal/README.md) owns the operational commands;
[Halo's Modal page](../../human-docs/modal.md) describes the image behavior.

Run the following sequence for each candidate:

1. Freeze the task, primary metric, development split, final evaluation and regression checks.
   Check exact and near-duplicate overlap with training data, including synthetic-data sources.
2. Pin model/tokenizer and dataset revisions, generated data hashes, source commit, config, evaluator
   dependencies, image and actual GPU. The runner pins the model revision but preserves unpinned
   dataset references as supplied.
3. Validate the data/template and parse the config in the intended Halo image. Confirm the selected
   family can train, save and reload/export the artifact needed by evaluation.
4. Run a small baseline, Halo training and trained evaluation through the experiment runner. Treat
   this as a pipeline check. `small_train/` uses another trainer and cannot supply Halo training evidence.
5. Freeze the final recipe before measuring. Score the base and trained model with the same settings,
   data and hardware, using three distinct evaluation seeds. Preserve every score and negative delta.
6. Use `--rerun-baseline` for fresh final comparisons and `--report-to-none` for reproduction runs.
   The runner evaluates several seeds around one training run; evaluation repeats do not establish
   independent training repeats. Describe which uncertainty the measurements cover.
7. Retain the frozen inputs, provenance, per-example outputs, checkpoint reference and comparison.
   Confirm the held-out-loss record is present when configured; it does not replace task evaluation.

Do not sync a worktree while its experiment is running or resumable. Resume compares the saved request
and workshop digest, so an unrelated track edit can currently invalidate it. If source or inputs
change, start a new experiment rather than bypassing that check.

The Mistral smoke specification uses 50 GSM8K examples and one seed. The inspected December 5 run
records a checkpoint at step 100 but has no saved comparison. Neither establishes final readiness.

## Submission evidence and publication

The manifest is still a draft. Leave unmeasured numbers empty and keep `final_review: false` until the
participant chooses the final entry after reviewing section 7. Preserve the template's keys and types;
custom fields belong only inside `extra`, whose values are quoted strings.

For each submission branch, complete the following before publishing:

- Record the exact model, Halo training command/config, full dataset and generation code, evaluation
  data and one portable scoring command. Verify reproduction from a clean checkout in the public
  Halo image, including the base-model comparison. A Modal account-specific driver alone is insufficient.
- Fill measured results, conditions, seeds, hardware and artifact paths. Match the one-page description
  to the manifest. Force-add ignored logs deliberately and inspect the staged paths.
- Record coding agents and their models. Ask the participant which published work was reused before
  completing `builds_on`; an empty list is not evidence that no third-party work was used.
- Prepare public model and dataset cards naming the White Circle Halo Competition, a writeup on a
  Hugging Face Space or Lovable, and the required X post linking it. The writeup names the team lead,
  third-party versions and Platforms used, including actual Modal usage if claimed.
- Check the public fork's App installation and the team's collaborators. Scan repository history and
  relevant agent trajectories for secrets. Redact and compress trajectories before attaching them.
  Keep files at or below 10 MB and changed files under 100 MB together, including history.

Public pushes, Hub publication, writeup publication and the X post require the participant's explicit
instruction in the current conversation. Push the chosen branch to the public fork well before the
cutoff and match its final commit to the private branch. Follow the full final checklist in the
[competition rules](../../AGENTS.md#before-the-final-submission), with the newer organizer deadline.

## Implementation order

First fix mount exclusions, optional judge deployment and upload defaults. Then add track/config/model
consistency checks and unique run identifiers. Validate one complete Mistral experiment before creating
the submission branches from that tested shared commit. Validate Qwen training and artifact evaluation
before expanding to another family. Publication remains a separate final step.
