# Harbor training data for code and cyber

This proposal extends the [dataset conversion plan](2026-12-12-halo-dataset-conversion-plan.md).
The goal is for local SFT tests and Modal Halo SFT runs to include eligible Harbor
examples when someone selects a domain. Neither script does this today.

| Domain | Proposed addition | What changes |
| --- | --- | --- |
| `code` | `ultraterminal_hard` from UltraTerminal | Add verified terminal tasks alongside eligible coding data. Keep existing OpenCodeInstruct exclusions until each source passes review. |
| `cyber` | `ultracyber` from UltraCyber | Keep Heimdall and add defensive repair examples from the training split. Exclude reproduction tasks and held-out groups. |

## Where preparation breaks today

Neither source appears in its domain's `train_sources` in `datasets/catalog.yaml`.
Modal skips preparation for `cyber` because the domain declares `halo_ready: true`.
For `code`, preparation runs, but adding a catalog reference alone would leave a
format mismatch. The Harbor converter returns a report with output paths.
The default output contains questions, while SFT needs assistant answers.
Local training uses a separate row converter in `small_train/data.py`.

## Implementation order

1. Check a sample from each pinned revision. Use `datasets/convert.py` with
   `--with-solution` in a fresh output directory. Count eligible tasks, missing or
   ambiguous solutions, and usable answers. The reader can extract a single solution
   file. Extraction alone cannot establish that the answer works or makes sense
   without the task environment. Agree on a verification method before promotion.
2. Prepare conversations once. In `datasets/prepare.py`, use the Harbor report's
   `solution_output` for verified pairs. Keep `*.seeds.jsonl` for later generation.
   Apply the existing eligibility filters, check redistribution rights per source,
   and remove duplicates and exact or near matches to evaluation examples. Keep
   Terminal-Bench and Terminal-Bench Science exclusively for evaluation.
3. Record what passed. Write each source to
   `datasets/out/<entry_id>.ready.messages.jsonl`. Record task IDs, revisions,
   licenses, verification results and rejection counts separately. Rebuild when
   inputs, filters, verification rules or the evaluation index change. Fail with
   the source name if an enabled source yields no usable conversations.
4. Connect both loaders. Register the reviewed sources in the catalog. Make
   readiness depend on all selected sources so the existing cyber shortcut cannot
   hide a missing file. Let local training read the prepared conversations and
   Modal compose the same paths alongside existing sources. Keep preparation local
   with `--local-only`. Publish separately after review and explicit authorization.
5. Compare against the current mix. Keep the student, seed, token budget and
   held-out tasks fixed. Record per-source counts and compare domain scores and
   general regressions. Use local PEFT for smoke tests and Halo for submission runs.

## Acceptance checks

From the repository root, exercise these paths after implementation.

```bash
bash posttrain/local-commands.sh train --domains-multiple code,cyber --prepare-only
bash posttrain/modal-commands.sh train --track mistral --domain code --method sft --dry-run
bash posttrain/modal-commands.sh train --track mistral --domain cyber --method sft --dry-run
```

- [ ] Test each domain separately and together. Confirm each eligible source appears once.
- [ ] Run preparation twice. Confirm the second run reuses valid outputs and a revision change rebuilds the affected source.
- [ ] Test held-out, duplicate, missing-solution and empty-source cases with small fixtures.
- [ ] Check the actual composed YAML and parse it in Halo. A shell dry run only prints commands.
- [ ] Verify preparation makes no Hub uploads even when credentials are present.

## Decisions before enabling defaults

Choose the verification method and per-domain sampling budget after inspecting
the sample. Decide how to handle tasks that depend on files absent from the prompt.
Keep DPO and offline GRPO separate until preference pairs or scored completion
groups are available.
