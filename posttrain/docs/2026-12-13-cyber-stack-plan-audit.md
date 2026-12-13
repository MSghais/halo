# Audit of the "Modal pipeline YAML" plan, refocused on cyber (Inkling, Qwen4 `ft-hf`)

**Date:** 2026-12-13
**Status:** Audit only; nothing was changed or run. It reviews the Cursor plan "Modal pipeline YAML"
(an `sft → kto` stack preset for `code`) and moves its target to cyber, where the synth data and the
eval specs are. Prior notes: [2026-12-13-full-posttraining-mode-plan.md](2026-12-13-full-posttraining-mode-plan.md)
(its closing audit section). Items under "Check before running" were not read in this pass.

## Verdict

The plan's shape is right: a stack preset under `tracks/<track>/presets/<domain>.yaml` runs
`baseline eval → stage 0 → merge → stage 1 → merge → eval → compare → card` through
`modal-commands.sh` and `modal/experiment_app.py::_run_stack`, and KTO itself is already built
(`synth/export.py` `build_kto_rows`, `kto_base.yaml` on Mistral and Qwen, `halo_app` parser branch,
`prepare_method_data` case). As written, it does not run, for the three reasons below, and `code` is
the weaker domain. Cyber has roughly ten times the checked rows and the evals.

## Blockers (apply to every domain, cyber included)

**B1. The stage allowlist lives in two places.** `scripts/experiment_preset.py` (`_FIRST_METHODS`,
`_SECOND_METHODS`) and `modal/experiment_app.py` (its own copies, used by `_parse_stages`). Adding
`kto` to the preset alone passes validation, then Modal refuses it: "second stage method must be dpo or
grpo/offline". Fix: one home for both sets (`posttrain/experiments.py`, already imported by
`experiment_app`), imported by both files, refusal messages built from the sets.

**B2. A second stage with `data: synth` makes compose raise.** `modal-commands.sh` `compose_one`
always passes `--data "$data"`; `scripts/compose_config.py` raises for any export-backed method
(`dpo`, `kto`, `grpo/offline`) given `--data synth`: "--data synth is only for sft /
teacher-distill; kto already uses …". The existing insurance `sft-dpo` preset has the same bug,
hidden because its empty `dpo.jsonl` fails earlier in `require_synth_export`. The plan's
single-method example (`--method kto --data synth`) raises the same way. Fix: compose accepts
`--data synth` for export methods (the export is synth data); test both stacks.

**B3. The cyber export rows are invisible to compose.** Compose reads
`datasets/out/synth/<domain>/<export>.jsonl` for a catalog domain id. Catalog `cyber`'s own sidecar is
all unverifiable, so `synth/cyber/` yields 0 KTO and 0 offline-GRPO rows. The checked rows sit in
`cyber_cve`, `cyber_controls`, `cyber_advisory` and `cyber_attack`, which are not catalog domains.
`scripts/cyber_mix.py` merges those folders for SFT only (it reads `synth/cyber/sidecar.jsonl` and
`synth/<name>/enriched.jsonl`) and writes no `kto.jsonl` or `grpo_offline.jsonl`. Fix: a scripted
merge (workshop rule: never hand-edit `datasets/out/`) that writes `synth/cyber/kto.jsonl` and
`synth/cyber/grpo_offline.jsonl` from the `cyber_*` sidecars through the existing builders, with the
per-folder counts logged.

## Why cyber over code

Live counts, recomputed from each `sidecar.jsonl` with the current builders:

| Folder | KTO true / false | Offline GRPO groups (≥ 2 completions) |
| --- | ---: | ---: |
| `cyber_cve` | 335 / 34 | 24 |
| `cyber_controls` | 294 / 15 | 9 |
| `cyber_advisory` | 188 / 36 | 23 |
| `cyber_attack` | 148 / 57 | 40 |
| **cyber merged** | **965 / 142** | **96** |
| `code` | 139 / 8 (`kto.jsonl`) | 7 |

- **Code:** the synth prompts are output prediction ("what does this code return", CRUXEval-O
  style), the eval spec runs only `humaneval` (writing code), and catalog `code` has no Halo dataset
  (`halo_dataset: null`, both train sources `include_in_halo: false`), so stage 1 `data: catalog`
  resolves to nothing. Expect no measurable effect.
- **Cyber:** catalog `cyber` has a Halo-ready SFT source (`cyber_heimdall`), which
  `prepare_method_data` converts, so stage 1 `data: catalog` works. lm-eval tasks exist (`cti_mcq`,
  `cti_rcm`, `cybermetric_2000`, `secqa_v2`, `mmlu_computer_security`, `wmdp_cyber`), and eval specs
  exist on the tracks that matter: `tracks/qwen/evals/cyber{,-assessment,-decisions,-heldout}.yaml`
  and `tracks/inkling/evals/cyber.yaml`. Mistral has none.

## Cyber stack options

| Stack | Stage 2 data | Allowlist change | Notes |
| --- | --- | --- | --- |
| `sft-grpo` | merged `synth/cyber/grpo_offline.jsonl` (96 groups) | none: `grpo/offline` is already allowed | Needs B2 and B3 only. Binary program rewards; smallest change. |
| `sft-kto` | merged `synth/cyber/kto.jsonl` (1,107 rows) | B1 | More rows. Labels about 6.8 : 1, so the compose weights matter. |

Recommended order: `sft-grpo` first (it does not wait on B1), then `sft-kto`.

```yaml
# tracks/qwen/presets/cyber.yaml (and inkling) — added beside the existing budgets
  sft-grpo:
    adapter: lora
    train_limit: full
    heldout_limit: full
    eval_limit: full
    stages:
      - {method: sft,          data: catalog, steps: 0}
      - {method: grpo/offline, data: synth,   steps: 0}
  sft-kto:
    adapter: lora
    train_limit: full
    heldout_limit: full
    eval_limit: full
    stages:
      - {method: sft, data: catalog, steps: 0}
      - {method: kto, data: synth,   steps: 0}
```

## Risks to settle before a number goes on a card

- **Contamination.** `cyber_attack` is built from MITRE ATT&CK and `cyber_cve` from NVD, and
  `cti_mcq` / `cti_rcm` ask about ATT&CK techniques and CVEs. Run the synth decontamination of the
  merged `kto.jsonl` / `grpo_offline.jsonl` (and the stage 1 SFT data) against every task in the
  chosen eval spec before reporting a delta.
- **Label skew.** `cyber_controls` is about 20 : 1. The compose weights (`kto_label_weights`) handle
  the merged ratio; the card should show per-folder counts.
- **One prompt pool.** If stage 1 ever uses `data: synth`, both stages draw on the same sidecars;
  the card says so.

## Check before running (not verified in this pass)

1. `tracks/qwen/presets/cyber.yaml` and `tracks/inkling/presets/cyber.yaml`: their current keys
   (budgets only, per the plan) and whether `eval_spec` points at the spec to use.
2. **Inkling:** whether `tracks/inkling/configs/templates/` has `grpo_offline_base.yaml` /
   `kto_base.yaml` (compose refuses `kto` on Inkling today for a missing template), and whether
   Halo supports offline GRPO and KTO on Inkling 2 with its LoRA layout (`agent-docs/models/` page and
   compatibility matrix). Modal runs the image's Halo, not this checkout's.
3. **Qwen4 `ft-hf`:** that the `qwen` track's student is Qwen4 and its `track_id` is `ft-hf` on the
   submission branch's manifest (this branch's manifest says `ft-mistral`). `--max-length auto` is
   refused for a stack ("requires single-stage Qwen4 SFT"), so a stack runs at the template's
   `max_length`.
4. Which of the qwen cyber specs is the reported one (`cyber-heldout` vs `cyber`), so the card does
   not pick a spec after seeing scores.
5. `--dry-run` of each preset composes both stages without error before any GPU time.

## Amended todos

```yaml
todos:
  - id: one-stage-allowlist
    content: Move _FIRST_METHODS/_SECOND_METHODS to posttrain/experiments.py, import them in experiment_preset.py and experiment_app.py, add kto to the second set; refusal messages derived from the sets.
  - id: compose-synth-export
    content: compose_config accepts --data synth for dpo, kto and grpo/offline; test the sft-dpo and sft-kto stacks compose both stages.
  - id: cyber-merge-exports
    content: Scripted merge of cyber_* sidecars into synth/cyber/kto.jsonl and synth/cyber/grpo_offline.jsonl through build_kto_rows / build_grpo_offline_rows, logging per-folder counts. No hand edits under datasets/out.
  - id: cyber-decontam
    content: Decontaminate the merged exports and the stage 1 SFT data against every task of the chosen cyber eval spec.
  - id: cyber-presets
    content: Add sft-grpo and sft-kto stacks to tracks/qwen/presets/cyber.yaml and tracks/inkling/presets/cyber.yaml after the Inkling template and support check.
  - id: tests-docs
    content: Preset tests for both stacks; _parse_stages accepts kto; dry-run of each preset composes both stages; modal/README note.
  - id: code-preset
    content: Deferred. Code synth is output prediction against a humaneval spec, and catalog code has no Halo dataset.
    status: cancelled
```

Dry-run checks once the todos land:

```bash
bash posttrain/modal-commands.sh experiment --track qwen    --domain cyber --preset sft-grpo --dry-run
bash posttrain/modal-commands.sh experiment --track qwen    --domain cyber --preset sft-kto  --dry-run
bash posttrain/modal-commands.sh experiment --track inkling --domain cyber --preset sft-grpo --dry-run
```

## Corrections to the revised Cursor plan (added 2026-12-13, later the same day)

Checked against the checkout at `87a78603` plus the uncommitted `datasets/validate.py`. No todo of
the plan is implemented yet: both allowlists still exist (`modal/experiment_app.py`,
`scripts/experiment_preset.py`), compose still refuses `--data synth` for export methods
(`scripts/compose_config.py`), so does the shell's early check (`modal-commands.sh`), and
`datasets/out/synth/cyber/grpo_offline.jsonl` has 0 rows. Where these corrections disagree with the
sections above or with the Cursor plan, the corrections win.

**C1. Inkling is not ready; scope the plan to Qwen.** `tracks/inkling/configs/` holds only
`generated/`; there is no `templates/` directory, so compose fails on Inkling for every method, not
only `kto`. The "Check before running" item 2 above resolves this way, and the Cursor plan's claim
that Inkling already has `grpo_offline_base.yaml` and `kto_base.yaml` is wrong. Inkling's `track_id`
is `ft-inkling` (a partner track), not `ft-hf`. Inkling becomes its own todo: `sft_base`,
`grpo_offline_base` and `kto_base` templates with Inkling 2's LoRA layout, and a check of Halo's
Inkling support for offline GRPO and KTO, before any Inkling preset.

**C2. One writer for `synth/cyber/` exports.** `python -m posttrain.synth.export --domain cyber`
already writes `synth/cyber/kto.jsonl` and `synth/cyber/grpo_offline.jsonl` (today from the catalog
`cyber` sidecar, which yields 0 rows). A separate merge script writing the same paths would be
overwritten by the next export, and would overwrite it in turn. The export for `cyber` reads the
`cyber_cve`, `cyber_controls`, `cyber_advisory` and `cyber_attack` sidecars itself and builds both
files through `build_kto_rows` / `build_grpo_offline_rows`, logging per-folder counts. This replaces
the `cyber-merge-exports` todo's "scripted merge".

**C3. Decontaminate against every reported task.** The taxonomy's `_cyber_evals` list
(`synth/domains/cyber/taxonomy.yaml`: `cti_mcq`, `cti_rcm`, `secqa_v1`, `secqa_v2`,
`mmlu_computer_security`, `wmdp_cyber`) omits `cybermetric_2000`, which
`tracks/qwen/evals/cyber-heldout.yaml` reports. `synth/decontam.py` `DOMAIN_BENCHMARKS` has no `cyber`
key, so the merged `cyber` domain needs the list passed explicitly: every n-gram-checkable task of
`cyber-heldout`, `cybermetric_2000` included. `cyber_access`, `cyber_patch`, `cyber_recovery` and
`cyber_eval` are built from seeded generators in `hub/tasks/cyber/scenarios.py`, not from synth
rows, so n-gram decontamination does not apply to them.

**C4. Pinning `eval_spec` changes the budget presets too.** `eval_spec` in
`tracks/qwen/presets/cyber.yaml` is domain-wide. Moving it from `cyber.yaml` (`roles`, `limit: 5`)
to `cyber-heldout.yaml` (nine tasks, `limit: 0`, the full sets) turns the existing `smoke` budget
into a full evaluation. Choose one: accept that and say so, or keep `cyber.yaml` for the budgets and
pass `--eval-spec tracks/qwen/evals/cyber-heldout.yaml` on stack runs. Either way the reported spec
is fixed before any score is seen.

### Verified in this pass

- `tracks/qwen/track.yaml`: `track_id: ft-hf`, GPU H100; student `Qwen/Qwen4-35B-A3B`.
- `tracks/qwen/configs/templates/` has `sft_base`, `dpo_base`, `grpo_offline_base`, `kto_base`,
  `distill_base`.
- `cyber-heldout.yaml` lists `cti_mcq`, `cti_rcm`, `cybermetric_2000`, `secqa_v2`,
  `mmlu_computer_security`, `cyber_access`, `cyber_patch`, `cyber_recovery`, `cyber_eval`;
  `cyber.yaml` selects by roles only.

### Todos after the corrections

```yaml
todos:
  - id: one-stage-allowlist
    content: Move _FIRST_METHODS/_SECOND_METHODS to posttrain/experiments.py; import in experiment_preset.py and experiment_app.py; add kto to the second set; refusal messages from the sets.
  - id: compose-synth-export
    content: compose_config and the modal-commands early check accept --data synth for dpo, kto and grpo/offline; tests cover the sft-dpo, sft-grpo and sft-kto stacks composing both stages.
  - id: cyber-export-subdomains
    content: synth.export --domain cyber reads the cyber_* sidecars and writes synth/cyber/kto.jsonl and grpo_offline.jsonl through the existing builders, logging per-folder counts (C2).
  - id: cyber-decontam
    content: Decontaminate the cyber exports and stage 1 SFT rows against every n-gram-checkable task of cyber-heldout, cybermetric_2000 included (C3).
  - id: qwen-cyber-presets
    content: Add sft-grpo, then sft-kto, to tracks/qwen/presets/cyber.yaml; settle the eval_spec choice in C4 first.
  - id: inkling-templates
    content: Separate. Inkling templates (sft, grpo_offline, kto) and a Halo support check before any Inkling preset (C1).
  - id: tests-docs
    content: Preset tests for both Qwen stacks; _parse_stages accepts kto; dry-run of each Qwen preset composes both stages; modal/README note.
```
