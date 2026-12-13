# Training modes and a `full_posttraining` chain: datasets, design, model card

**Date:** 2026-12-13
**Status:** Plan and brainstorm. Nothing was built or run. Row counts come from `wc -l` on
`datasets/out/synth/*/` and from reading `datasets/catalogs/*/entries.yaml` and
`datasets/candidates/*.yaml`; `validate.py` was not run, so formats are checked by name only.
Method columns and scripts: [2026-12-10-halo-post-training-methods.md](2026-12-10-halo-post-training-methods.md).

## Goal

1. Run each Halo method as its own **mode** from the workshop, beyond today's four.
2. Add one mode, `full_posttraining`, that chains several methods (SFT → preference → RL →
   optional distillation) into one model.
3. Publish a model card that explains every stage: the method, LoRA or full, hyperparameters, and
   the datasets each stage trained on, with an eval after every stage.

## What the workshop runs today

- `scripts/compose_config.py`: `METHODS = ("sft", "teacher-distill", "dpo", "grpo/offline")`, one
  template each under `tracks/<track>/configs/templates/`. `--data synth` works for `sft` and
  `teacher-distill`. `dpo` and `grpo/offline` read the synth exports `dpo.jsonl` and
  `grpo_offline.jsonl`.
- `synth/export.py`: writes `dpo`, `grpo_offline`, `prompts`, `traces` and `enriched`.
- `modal/halo_app.py::_halo_parser_dataclasses`: knows the same four methods and raises on any other.

## Datasets for each method

### Synth output (per domain)

| Domain | train | dpo | grpo_offline | prompts |
| --- | ---: | ---: | ---: | ---: |
| chemistry | 19 | 0 | 2 | 14 |
| code | 15 | 0 | 0 | 10 |
| coding_python | 2 | 0 | 10 | 2 |
| cyber | 3 | 0 | 0 | 0 |
| cyber_advisory | 32 | – | – | – |
| cyber_attack | 29 | 0 | 1 | 7 |
| cyber_controls | 62 | 0 | 0 | 6 |
| cyber_cve | 40 | 0 | 1 | 7 |
| general_worker | 8 | 0 | 8 | 0 |
| math | – | – | – | 3 |
| physics | – | 0 | 45 | 60 |

The synth output is smoke-test sized, and **no domain has a single DPO pair**. A pair needs both a
right and a wrong student attempt on the same prompt.

### Per-method verdict

| Method | Usable now | Needs conversion first | Gap |
| --- | --- | --- | --- |
| SFT (LoRA / full) | Halo-ready: `HuggingFaceH4/ultrachat_200k`, `allenai/tulu-3-sft-mixture`, `open-r1/OpenR1-Math-220k`, `bespokelabs/Bespoke-Stratos-17k`, `cyber_heimdall`, `fr_*` packs, `kurakurai/scholar` | `nvidia/OpenCodeInstruct`, `JetBrains-Research/OpenCodeInstruct-Clean`, `nvidia/Nemotron-SpecializedDomains-Finance`, `nvidia/OpenScience`, `tatsu-lab/alpaca` | none |
| Preference (DPO / SMPO / KTO) | none | `CyberNative/Code_Vulnerability_Security_DPO` (Apache-2.0, already pairs); `Anthropic/hh-rlhf` (candidate only) | Largest gap. KTO is easier to fill from synth: single graded attempts, no pairing. |
| Offline GRPO | synth `grpo_offline` (physics 45, coding_python 10, general_worker 8) | Any prompt set + student rollouts, scored with `halo run score-offline-grpo` | small |
| Online GRPO (RLVR) | synth `prompts.jsonl` (`{"prompt", "answer"}` already) | `openai/gsm8k` train, `EleutherAI/hendrycks_math`, `meta-math/MetaMathQA`, `TIGER-Lab/WebInstruct-verified` (Apache-2.0), `open-r1/DAPO-Math-17k-Processed` (candidate), `medmcqa` / `MedQA` (letter answers) | Data is plentiful; the vLLM rollout server is the constraint. |
| Teacher distillation | any SFT `messages` set + a local teacher from `models.yaml` | none | Teacher must be local weights: Halo distills logits, so an API teacher only works as SFT on its traces. |
| Self-distillation | `OpenR1-Math-220k`, `Bespoke-Stratos-17k` | `gsm8k`, `WebInstruct-verified` | none |
| Async GRPO with environments | none | `harness-hub/UltraTerminal`, `harness-hub/UltraCyber` (harbor format) | heavy; out of scope for this cutoff |

Licence flags: `MegaScience/MegaScience` is CC-BY-NC-SA (kept off the Hub by the workshop rules),
`open-r1/Mixture-of-Thoughts` is unresolved, `bitext/...customer-support...` is CDLA-Sharing.

## Modes

### Single-method modes

`--mode` takes one Halo method. Each mode trains one checkpoint and gets one card.

| Mode | Halo `launch` | Data source | New work |
| --- | --- | --- | --- |
| `sft` | `sft` | catalog or `synth:train` | exists |
| `teacher-distill` | `teacher-distill` | catalog or `synth:train` | exists |
| `dpo` | `dpo` | `synth:dpo`, converted pairs | exists |
| `grpo/offline` | `grpo/offline` | `synth:grpo_offline` | exists |
| `smpo` | `smpo` | same as `dpo` | template + mapping |
| `kto` | `kto` | new `synth:kto` export | template + `build_kto_rows` |
| `self-distill` | `self-distill` | `synth:train`, answer-bearing catalog sets | template + mapping |
| `grpo/online` | `grpo/online` | `synth:prompts`, RLVR catalog sets | template + vLLM server |

Per new mode, the changes are:

1. `compose_config.py`: add to `METHODS` and `TEMPLATE_NAMES`, and map data in
   `SYNTH_EXPORT_METHODS` (`"smpo": "dpo"`, `"kto": "kto"`, `"grpo/online": "prompts"`) or
   `MESSAGE_SYNTH_METHODS` (`self-distill`).
2. `tracks/<track>/configs/templates/<method>_base.yaml` for every track, with that family's LoRA
   targets, started from the matching `examples/` recipe.
3. `synth/export.py`: `build_kto_rows` and an `EXPORT_NAMES` entry (KTO only).
4. `modal/halo_app.py::_halo_parser_dataclasses`: one branch per method. `grpo/online` also needs
   a vLLM container beside the trainer, which Modal does not run yet, so it is local-GPU only.
5. Tests in `tests/test_synth.py` and the compose tests.

### `full_posttraining` mode

One preset declares an ordered chain. Each stage starts from the merged output of the previous
stage (`merge_checkpoint.py`), so LoRA stages chain without stacking adapters.

```yaml
# tracks/<track>/pipelines/full_posttraining.yaml (sketch)
name: full_posttraining
student: ministral3-8b-instruct
stages:
  - {id: sft,  method: sft,          adapter: lora, data: [catalog:general, synth:cyber]}
  - {id: pref, method: smpo,         adapter: lora, data: [catalog:cyber_vuln_dpo, synth:dpo]}
  - {id: rl,   method: grpo/offline, adapter: lora, data: [synth:grpo_offline], rewards: [accuracy, judge]}
  # later: {id: distill, method: self-distill, ...}
merge_between_stages: true
eval_after_each_stage: true
```

Flow:

1. **Compose:** `compose_config.py` runs once per stage and writes one Halo YAML each; stage N's
   `model_name_or_path` is stage N−1's merged checkpoint.
2. **Train:** stages run in order through `modal/halo_app.py::launch` (or `halo launch` locally),
   each followed by a merge and `release_app.py::evaluate`.
3. **Record:** each stage writes `runs/<pipeline>/<stage>/stage.json`: method, adapter, LR, steps,
   seed, parent checkpoint, every dataset with Hub path, revision, licence and row count, and the
   eval scores.
4. **Card:** `scripts/build_model_card.py` reads every `stage.json` and renders
   `hub/card_template.md.j2`.
5. **Publish:** the final model alone, or each stage as `<name>-sft`, `<name>-smpo`, `<name>-grpo`,
   each card linking its parent.

## Model card layout

1. Summary: base model, final model, one line per stage, the headline eval delta.
2. Pipeline diagram: `base → SFT (LoRA) → SMPO → offline GRPO`.
3. One section per stage:
   - what the method does, in two sentences;
   - adapter (LoRA r/alpha/targets, or full) and the main hyperparameters;
   - dataset table: name, Hub path and revision, licence, rows used, synth or catalog;
   - reward terms for RL stages (rule, judge model and endpoint kind).
4. Per-stage eval table: base, after each stage, with the same benchmarks and seeds.
5. Decontamination: exact and near-duplicate checks of every stage's data against the evals.
6. Limitations, the methods not run (online GRPO, distillation, environments) and why.
7. The "White Circle Halo Competition" line the rules require.

## Decisions to make

1. **Chain only, or chain + ablations?** Adding "base + each method alone" runs makes the card
   show each method's own effect, at about twice the compute.
2. **LoRA between stages:** merge after every stage (recommended) or stack adapters.
3. **RL stage:** offline GRPO runs on Modal today; online GRPO needs a local box with a vLLM server.
4. **Preference data:** convert `cyber_vuln_dpo` (fast), scale synth until it yields pairs (slow),
   or switch the stage to KTO.
5. **Domain and student:** cyber on `ministral3-8b-instruct` for `ft-mistral`, or another track.

## Scope for the Dec 13 cutoff

The cutoff is Dec 13, 11:59 PM PT. A three-stage chain with an eval after every stage is a lot for
one day. The version that fits:

- SFT (LoRA) on catalog general + synth cyber;
- SMPO on converted `CyberNative/Code_Vulnerability_Security_DPO`;
- offline GRPO on synth `grpo_offline`;
- the per-stage card, with online GRPO and distillation listed as not run.

Every number in the card comes from a run that can be pointed to; a missing eval stays empty.

## Audit (added 2026-12-13, later the same day)

The sections above stay as first written. This audit checks them, and the Cursor plan "Posttrain
modes pipeline" built from them, against the code and the live sidecars. Where they disagree, this
audit wins.

KTO counts were recomputed from every `datasets/out/synth/*/sidecar.jsonl` with `_answer_verdict`
and the reward rule of `build_grpo_offline_rows`, one row per non-empty completion, size-1 groups
kept, unverifiable ids skipped. The `wc -l` counts in the synth table above predate later synth runs
and no longer match the sidecars.

### Claims that hold

| Claim | Evidence |
| --- | --- |
| `_run_stack` is already the chain: exactly two stages, SFT or teacher-distill → DPO or offline GRPO, merge between | `modal/experiment_app.py` `_parse_stages`, `_run_stack` |
| The runner writes `training-config-stage-<n>.yaml` and `comparison.json` keys `base_to_intermediate` / `intermediate_to_final` | `modal/experiment_app.py` (stage files; comparison keys) |
| The card reads only the final `training-config.yaml` and joins stage names into one label | `scripts/build_model_card.py` `build` |
| The `sft-dpo` preset exists | `tracks/mistral/presets/insurance.yaml` |
| KTO needs per-device batch > 1; the Qwen recipe is the starting point | `agent-docs/training-methods/preference/kto.md`, `examples/preference/qwen3_5/kto-qwen3.5-9b-kto-mix-14k.yaml` |
| Synth DPO is empty in every domain | every `dpo.jsonl` has 0 rows |
| A domain with no lm-eval task is refused as an experiment | `experiments.py` `load_eval_spec` |
| `cyber_*`, `chemistry` and `coding_python` are not catalog domains, so compose cannot see them | `datasets/catalogs/catalog.yaml` includes |
| `cyber_vuln_dpo` needs a checker before conversion | `datasets/catalogs/cyber/entries.yaml` notes; the field is `halo_ready: false` (no `include_in_halo` field exists) |

### Findings that change the plan

**A1. Physics has no KTO data.** The "45 rows" came from `physics/grpo_offline.jsonl`, written
Dec 9 by older code: 39 of its 45 rows are size-1 groups, which `build_grpo_offline_rows` now drops.
The live `physics/sidecar.jsonl` holds one id and yields 0 KTO rows (`.prev_sidecar.jsonl` would give
31 true / 10 false, but it is not the live file). `resolve_synth_export` also refuses that stale
`grpo_offline.jsonl`, so a physics `grpo/offline` compose fails today.

**A2. KTO rows live in cyber and code.**

| Synth folder | Catalog domain | KTO true / false | lm-eval eval |
| --- | --- | ---: | --- |
| `cyber_cve` | no | 335 / 34 | — |
| `cyber_controls` | no | 294 / 15 | — |
| `cyber_advisory` | no | 188 / 36 | — |
| `cyber_attack` | no | 148 / 57 | — |
| `code` | yes | 98 / 6 | `humaneval`, `mbpp` |
| `cyber` | yes | 0 / 0 (all ids unverifiable) | `cti_mcq`, `secqa_v2`, `cybermetric_2000`, … |
| `general_worker` | yes | 8 / 8 | none (Harbor only) |
| `coding_python` | no | 4 / 8 | — |
| `chemistry` | no | 5 / 2 | — |
| `physics` (live) | yes | 0 / 0 | yes |

`code` is the only domain with rows, a catalog id and lm-eval tasks. Cyber has the most rows, but in
subfolders compose cannot reach; using them means merging the `cyber_*` KTO rows into
`synth/cyber/kto.jsonl`, as `scripts/cyber_mix.py` does for SFT. Cyber eval specs exist only on the
`qwen` and `inkling` tracks (`tracks/qwen/evals/cyber*.yaml`); the manifest track is `ft-mistral`,
which has none.

**A3. Labels are lopsided.** `code` is about 16:1 and `cyber_cve` about 10:1 true to false. TRL's
KTO guidance keeps `desirable_weight · n_true / (undesirable_weight · n_false)` between 1 and 4/3, so
the Qwen recipe's fixed weights would be off by an order of magnitude. Compose sets the weights from
the export's label counts, and the card shows the counts. At 98 / 6 the teacher nearly always passes,
so expect a small effect on `code`.

**A4. Self-distillation at `max_length: 2048` on OpenR1 would crash.** The text path tokenizes every
row at prep and an over-length row raises; OpenR1 rows are long R1 traces, and Halo's own recipe uses
`max_length: 16384`. `--train-limit` does not help, since the first rows are already long.
Self-distillation is deferred until a length-filtered OpenR1 conversion exists.

**A5. Test gap.** The KTO tests need a case where a size-1 checked group still yields a row: KTO does
not need groups, which is why it gets more rows than GRPO here.

### Revised Cursor plan

```markdown
---
name: Posttrain modes pipeline
overview: Add a KTO export and a KTO single-method mode on domains whose live sidecars yield rows, and make the existing two-stage experiment card describe every stage. Self-distillation, a third stage, SMPO and online GRPO are deferred.
todos:
  - id: pipeline-card
    content: Render each existing stack stage and the two stored comparison blocks on the model card.
    status: pending
  - id: kto-export
    content: Add build_kto_rows and kto.jsonl to synth export (one row per checked completion, size-1 groups included), with label counts in the export log.
    status: pending
  - id: kto-method
    content: Wire KTO through Mistral and Qwen templates, compose_config (weights from label counts), halo_app parse_config, and modal-commands. First target domain is code (catalog domain, humaneval/mbpp).
    status: pending
  - id: kto-cyber
    content: Optional. Merge cyber_* KTO rows into synth/cyber/kto.jsonl beside cyber_mix, and run on the qwen track, whose cyber eval specs exist.
    status: pending
  - id: self-distill-method
    content: Deferred. OpenR1 rows exceed max_length 2048 and the self-distill prep raises on an over-length row; needs a length-filtered OpenR1 conversion first.
    status: cancelled
isProject: false
---

## Changes from the previous version
- Self-distillation is deferred (A4): no template, no compose mapping, no parser branch.
- The KTO target moves from physics to code (A1, A2).
- KTO weights come from the export's label counts, not the Qwen recipe constants (A3).
- Cyber KTO is optional and needs a merge into synth/cyber plus a track with a cyber eval spec (A2).
- Order: card first (it improves the existing sft-dpo / sft-grpo runs), then KTO.

## Pipeline card
When more than one training-config-stage-<n>.yaml is present: one section per stage (method,
adapter, the hyperparameters already listed for a single run, that stage's dataset table through
describe_dataset); the results keep the base-versus-final table and add the stored
base_to_intermediate and intermediate_to_final blocks with the same metric rules. A missing block
stays absent. No new stage.json; meta.stages carries method and adapter, the stage YAML the rest.

## KTO export
build_kto_rows beside build_grpo_offline_rows: same verdicts, same skip on unverifiable, one row per
non-empty completion, size-1 groups kept. Columns: prompt (the user turn), completion (one assistant
turn), label (verdict == match and check.ok is True). Register in EXPORT_NAMES and the write_exports
builders; log n_true / n_false.

## KTO method
Template from the track's dpo_base.yaml plus beta, loss_type: kto, per-device train and eval batch 2.
Compose maps kto → kto in SYNTH_EXPORT_METHODS, refuses an empty file or one with a single label, and
sets desirable_weight / undesirable_weight so desirable_weight·n_true / (undesirable_weight·n_false)
lands in [1, 4/3]. Add the kto branch to _halo_parser_dataclasses (KTOScriptArguments + KTOConfig) and
a prepare_method_data case in modal-commands.sh. Gemma and Inkling refuse kto with a message naming
the missing template.
Run: bash posttrain/modal-commands.sh experiment --method kto --domain code

## Tests
- build_kto_rows: a [0, 1] group gives two rows with those labels; a size-1 checked group gives one
  row; an unverifiable group gives none; write_exports writes kto.jsonl.
- Compose: kto resolves kto.jsonl, refuses an empty or single-label file, and sets weights inside
  the band for a 16:1 fixture.
- parse_config accepts kto and still rejects an unknown method (self-distill included).
- Card fixture with two stage YAMLs and both comparison blocks renders two stage sections and both
  deltas.
```
