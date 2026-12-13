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
