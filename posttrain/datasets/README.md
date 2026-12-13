# Datasets catalog (exportable)

`catalogs/` is the only catalog compose, convert, and validate read. `candidates/` is an
inventory and is never pasted into Halo.

Self-contained train / eval map for Halo Competition recipes. **v1** lists Hub datasets
this tree already uses — no new Hub ids, no JEPA/H0 wiring.

| File | Role |
| --- | --- |
| [`catalogs/`](catalogs/) | Active registry: index + one folder per domain mix |
| [`catalogs/catalog.yaml`](catalogs/catalog.yaml) | Index (`version`, `standalone`, `includes`) |
| [`catalogs/<domain>/`](catalogs/) | `entries.yaml` + `domain.yaml` for that mix |
| [`candidates/`](candidates/) | Inventory YAMLs (`halo_ready: false`); never paste into Halo |
| [`catalog_lib.py`](catalog_lib.py) | Merge load / `resolve_domain_halo_dataset` helpers |
| [`list_catalog.py`](list_catalog.py) | List / filter entries and domain mixes (needs PyYAML) |
| [`validate.py`](validate.py) | CPU Halo data checks (columns, mix survival, length, contamination) |
| [`convert.py`](convert.py) | alpaca / MetaMath / GSM8K-train → messages JSONL under `out/` |
| [`capture_fixtures.py`](capture_fixtures.py) | Stream real Hub rows into `fixtures/` (no hand-written rows) |
| [`test_validate.py`](test_validate.py) | unittest against captured fixtures |
| [`fixtures/`](fixtures/) | Committed parquet samples for offline validate tests |

Operator commands: [`../COMMANDS.md`](../COMMANDS.md).

## Candidate inventory (2026-12-01)

[`candidates/index.yaml`](candidates/index.yaml) indexes standalone domain catalogs imported as
lab-style inventory. It records scanned files, preset aliases and CPT mixes. Notebook-only
constants and prose-only suggestions are outside this import.

| Domain catalog | Contents |
| --- | --- |
| [general](candidates/general.yaml) | UltraChat/Tulu/Alpaca, SmolTalk, WikiText, Nemotron general CPT |
| [math](candidates/math.yaml) | MetaMath, MATH subjects, OpenR1, OpenMathInstruct/Reasoning, Nemotron math, UltraData, DAPO RL |
| [reasoning](candidates/reasoning.yaml) | Logical puzzles, PrOntoQA, Opus traces, SupraLabs, Stratos, ARC, QA CPT |
| [code](candidates/code.yaml) | Python/CodeAlpaca, Code-Reasoning, notebook/docstring/refinement pairs |
| [cyber](candidates/cyber.yaml) | Local CVE→CWE chat/pairs and Heimdall |
| [finance](candidates/finance.yaml) | Nemotron Finance and existing finance evaluation references |
| [language](candidates/language.yaml) | Scholar CPGE/Bac, Luth persona-math, French synthetic IFEval, local FR/AR lessons |
| [science](candidates/science.yaml) | General-science umbrella: MoT science, OpenScience, chemistry, SciQ/tutor/Nemotron labs; SuperGPQA-science, GPQA, Terminal-Bench-Science (stretch) |
| [physics](candidates/physics.yaml) | WebInstruct-verified/MegaScience physics; SuperGPQA-physics, Physics GRE, MMLU(-Pro) physics |
| [engineering](candidates/engineering.yaml) | Thin train (310 rows); SuperGPQA-engineering, MMLU-Pro engineering, MMLU EE |
| [biology](candidates/biology.yaml) | WebInstruct-verified/MegaScience biology; SuperGPQA-biology, MMLU-Pro bio, PubMedQA; WMDP-bio monitor |
| [teaching](candidates/teaching.yaml) | MathDial and local education lessons |
| [multimodal](candidates/multimodal.yaml) | Geometry3k, named Cauldron subsets, local image smoke data, never-train visual benchmarks |
| [alignment](candidates/alignment.yaml) | Anthropic HH preference data and local DPO smoke pairs |
| [fr_regulated](candidates/fr_regulated.yaml) | French insurance/banking/health_docs/admin/utilities open-book packs |
| [marketing_comms](candidates/marketing_comms.yaml) | Copywriting / marketing / communication: tweet writer + human-vs-AI detector (X), TikTok UGC ad scripts |
| [legal](candidates/legal.yaml) | US lawyer-advertising compliance (state bar rules, ethics opinions, AI guidance, ad-platform and federal marketing rules) and per-state law tables, from `probative-growth/legal-marketing-data` |

Each YAML uses `entries` and `domains`, so it can be inspected with the existing CLI:

```bash
python3 datasets/list_catalog.py \
  --catalog datasets/candidates/language.yaml
python3 datasets/list_catalog.py \
  --catalog datasets/candidates/math.yaml --show-domain math
```

The original Halo entries are included for context. New `labs_` entries preserve source
configurations (splits, revisions, processors, columns, caps, weights and restrictions) under
`lab_configurations`; **these settings are inventory provenance, not Halo CLI arguments**. Multiple
variants are alternatives, not a request to concatenate them. A dataset can appear both as
an existing Halo entry and as an imported lab entry with different formatting/windows.

All imported candidates have `halo_ready: false`, `submission_ready: false`, and
`include_in_halo: false`. Evaluation entries remain `train_policy: never`, even when the Hub
split is named `train` (EnigmaEval). Local paths are tree-relative and are not bundled;
`export: true` identifies a Hub source, not a licence or redistribution approval.

To promote a candidate, select its configuration, port the data transformation, pin and validate
its source and held-out split, then register it in `catalogs/<domain>/entries.yaml` and update
that domain's `domain.yaml` mix. CPT/SSL, multimodal, preference and RL sources require their
corresponding Halo method/data path; they are not automatically chat-SFT compatible. Candidate
YAMLs preserve lab-style mix and preset provenance in `lab_configurations` and `source:` fields;
after promotion, treat Halo fields as authoritative.

## Multiple datasets per domain

Yes. Each **domain** under `domains:` can list:

- `train_sources[]` — several entry refs + `mix_weight_intent` + `include_in_halo`
- `eval_benchmarks[]` — several entry refs with `role: primary|secondary|guard`
- `halo_dataset` — Halo `dataset:` **list** (only messages-ready sources)

**`mix_weight_intent` vs Halo `dataset_ratio`:** catalog `mix_weight_intent` is
documentation only (intent for a future mix). Halo `dataset_ratio` is the fraction of
each source to **keep**, not a mixing weight. `list_catalog.py --show-halo-dataset`
never emits `mix_weight_intent` as `dataset_ratio`. Chat SFT has no real weighted mixing;
`token_sources` weights apply only to pre-tokenized datatrove folders.

Atomic Hub rows stay in `entries[]` (one train and/or one eval role). Domains compose them.

| domain | #train sources | #eval sets | Halo paste-ready mix? |
| --- | --- | --- | --- |
| general | 3 (UltraChat, Tulu-3, Alpaca) | 1 (IFEval) | yes (UltraChat + Tulu-3) |
| math | 5 (OpenR1, MetaMath, Hendrycks alg/geo, GSM8K train) | 2 (GSM8K test, MATH-500) | yes (OpenR1 only until others convert) |
| code | 1 | 2 (HumanEval, MBPP) | no (convert alpaca first) |
| finance | 1 | 1 (MMLU finance bundle) | no |
| language | 1 (Scholar FR) | 1 (FrenchBench suite) | yes |
| cyber | 1 (Heimdall) | 2 | yes, after `convert.py` |
| reasoning | 1 (Bespoke-Stratos) | 3 | yes, after `convert.py` |
| physics / engineering / biology | 2 each (filter + convert) | 2–3 (SuperGPQA field + MMLU-Pro + guards) | no (convert first) |
| medicine | 3 (MedMCQA train, MedQA train, FrenchMedMCQA train) | 5 (MedQA primary, MedMCQA + MMLU-Pro health + FrenchMedMCQA secondary, MMLU clinical guard) | no (multiple-choice; convert first) |
| science (umbrella) | 6 | 6 (incl. sub-domains, WMDP-bio monitor, TB-Science stretch) | no (MoT science: licence + length filter) |
| insurance / banking / health_docs / admin / utilities | 1 each (local JSONL) | 1 domain + FR guard | yes (`posttrain/datasets/out/fr_regulated/…`) |
| fr_regulated | 5 (insurance-weighted pilot mix) | 5 domain + FR guard | yes (`pilot_mix_train.jsonl`) |

French regulated packs live under [`fr_regulated/`](fr_regulated/README.md). Rebuild with `python datasets/fr_regulated/build_examples.py`.

```bash
python datasets/list_catalog.py --domains
python datasets/list_catalog.py --show-domain math
python datasets/list_catalog.py --show-halo-dataset general
```

### Paste a domain mix into Halo

```yaml
# from: list_catalog.py --show-halo-dataset general
dataset:
- HuggingFaceH4/ultrachat_200k@train_sft
- allenai/tulu-3-sft-mixture
conversation_field: messages
```

Never put eval benchmarks (`train_policy: never`) into `dataset:`.

## Schema

**Entry** (`entries[]`):

| Field | Meaning |
| --- | --- |
| `id` | Stable slug |
| `domain` / `sector` / `task` / `knowledge` | Filter tags |
| `status` | `wired_halo` · `repo_known` · `eval_only` |
| `halo_ready` | Train pasteable into Halo today |
| `export` | Hub-only (safe to copy out) |
| `train` | One Hub train source (or null) |
| `eval` | **List** of held-out benchmarks (or null) |

**Domain** (`domains.<name>`):

| Field | Meaning |
| --- | --- |
| `train_sources` | `{ref, mix_weight_intent, include_in_halo}` → entry ids |
| `eval_benchmarks` | `{ref, role}` → entry ids |
| `halo_dataset` | Ready-only list for Halo YAML |
| `halo_ready` | True if `halo_dataset` is non-empty / usable |

`train_policy`: `ok` · `train_split_only` · `never`.

## Conversion spec

An entry whose Hub rows are not `messages` declares the shape under `train.convert`;
`convert.py` writes `out/<entry>.messages.jsonl`, and `validate.py` checks that file.

```yaml
train:
  hf_path: org/name
  revision: <commit sha>
  convert: {kind: columns, system: system, user: question, assistant: answer}
  # or: {kind: messages, column: conversations, role_key: from, content_key: value,
  #      system_column: system, max_total_chars: 8000}
  halo_dataset: [posttrain/datasets/out/<entry>.messages.jsonl]
```

`human` / `gpt` roles map to `user` / `assistant`. A row with an empty turn, an unknown role,
no final assistant turn or more than `max_total_chars` is dropped. `exclude_overlap:
[{hf_path, split, subset}]` also drops rows that repeat a benchmark item (`contamination.py`).

```bash
uv run --group local python datasets/convert.py --entry cyber_heimdall -n 0
# Harbor inventories → instruction-only seeds (then synth template --seeds):
uv run --group local python datasets/convert.py --entry ultracyber -n 200
uv run --group local python datasets/convert.py --entry ultraterminal_hard -n 200 --with-solution
# OpenCodeInstruct high-score slice (never -n 0):
uv run --group local python datasets/convert.py --entry code_opencodeinstruct -n 2000
# CyberNative DPO after a checker keeps the pair:
uv run --group local python datasets/convert.py --entry cyber_vuln_dpo -n 50 \
  --checker 'python path/to/checker.py'
```

## Prepare a domain for Halo (convert + Hub publish)

Domains with `halo_ready: false` (for example `medicine`) cannot be composed until their
train sources are messages on the Hub. `prepare.py` converts each source, drops eval
overlap, publishes one public dataset per source, and writes `out/ready/<domain>.yaml`
for compose. It does not edit `catalogs/`.

```bash
# full train splits (medicine ≈ 196k rows) — use --limit for a smoke
# HF_TOKEN in posttrain/.env publishes Hub datasets; without it, local JSONL is enough for Modal
uv run --group local python datasets/prepare.py --domain medicine
uv run --group local python datasets/prepare.py --domain medicine --limit 200
# then compose / modal-commands.sh train (train runs prepare automatically)
python scripts/compose_config.py compose \
  --method sft --domain medicine --student ministral3-8b-instruct
```

Prepare runs on your laptop before Modal, so the Modal `huggingface` secret does not apply.
A later prepare whose sidecar revisions still match the catalog skips the Hub upload.
`--force` re-converts and re-uploads. Non-commercial or unresolved licenses are refused.

## Contamination

1. Never train on `eval.*.train_policy: never` or test splits under `train_split_only`.
2. Domain `include_in_halo: false` sources need messages (or other Halo) conversion first.
3. Local `data/*.jsonl` tutors stay out of this catalog.

## Validate / convert (CPU, no credits)

```bash
uv sync --group local
# Capture real Hub fixtures once (committed under fixtures/)
uv run --group local python datasets/capture_fixtures.py
uv run --group local python datasets/validate.py --domain general --method sft -n 200
uv run --group local python datasets/validate.py --config configs/sft_path_check.yaml --skip-overlap
uv run --group local python datasets/convert.py --entry instruct_alpaca -n 200
# Flip catalog halo_ready only after validate.py PASSes on the converted JSONL / Hub push.
uv run --group local python datasets/test_validate.py
```

## Commands

```bash
python datasets/list_catalog.py
python datasets/list_catalog.py --halo-ready
python datasets/list_catalog.py --domain math
python datasets/list_catalog.py --domains
python datasets/list_catalog.py --show-domain general
python datasets/list_catalog.py --show-halo-dataset math_openr1
```

## Export

```bash
cp -a datasets /path/to/hackathon-repo/datasets
```

## Multi-student × multi-domain

Compose a Halo YAML from a catalog domain + student (+ teacher for distill):

```bash
python scripts/compose_config.py list domains
python scripts/compose_config.py compose \
  --method sft --domain math --student ministral3-3b-base
```

Registry: [`../tracks/mistral/models.yaml`](../tracks/mistral/models.yaml).
Operator card: [`../COMMANDS.md`](../COMMANDS.md) §4. Domains that are not `halo_ready` need
`datasets/prepare.py` (or `modal-commands.sh train`, which runs it) before compose.

## Sample a Qwen4 defensive cyber mix

Run from the checkout root with the workshop environment. Each repeated
`--sample SOURCE=N` selects exactly N unique prompts without replacement
before splitting. Omit a source to exclude it. The sampler refuses shortages,
resolves duplicate prompts in source name order and checks both partitions
against the cyber evaluation suite. It targets 20% validation rows per source
with `--heldout-fraction 0.2`, keeping shared scenario IDs, CVEs and prompt
n-gram matches together. Singletons stay in training. The resulting local
DatasetDict uses its fixed `test` partition for loss at step zero and after
training. Use the same generated recipe and full held-out split across runs.
Changing the sample can change validation membership. The companion metadata
records validation counts and a SHA256 fingerprint. This loss measures fit on
the sampled data distribution. Score the separate cyber suite for capability.

```bash
posttrain/.venv/bin/python posttrain/datasets/convert.py --entry ultraterminal_cyber -n 100
posttrain/.venv/bin/python -m posttrain.scripts.cyber_mix --seed 1234 \
  --sample cyber_heimdall=106 --sample cyber_controls=6 --sample cyber_attack=6 \
  --sample cyber_cve=5 --sample ultraterminal_cyber=4 --sample ultracyber=1 \
  --reviewed posttrain/datasets/out/ultracyber.reviewed.txt
```

Use the printed YAML directly with Halo. The ordinary domain command still
composes Heimdall alone. The generated companion metadata records the sampling
seed, eligible counts, selected counts and conversation hashes. Reuse identical
input exports and ordering to reproduce a mix.

- Heimdall requires its full converted export. The controls, ATT&CK and CVE
  sources use supported rows from the respective local synth enriched exports
  for classification, risk scoring and prioritization.
- UltraTerminal uses Cedar authorization seeds to derive permit/forbid inventories.
  These labels describe declared effects only. They do not predict request outcomes.
- UltraCyber reads kept repair rows from `datasets/out/synth/cyber/sidecar.jsonl`
  at the catalog train revision. Review the prompt and answer for defensive scope,
  correctness and self-contained context. For each accepted row, put the value of
  `digest([{"role":"user","content":row["question"]},{"role":"assistant","content":row["assistant"]}])`
  from `posttrain.scripts.cyber_mix` on its own line in the review file.
  A changed answer requires fresh review.

### Assessment sampling

The optional source `red_scope` reads `assessment-reviewed/cyber_assessment/enriched.jsonl`
under datasets/out. It requires the NIST source ID, a supported verdict and a
final option matching the reference. The reviewed export is local. Omit this
source on a fresh checkout until the export is available. The separate
`red_reporting` source provides 12 original synthetic finding-writing examples
in the checkout. Both support independent quotas.

From the repo root, with the local pilot exports available, run

```bash
posttrain/.venv/bin/python -m posttrain.scripts.cyber_mix \
  --sample red_scope=10 --sample red_reporting=12 --sample cyber_heimdall=32 \
  --sample ultraterminal_cyber=58 --sample cyber_controls=6 --sample cyber_cve=5 \
  --sample cyber_attack=6 --sample ultracyber=1 --reviewed posttrain/datasets/out/ultracyber.reviewed.txt
```

Pair the printed recipe with `tracks/qwen/evals/cyber-assessment.yaml`.
The two assessment tasks use 8 scope and evidence questions and 12 paired
reporting questions. The latter change a condition within each pair. Keep
both sets out of training. Report per-task results as small diagnostic samples.
