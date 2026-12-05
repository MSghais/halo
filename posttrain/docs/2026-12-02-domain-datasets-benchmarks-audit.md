# Domain datasets and benchmarks: audit and candidates

**Date:** 2026-12-02  
**Status:** Audit and proposal. No catalog, config or code changes; no training or evaluation run.  
**Data:** [candidates.csv](../resources/dataset-audit-2026-12-02/candidates.csv) (license, gating, revision, split sizes, columns per Hub id).

## How this was checked

- All 50 distinct `hf_path` values in `datasets/catalog.yaml` and `datasets/candidates/*.yaml` were looked up in the Hub API.
- New candidates came from web search, Hub search and prior knowledge, then went through the Hub and dataset-viewer APIs. The search was not exhaustive.
- Token lengths use the `Ministral-3-3B-Base-2512` tokenizer with `configs/templates/ministral3-ultrachat.jinja`, on up to 200 rows per source (four blocks of 50). These are samples, not full-corpus figures.
- Task names were read from the `lm-eval` 0.4.9.2 and 0.4.13 wheels. No task was executed.
- Licenses are Hub tags or card text, not a legal review.

## Fix before adding data

| # | Finding | Evidence | Suggested action |
| --- | --- | --- | --- |
| 1 | **The only math train source mostly exceeds `max_length: 2048`.** `math` is marked `halo_ready` on OpenR1-Math-220k alone. | 88% of 200 sampled rows exceed 2048 tokens, 59% exceed 4096; median 5040 | Add a short-solution source, raise `max_length`, or filter by length. Check what Halo does with long rows (not verified here). |
| 2 | **The repo chat template drops `reasoning_content` and rejects `tool` turns.** | Nemotron-Math-v2 (`high_part00`): median 956 tokens as rendered, 12,347 with reasoning; 44 of 150 rows raised on `tool`. Nemotron-Science-v1 MCQ: 282 vs 1000. | Do not add these as they are: training would silently lose the traces. |
| 3 | **MathDial overlaps GSM8K test.** | Exact normalized question match: 5 of 2262 train rows and 200 of 599 test rows are in GSM8K test | Drop the 5 train rows, never train on MathDial test. Applies to `anatiagent/mathdial-chat` too if it keeps the same splits and questions. |
| 4 | **`math_500` is skipped by evaluation although a task exists.** | `hendrycks_math500` loads `HuggingFaceH4/MATH-500` | Set `task: hendrycks_math500` in `hub/benchmarks.yaml`, add the `math` extra to the `lm-eval` install in `modal/release_app.py`, then confirm the metric key on a smoke run. |
| 5 | **`lm-eval` floats.** | `>=0.4.9,<0.5` currently allows 0.4.13 | Pin one version so baseline and candidate runs match. |
| 6 | **Licenses are not recorded as a field.** | See the license table below | Add `license` and `revision` to each catalog entry. |
| 7 | **Two catalogued ids have moved.** | `SupraLabs/reasoning-corpus-4K-5M-v1` → `mithulaartigala/…`; `lmms-lab/ai2d` → `lmms-lab-encoder/ai2d` | Check the new owner, then update and pin. |

For scale on finding 1: UltraChat has 7% of sampled rows over 2048 tokens and Tulu-3 has 2%.

## What we have

| Layer | State |
| --- | --- |
| Active catalog (`catalog.yaml`, used by compose, convert, validate) | 5 domains: general, math, code, finance, language. Paste-ready train: general and math only. |
| Domain inventory (`candidates/*.yaml`) | 11 domains, 100 entries, 3 marked `halo_ready`. The imported lab candidates are all disabled and not composable. |
| Evals mapped in `hub/benchmarks.yaml` | 9: GSM8K, IFEval, HumanEval, MBPP, BoolQ, 3 MMLU slices, MATH-500 (no task) |
| In the catalog but not in `benchmarks.yaml` | 6 FrenchBench tasks (task names exist in `lm-eval`) |

| Domain | Train today | Eval today | Main gap |
| --- | --- | --- | --- |
| general | UltraChat, Tulu-3 (ready); Alpaca (NC) | IFEval | No general knowledge guard |
| math | OpenR1 (ready, long); MetaMath, MATH, GSM8K train (convert) | GSM8K, MATH-500 | Short ready-to-train source |
| code | python_code_instructions_18k | HumanEval, MBPP | Verified, permissive train data |
| finance | Nemotron Finance | MMLU slices, BoolQ | No finance reasoning eval |
| language | Scholar, Luth (disabled candidates); local FR/AR files | FrenchBench | No active train source; no Arabic eval |
| reasoning | 6 Hub candidates | none | No eval |
| science | SciQ (NC), Nemotron CC sample | none | No eval |
| teaching | mathdial-chat | none | No eval; see finding 3 |
| cyber | Heimdall; local CVE→CWE files | none | No eval |
| alignment | HH-RLHF | none | No eval |
| multimodal | Cauldron subsets, geometry3k | MathVista, MMMU and others | Outside a text-only plan |

### Licenses of catalogued sources that need a decision

| Class | Datasets |
| --- | --- |
| Non-commercial | `tatsu-lab/alpaca`, `allenai/sciq`, `nvidia/Nemotron-Math-HumanReasoning` |
| `other` (read the card) | `nvidia/Nemotron-CC-v2.1` (manual gate), `nvidia/Nemotron-CC-Math-v1`, `nvidia/Nemotron-Pretraining-Dataset-sample`, `codeparrot/github-jupyter-text-code-pairs`, `theblackcat102/codex-math-qa` |
| None declared in Hub metadata | `iamtarun/python_code_instructions_18k_alpaca`, `HuggingFaceTB/smoltalk`, `HuggingFaceM4/the_cauldron`, `HuggingFaceH4/MATH-500`, `open-r1/DAPO-Math-17k-Processed`, `anatiagent/mathdial-chat`, `andersonbcdefg/code_search_pairs_processed`, `Code-Refinement/utf_20_refs_pairs`, `lmms-lab/ai2d` |
| Upstream terms to check | `nohurry/Opus-4.6-Reasoning-3000x-filtered` is tagged Apache-2.0, but its name indicates outputs of a proprietary model |

## What we can add: training data

"Format" is what is needed before Halo SFT. "Messages" means the column exists; it still has to pass `validate.py`.

| Domain | Dataset | Rows | License | Format | Note |
| --- | --- | ---: | --- | --- | --- |
| general | [allenai/Dolci-Instruct-SFT](https://huggingface.co/datasets/allenai/Dolci-Instruct-SFT) | 2.15M | ODC-By | messages | 2% over 2048; some turns carry function-call fields |
| general | [HuggingFaceTB/smoltalk2](https://huggingface.co/datasets/HuggingFaceTB/smoltalk2) | multi-config | mixed, per source | messages | Pick configs and check each license |
| general | [nvidia/Nemotron-SFT-Instruction-Following-Chat-v3](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Instruction-Following-Chat-v3) | 407k | ODC-By, CC-BY-4.0, Apache-2.0, other | unverified | Row preview failed |
| math | [project-numina/NuminaMath-1.5](https://huggingface.co/datasets/project-numina/NuminaMath-1.5) | 896k | Apache-2.0 | convert problem/solution | **Short** (median ~1,700 characters). Filter on `solution_is_valid`. Check overlap with MATH-500. |
| math | [meta-math/MetaMathQA](https://huggingface.co/datasets/meta-math/MetaMathQA) (have) | 395k | MIT | converter exists | **Short.** No exact `original_question` match with GSM8K test; rewritten variants not checked. |
| math | [nvidia/OpenMathInstruct-2](https://huggingface.co/datasets/nvidia/OpenMathInstruct-2) (have) | 14M, 1M subset | CC-BY-4.0 | convert | Length not measured |
| math RL | [allenai/RLVR-MATH](https://huggingface.co/datasets/allenai/RLVR-MATH) | 7.5k | none declared | messages + ground truth | Needs a verifier |
| reasoning | [open-thoughts/OpenThoughts-114k](https://huggingface.co/datasets/open-thoughts/OpenThoughts-114k) | 114k | Apache-2.0 | convert conversations | Length not measured; expect long traces |
| reasoning | [allenai/Dolci-Think-SFT-32B](https://huggingface.co/datasets/allenai/Dolci-Think-SFT-32B) | 2.25M | ODC-By | messages | Length and template fit not measured |
| code | [bigcode/self-oss-instruct-sc2-exec-filter-50k](https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k) | 50k | ODC-By | convert instruction/response | Execution-filtered |
| code | [nvidia/OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct) | 5M | CC-BY-4.0 | columns unverified | Large; subsample |
| code | [ise-uiuc/Magicoder-OSS-Instruct-75K](https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K) | 75k | MIT | convert problem/solution | |
| code | [open-r1/codeforces-cots](https://huggingface.co/datasets/open-r1/codeforces-cots) | 48k | CC-BY-4.0 | messages | Use a decontaminated config |
| finance | [nvidia/Nemotron-SpecializedDomains-Finance-v1](https://huggingface.co/datasets/nvidia/Nemotron-SpecializedDomains-Finance-v1) (have) | 51k | CC-BY-4.0 | **has `messages`** | Catalog says `prompt`. Sampled rows are 10-K/10-Q document QA with an empty system turn. Validate, including length. |
| finance | [Josephgflowers/Finance-Instruct-500k](https://huggingface.co/datasets/Josephgflowers/Finance-Instruct-500k) | 518k | Apache-2.0 | convert system/user/assistant | Aggregate; check provenance |
| French | [kurakurai/scholar](https://huggingface.co/datasets/kurakurai/scholar) (have) | 30k | ODC-By | messages | 0% over 2048 |
| French | [kurakurai/luth-sft](https://huggingface.co/datasets/kurakurai/luth-sft) (have) | multi-config | ODC-By | messages | Includes a Scholar config, do not double count. Persona-math config: 26% over 2048. |
| French | [angeluriot/french_instruct](https://huggingface.co/datasets/angeluriot/french_instruct) | 276k | MIT | convert `conversation` | |
| French, Arabic | [CohereLabs/aya_dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset) | 202k, all languages | Apache-2.0 | filter language, convert | Human-written |
| Arabic | [AdaMLLab/smolkalam-arabic-conversational-sft](https://huggingface.co/datasets/AdaMLLab/smolkalam-arabic-conversational-sft) | multi-config | Apache-2.0 | messages | Translated from SmolTalk2, per search summary |
| science | [nvidia/Nemotron-Science-v1](https://huggingface.co/datasets/nvidia/Nemotron-Science-v1) | 226k | CC-BY-4.0 | blocked by finding 2 | 24% of MCQ rows over 2048 with reasoning |
| science | [TIGER-Lab/WebInstruct-CFT](https://huggingface.co/datasets/TIGER-Lab/WebInstruct-CFT) | 4k / 50k / 600k | Apache-2.0 | convert alpaca-style | |
| science | [MegaScience/MegaScience](https://huggingface.co/datasets/MegaScience/MegaScience) | 1.25M | CC-BY-NC-SA-4.0 | convert | Non-commercial |
| cyber | [trendmicro-ailab Primus](https://huggingface.co/datasets/trendmicro-ailab/Primus-Instruct) (Instruct, Reasoning, Seed) | unverified | ODC-By | gated (auto) | |
| cyber | [Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset](https://huggingface.co/datasets/Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset) | 53k | Apache-2.0 | convert system/user/assistant | |
| cyber | [xamxte/cve-to-cwe](https://huggingface.co/datasets/xamxte/cve-to-cwe) | 235k train | CC-BY-4.0 | convert | Has validation and test splits; could replace the unexportable local files |
| teaching | [eth-nlped/mathdial](https://huggingface.co/datasets/eth-nlped/mathdial) | 2.3k | CC-BY-4.0 | split `conversation` string | Prefer over `mathdial-chat`; see finding 3 |
| teaching | [Eedi/Question-Anchored-Tutoring-Dialogues-2k](https://huggingface.co/datasets/Eedi/Question-Anchored-Tutoring-Dialogues-2k) | 55k messages | CC-BY-NC-4.0 | group messages into dialogues | Non-commercial |
| preference | [nvidia/HelpSteer3](https://huggingface.co/datasets/nvidia/HelpSteer3) | 38k | CC-BY-4.0 | derive chosen/rejected | |
| preference | [allenai/Dolci-Instruct-DPO](https://huggingface.co/datasets/allenai/Dolci-Instruct-DPO) | 260k | ODC-By | chosen/rejected | |

Left out: `KodCode/KodCode-V1-SFT-R1` and `ServiceNow-AI/R1-Distill-SFT` (non-commercial); `PrimeIntellect/SYNTHETIC-2-SFT-verified` (no declared license, 92% of sampled rows over 8192 characters).

## What we can add: benchmarks

All rows are evaluation only. "Task" is the `lm-eval` name; "none" means a custom harness is needed.

| Domain | Benchmark (Hub id) | Task | n | License / access |
| --- | --- | --- | ---: | --- |
| general | `TIGER-Lab/MMLU-Pro` | `mmlu_pro` | 12,032 | MIT |
| general | `allenai/IFBench_test` | none | 300 | none declared |
| math | `HuggingFaceH4/MATH-500` (have) | `hendrycks_math500` | 500 | none declared |
| math | `qintongli/GSM-Plus` | `gsm_plus` | 10,552 | CC-BY-SA-4.0 |
| math | AIME 2025 | `aime25` (loads `math-ai/aime25`) | 30 | `MathArena/aime_2025` copy is CC-BY-NC-SA-4.0; the task's source was not checked |
| math | `MathArena/hmmt_feb_2026` | none | 33 | CC-BY-NC-SA-4.0 |
| reasoning | BBH (`lukaemon/bbh`) | `bbh` | 27 subtasks | none declared |
| reasoning | MuSR (`TAUR-Lab/MuSR`) | `leaderboard_musr` | 756 | CC-BY-4.0 |
| reasoning, science | `Idavidrein/gpqa` Diamond | `gpqa_diamond_zeroshot` | not checked | CC-BY-4.0, gated (auto) |
| science | `allenai/sciq` test | `sciq` | 1,000 | CC-BY-NC-3.0; do not train on SciQ test |
| science | `allenai/openbookqa` | `openbookqa` | 500 | unknown |
| code | HumanEval+ | `humaneval_plus` | 164 | Apache-2.0; runs model code |
| code | MBPP+ | `mbpp_plus` | 378 | Apache-2.0; runs model code |
| code | `bigcode/bigcodebench` | none | 1,140 | Apache-2.0 |
| French | `CohereLabs/Global-MMLU` fr | `global_mmlu_full_fr` (full), `global_mmlu_fr` (lite) | 14,042 full; 400 lite | Apache-2.0 |
| French | `CohereLabs/include-base-44` French | `include_base_44_french` | not checked | Apache-2.0 |
| French | `facebook/belebele` | `belebele_fra_Latn` | 900 | CC-BY-SA-4.0 |
| Arabic | Global-MMLU, INCLUDE, Belebele | `global_mmlu_ar`, `include_base_44_arabic`, `belebele_arb_Arab` | 400 lite; 552; 900 | as above |
| finance | `kensho/bizbench` | none | 4,673 | Apache-2.0 |
| finance | `PatronusAI/financebench` | none | 150 | CC-BY-NC-4.0 |
| cyber | `AI4Sec/cti-bench` | none | 5,610 across 6 configs | CC-BY-NC-SA-4.0 |
| cyber | `tihanyin/CyberMetric` | none | 80 to 10,000 | Apache-2.0 |
| cyber | `cais/wmdp` cyber | `wmdp_cyber` | 1,987 | MIT. Measures hazardous-knowledge proxies: use as a safety guard, not a score to raise. |
| teaching | `AI-for-Education/pedagogy-benchmark` | none | not checked | MIT, gated (auto) |
| teaching | MathTutorBench | none | not checked | Code on GitHub; the Hub id tried did not resolve |
| safety | `walledai/XSTest`, `walledai/HarmBench` | none checked | not checked | gated (auto) |

Whether each n can resolve the expected effect belongs to the owner's freeze worksheet in [POSTTRAINING.md](../POSTTRAINING.md).

## Which domain to push

Judged on data readiness and eval availability only, with submissions closing December 10:

| Option | For | Against |
| --- | --- | --- |
| **Math (recommended)** | Short permissive sources, existing converters and fixtures, `lm-eval` tasks for primary and secondary evals | Common choice; GSM8K variants need overlap checks |
| French education | More distinctive; short `messages` data under ODC-By; several permissive evals | Thinner train pool; multiple-choice evals may not reflect tutoring quality |
| Finance | Permissive document-QA data | No ready finance reasoning task |
| Cyber, teaching | Distinctive | Need a custom eval harness |

## Proposed order of work

1. Findings 3, 4 and 5: small changes that protect evaluation.
2. Convert MetaMathQA or NuminaMath-1.5, run `validate.py` with the Ministral config, and add it to the `math` mix.
3. Add `license` and `revision` to catalog entries.
4. Promote only the chosen domain into `catalog.yaml`, with one primary eval and one guard such as IFEval or MMLU-Pro.
5. Add its tasks to `hub/benchmarks.yaml` and smoke them with `--limit`.

## Not verified

- No dataset was converted, validated by `validate.py`, or run through Halo.
- Overlap was checked only for MathDial and MetaMathQA against GSM8K, by exact normalized question.
- The `humaneval` and `mbpp` metric keys in `hub/benchmarks.yaml` were not confirmed by a run.
- Gated datasets were not accessed.
- Competition rules on external data are still unrecorded in [TRACK.md](../resources/TRACK.md).
