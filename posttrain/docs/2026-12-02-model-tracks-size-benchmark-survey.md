# Halo model tracks: recent releases, artifact sizes and reported benchmarks

Snapshot: **2026-12-02**. This report extends the competition audit with a model inventory; it is separate because that audit covers tracks and workshop readiness, not release/file/benchmark evidence. No weights downloaded, local benchmarks run, or Halo training compatibility established.

## Scope and how to read the ranking

The requested ranges are interpreted as **decimal model-weight GB**, not parameter billions or GPU capacity: 1–4, >4–12, >12–24, >24–32. A 24 GB artifact does not imply it can train on a 24 GB GPU. KV cache, activations, gradients, optimizer state and runtime allocations are additional. Quantized inference formats may require a different checkpoint for Halo training.

The official competition names six model families: gpt-oss, Gemma, Mistral, Inkling, Nemotron and Muse; each has optimization and post-training tracks. Hugging Face allows other Hub models. Modal, Baseten, Nebius, Firecrawl, OpenRouter, Lovable, White Circle and AWS are integration/overall tracks, not additional mandated model families. [Competition source](https://whitecircle.com/halo/competition).

The inventory covers every result returned by six completed publisher queries (534 repositories), including variants, specialists and older anchors. Google is filtered to `gemma`, NVIDIA to `nemotron`; other organizations are listed in full. This is **not all models on Hugging Face**, all corporate releases, or a claim that every repository qualifies for the competition. Qwen, MiniCPM and SmolLM are a selected HF-track supplement. Repository creation/last-modification dates are recorded separately and must not be presented as release dates. “Recent” discovery emphasizes 2026; older current families remain included.

Files:

- [Full publisher inventory](../resources/model-survey-2026-12-02/publisher-inventory.csv): includes repo dates and companion flags.
- [Machine-readable model/artifact evidence](../resources/model-survey-2026-12-02/models.yaml): exact selected filenames, bytes, revisions, source URLs and score provenance.
- [Flat sizes and scores](../resources/model-survey-2026-12-02/artifact-sizes-and-scores.csv): sortable comparison.

**Ranking rule:** descending published GPQA Diamond score where a source identifies that benchmark. This is a **provisional ordering of reported scores**, not a controlled quality leaderboard. Publishers use different prompts, inference budgets and harnesses. No confidence intervals or significance claims are inferred. Q = score belongs to the evaluated quantized variant; P = parent checkpoint score used only as a shortlist proxy for another artifact; C = publisher checkpoint result. P must not be read as a measured score of the listed quantization. No scores are imputed for missing models; non-Diamond GPQA and incompatible indexes are not merged.

## Recent families by track

| Track | Current/recent families found | Useful ≤32 GB direction | Main limitation |
| --- | --- | --- | --- |
| OpenAI / gpt-oss | gpt-oss 20B/120B; safeguard 20B/120B | Native 20B is about 13.76 GB | 2025 family remains current in this inventory; privacy-filter is a different task/family |
| DeepMind / Gemma | Gemma 4 E2B, E4B, 12B, 26B-A4B, 31B; IT/base, QAT and companion variants | Official QAT exports span ~3.35–17.65 GB text-only | E2B/E4B are effective sizes; actual stored checkpoints are much larger |
| Mistral | Ministral 3 3B/8B/14B Base/Instruct/Reasoning; Small 4 119B; Medium 3.5 128B; Large 4 1T; Leanstral | Ministral official Q4 text weights ~2.15/5.20/8.24 GB | Large 4 now has public repository entries, superseding the October local note; large families exceed these bands |
| Thinking Machines / Inkling | Inkling, Small, 2 Small; **2 Mini released Nov 20** | 2 Mini main mixed-precision checkpoint ~19.53 GB | Looped MoE; support for another Inkling generation does not establish Halo support for Mini |
| NVIDIA / Nemotron | Nano 4B/30B, Super 120B, Ultra 550B; 3.5 Lightning, Bolt E4B/74B, Super VL; Labs Dory/Sigma/diffusion; retrieval/audio specialists | Nano 4B, Dory 4B, Bolt E4B; larger quantized Lightning/Bolt | Several architectures and task types; “Nemotron” does not guarantee one interchangeable loader |
| Meta / Muse | Glimmer 30B; Spark Open 816B-A42B; quantized and draft companions | Glimmer official Q4 ~16.76 GB text-only | The 3B assistant repo is a speculative drafter, not a standalone small Muse |
| HF open track | Selected Qwen3.5 small models, Qwen3.8 27B, MiniCPM5 1B/2B, SmolLM3 | Broad size ladder | No dedicated Qwen/MiniCPM track; this supplement is deliberately non-exhaustive |

Sources: [OpenAI](https://huggingface.co/openai/models), [Google](https://huggingface.co/models?author=google&search=gemma), [Mistral](https://huggingface.co/mistralai/models), [Thinking Machines](https://huggingface.co/thinkingmachines/models), [NVIDIA](https://huggingface.co/collections/nvidia/nvidia-nemotron-v3), [Meta](https://huggingface.co/meta-models). Exact enumeration endpoints and commits are in models.yaml. Model sizes in names are descriptive, not measured bytes.

## Size-band ordering by reported GPQA Diamond

Text-only GGUF files exclude separately listed vision projectors. Safetensors selections include the model components stored in those files. These are therefore different modality packages; the YAML records optional projector additions. All candidates still need participant-rule checks and a Halo smoke test.

### 1–4 GB

| Order | Model / artifact | Track | Weight GB | GPQA Diamond % | Evidence |
| --- | --- | --- | ---: | ---: | --- |
| 1 | [Nemotron Labs Dory 4B Q5_K_M (2 loops)](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF) | Nemotron | 3.673 | 72.41 | [P](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16) |
| 2 | [Ministral 3 3B Reasoning Q4_K_M](https://huggingface.co/mistralai/Ministral-3-3B-Reasoning-2512-GGUF) | Mistral | 2.147 | 53.40 | [P](https://huggingface.co/mistralai/Ministral-3-3B-Reasoning-2512) |
| 3 | [Gemma 4 E2B QAT Q4_0](https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf) | Gemma | 3.350 | 43.40 | [P](https://huggingface.co/google/gemma-4-E2B-it) |

Unranked on this metric:

- [Nemotron 3 Nano 4B Q4_K_M](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF): **2.837 GB**. Card reports GPQA 53.2 without identifying Diamond in the table; excluded from Diamond ordering.
- [Qwen3.5 0.8B published weights](https://huggingface.co/Qwen/Qwen3.5-0.8B): **1.747 GB**. HF-track alternative, not a dedicated Qwen partner track. Small .8B/2B card labels GPQA without Diamond, so omitted from Diamond ordering.
- [MiniCPM5 1B published weights](https://huggingface.co/openbmb/MiniCPM5-1B): **2.161 GB**. HF-track alternative. 2B card marks GPQA-Diamond with a dagger; retain as publisher-reported and verify protocol before comparison.

### >4–12 GB

| Order | Model / artifact | Track | Weight GB | GPQA Diamond % | Evidence |
| --- | --- | --- | ---: | ---: | --- |
| 1 | [Gemma 4 12B QAT Q4_0](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf) | Gemma | 6.976 | 78.80 | [P](https://huggingface.co/google/gemma-4-12B-it) |
| 2 | [Qwen3.5 4B published weights](https://huggingface.co/Qwen/Qwen3.5-4B) | Hugging Face | 9.320 | 76.20 | [C](https://huggingface.co/Qwen/Qwen3.5-4B) |
| 3 | [Nemotron Labs Dory 4B BF16 (2 loops)](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16) | Nemotron | 7.951 | 72.41 | [C](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16) |
| 4 | [Ministral 3 14B Reasoning Q4_K_M](https://huggingface.co/mistralai/Ministral-3-14B-Reasoning-2512-GGUF) | Mistral | 8.240 | 71.20 | [P](https://huggingface.co/mistralai/Ministral-3-14B-Reasoning-2512) |
| 5 | [MiniCPM5 2B published weights](https://huggingface.co/openbmb/MiniCPM5-2B) | Hugging Face | 5.034 | 70.20 | [C](https://huggingface.co/openbmb/MiniCPM5-2B) |
| 6 | [Ministral 3 8B Reasoning Q4_K_M](https://huggingface.co/mistralai/Ministral-3-8B-Reasoning-2512-GGUF) | Mistral | 5.199 | 66.80 | [P](https://huggingface.co/mistralai/Ministral-3-8B-Reasoning-2512) |
| 7 | [Gemma 4 E4B QAT Q4_0](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-gguf) | Gemma | 5.155 | 58.60 | [P](https://huggingface.co/google/gemma-4-E4B-it) |
| 8 | [Ministral 3 3B Reasoning safetensors](https://huggingface.co/mistralai/Ministral-3-3B-Reasoning-2512) | Mistral | 7.698 | 53.40 | [C](https://huggingface.co/mistralai/Ministral-3-3B-Reasoning-2512) |
| 9 | [Gemma 4 E2B IT safetensors](https://huggingface.co/google/gemma-4-E2B-it) | Gemma | 10.247 | 43.40 | [C](https://huggingface.co/google/gemma-4-E2B-it) |

Unranked on this metric:

- [Nemotron 3 Nano 4B BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16): **7.947 GB**. Hybrid Mamba/Transformer; Halo path unverified. GPQA table variant unspecified.
- [Nemotron 3.5 Bolt E4B Q4_K_M](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB): **6.180 GB**. Name says 4GB but selected file is about 6.18 GB. Derived from Gemma 4 E4B; dual-track eligibility requires organizer confirmation.
- [Nemotron Labs Sigma 3B Instruct](https://huggingface.co/nvidia/Nemotron-Labs-Sigma-3B-instruct): **7.672 GB**. Released 2026-11-12 per card. Diffusion parallel decoding; not assumed compatible with ordinary Halo autoregressive SFT. No comparable score extracted.
- [Qwen3.5 2B published weights](https://huggingface.co/Qwen/Qwen3.5-2B): **4.548 GB**. HF-track alternative, not a dedicated Qwen partner track. Small .8B/2B card labels GPQA without Diamond, so omitted from Diamond ordering.
- [SmolLM3 3B published weights](https://huggingface.co/HuggingFaceTB/SmolLM3-3B): **6.150 GB**. HF-owned alternative; published benchmarks separate thinking modes. Not assigned a single GPQA score in this survey.

### >12–24 GB

| Order | Model / artifact | Track | Weight GB | GPQA Diamond % | Evidence |
| --- | --- | --- | ---: | ---: | --- |
| 1 | [Nemotron 3.5 Bolt 74B IQ2 GGUF](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF) | Nemotron | 22.018 | 86.43 | [P](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB) |
| 2 | [Gemma 4 31B QAT Q4_0](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf) | Gemma | 17.651 | 84.30 | [P](https://huggingface.co/google/gemma-4-31B-it) |
| 3 | [Muse Glimmer 30B Q4_K_M](https://huggingface.co/meta-models/Muse-Glimmer-30B-GGUF) | Muse | 16.757 | 83.50 | [P](https://huggingface.co/meta-models/Muse-Glimmer-30B) |
| 4 | [Gemma 4 26B-A4B QAT Q4_0](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf) | Gemma | 14.439 | 82.30 | [P](https://huggingface.co/google/gemma-4-26B-A4B-it) |
| 5 | [Qwen3.5 9B published weights](https://huggingface.co/Qwen/Qwen3.5-9B) | Hugging Face | 19.306 | 81.70 | [C](https://huggingface.co/Qwen/Qwen3.5-9B) |
| 6 | [Gemma 4 12B IT safetensors](https://huggingface.co/google/gemma-4-12B-it) | Gemma | 23.920 | 78.80 | [C](https://huggingface.co/google/gemma-4-12B-it) |
| 7 | [Nemotron 3.5 Lightning 30B NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4) | Nemotron | 21.562 | 75.44 | [Q](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4) |
| 8 | [gpt-oss-20b native MXFP4](https://huggingface.co/openai/gpt-oss-20b) | gpt-oss | 13.761 | 71.50 | [C](https://deploymentsafety.openai.com/gpt-oss) |
| 9 | [Ministral 3 8B Reasoning safetensors](https://huggingface.co/mistralai/Ministral-3-8B-Reasoning-2512) | Mistral | 17.836 | 66.80 | [C](https://huggingface.co/mistralai/Ministral-3-8B-Reasoning-2512) |
| 10 | [Gemma 4 E4B IT safetensors](https://huggingface.co/google/gemma-4-E4B-it) | Gemma | 15.993 | 58.60 | [C](https://huggingface.co/google/gemma-4-E4B-it) |

Unranked on this metric:

- [Nemotron 3.5 Bolt E4B BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16): **15.993 GB**. Gemma-derived 8B stored / approximately 4B effective. More appropriate training starting point than a GGUF, but Halo path unverified.
- [Nemotron Labs Sigma 8B Instruct](https://huggingface.co/nvidia/Nemotron-Labs-Sigma-8B-instruct): **16.988 GB**. Released 2026-11-12 per card. Diffusion parallel decoding; not assumed compatible with ordinary Halo autoregressive SFT. No comparable score extracted.
- [Inkling 2 Mini mixed NVFP4/MXFP8](https://huggingface.co/thinkingmachines/Inkling-2-Mini): **19.526 GB**. Released 2026-11-20. Main checkpoint only; optional mtp.safetensors adds 0.636 GB. 26.4B total / 3.4B active, 5.4B effective with loops. Inference card recommends 32 GB memory; Halo looped-model training unverified.

### >24–32 GB

| Order | Model / artifact | Track | Weight GB | GPQA Diamond % | Evidence |
| --- | --- | --- | ---: | ---: | --- |
| 1 | [Qwen3.8 27B FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) | Hugging Face | 30.390 | 89.20 | [P](https://huggingface.co/Qwen/Qwen3.8-27B) |
| 2 | [Nemotron 3.5 Bolt 74B IQ2 safetensors](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB) | Nemotron | 24.084 | 86.43 | [Q](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB) |
| 3 | [Ministral 3 14B Reasoning safetensors](https://huggingface.co/mistralai/Ministral-3-14B-Reasoning-2512) | Mistral | 27.890 | 71.20 | [C](https://huggingface.co/mistralai/Ministral-3-14B-Reasoning-2512) |

## Benchmarks that should remain separate

- **Inkling 2 Mini:** its card reproduces AA Intelligence Index **v5.0 = 20.1**, alongside Qwen3.8-27B 20.1, Muse Glimmer 6.3 and Gemma 4 31B 4.4. This is an index, not GPQA percentage, and does not evaluate the GGUF alternatives listed above. It cannot be added to the GPQA ranking. [Source](https://huggingface.co/thinkingmachines/Inkling-2-Mini).
- **Bolt E4B Q4_K_M:** the publisher reports **BFCL-v3 67.31** and **IFBench 64.00**. These make it worth considering for tool use/instruction following even though no GPQA Diamond score was extracted. Its same-card comparisons use their own quantized formats, not necessarily Google's QAT export. [Source](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB).
- **Nano 4B:** card reports GPQA 53.2 and AIME25 78.5; the extracted GPQA row does not specify Diamond, so it remains outside that ranking. [Source](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16).
- **gpt-oss-20b:** high-effort AIME 2025 is **91.7 without tools**, versus **98.7 with tools**. The report uses GPQA Diamond **71.5 without tools**, rather than its with-tools score. [Source](https://deploymentsafety.openai.com/gpt-oss).
- **Dory:** the parent model's GPQA changes with loop count: 69.19 / 72.41 / 72.16 for 1 / 2 / 4 loops. The ranking selects **2 loops**, explicitly; that does not prove equal latency or quality after Q5 quantization. [Source](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16).
- **MiniCPM5-2B:** the source marks its 70.2 GPQA-Diamond result with a dagger. It is retained as a reported score, with evaluation provenance unresolved here. Do not interpret the small numerical gaps as significance. [Source](https://huggingface.co/openbmb/MiniCPM5-2B).

## Size and packaging findings

1. **Gemma E2B QAT:** text weights ~3.350 GB; with its ~0.987 GB projector, ~4.336 GB. The E4B equivalents are ~5.155 and ~6.146 GB. Full E2B/E4B safetensors are ~10.247/~15.993 GB. Effective parameter names do not describe storage. [E2B files](https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf/tree/main).
2. **Bolt E4B “4GB”:** current GGUF is ~6.180 GB; projector adds ~0.992 GB. It belongs in >4–12 GB by the requested decimal file-size definition. The mismatch with the model's name is recorded, not silently reconciled. [Files](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB/tree/main).
3. **Bolt 74B “24GB”:** safetensors are ~24.084 GB, putting them just inside >24–32 GB. Official GGUF text weights are ~22.018 GB, or ~23.752 GB with projector. Different serialization and GB/GiB conventions matter at the boundary. [Files](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF/tree/main).
4. **Do not sum entire repositories.** Mistral includes consolidated and sharded copies; gpt-oss includes root HF shards plus `original/`. GGUF repos can contain several alternative quantizations. The evidence records exactly one representation per row.
5. **Do not count draft models as standalone candidates.** MTP, DFlash, assistant and LiLiCorr files are optional companions. Inkling Mini's main checkpoint is ~19.526 GB, plus ~0.636 GB if MTP is included. Muse has a separate projector and drafter.
6. **No verified ≤1 GB complete artifact is claimed here.** Aggressive third-party quantization could create more candidates, but it needs its own file/quality verification; parameter arithmetic alone is not evidence.

## Which ones are useful for this workshop?

These are engineering priorities, not another benchmark ranking:

| Goal | First candidates | Existing dataset fit | Halo work still needed |
| --- | --- | --- | --- |
| Mistral + HF + Modal entry | Ministral 3 3B/8B Base or Instruct, Reasoning as a reference | French/math, CVE→CWE | Existing configs are scaffold only; prove loader and short training run |
| Add DeepMind | Gemma 4 E2B/E4B or 12B if allowed | Same frozen French/math task | Verify dense/effective-size architecture support; MoE recipe support is not proof |
| Add NVIDIA with a small model | Nano 4B; Bolt E4B BF16 as an alternative | Tool-use/structured output, narrow task SFT | Mamba versus Gemma-derived architecture, trainer and export checks |
| Research stretch | Dory 4B or Sigma 3B/8B | Reasoning/code | Looped/diffusion training paths and organizer acceptance; not ordinary drop-in SFT |
| Add OpenAI | gpt-oss-20b | Math/code | Halo cookbook, chat template, memory budget and quantized-to-training load path |
| Add Meta | Muse Glimmer | Same task, larger model | Correct model integration and training footprint; GGUF inference fit is insufficient |
| Add Thinking Machines | Inkling 2 Mini | Same task or agentic extension | Confirm this latest looped family in the competition branch before committing compute |
| Small HF-only fallback | MiniCPM5-1B/2B, Qwen3.5 small models | Existing registry/dataset work | Prove Halo support and task evaluation; no other vendor track implied |

The official [GPT-OSS cookbook](https://whitecircle.com/halo/docs/cookbooks/halo-gpt-oss-cookbook) and [Gemma MoE cookbook](https://whitecircle.com/halo/docs/cookbooks/halo-gemma4-moe-cookbook) show multi-GPU recipes. Their existence does not establish single-H100 feasibility for our chosen settings. The [Mistral Small 4 cookbook](https://whitecircle.com/halo/docs/cookbooks/halo-mistral4-moe-cookbook) explicitly distinguishes computed full-model fit from measured execution. No new candidate has been added to the active student/teacher registry by this survey.

Bolt E4B is derived from Gemma 4 E4B. That makes dual-family eligibility an interesting organizer question, **not an automatic entitlement to both tracks**. Similarly, NVIDIA-published quantizations of another vendor's model do not automatically become Nemotron entries.

## Outside the requested bands and specialist releases

gpt-oss-120b, full Muse Glimmer BF16, Muse Spark 816B, Inkling/Inkling Small/Inkling 2 Small, Mistral Small 4/Medium 3.5/Large 4, and Nemotron Super/Ultra exceed 32 GB in the representations reviewed or are clearly much larger families. The repository inventory retains them rather than silently dropping their tracks.

The inventory also retains recent Mistral multimodal embeddings, Shieldstral, Voxtral, LIDstral and Timestral; Google specialist Gemma releases; NVIDIA retrieval/reranker/ASR/parse/vision/diffusion releases; OpenAI privacy-filter and safeguards. Their task-specific scores cannot be fairly merged into a language-model GPQA ranking. Exact specialist-track eligibility was not verified. NVIDIA Labs Sigma instruct cards date release to November 12, 2026; Dory's card dates release to October 16. These newer research families are recorded without assuming they work in Halo.

## Verification limits and next checks

- Inventory enumeration and weight bytes were read from public Hub APIs; selected cards were read directly. Each selected model revision is saved. No model execution, GPU memory profiling, or quantization quality test occurred.
- Some sources disagree on parameter counts or apparent release dates. File bytes and card-stated releases take precedence over names and repository timestamps for their respective purposes.
- Rankings exclude models with no matching metric; they do not prove a global best model in any size band. A fair final ranking needs the **exact deployable artifacts**, same harness, prompts, reasoning/token budget, task split and hardware measurement.
- Participant-only track rules, acceptance, credits and competition-branch compatibility remain separate prerequisites. Public instructions require competition-branch ancestry; obtaining a model from the Hub is not sufficient submission preparation.
