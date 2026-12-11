# White Circle Halo post-training audit · 12 December 2026

**Recommendation.** Keep the submission focused on French insurance document QA with Halo LoRA SFT on `mistralai/Ministral-3-8B-Instruct-2512-BF16` (`ft-mistral`). Fix scoring and reproducibility before another training run. Banking and administration offer transfer checks if the model trains only on insurance. If training uses the mixed pack, report them as in-domain evaluations.

This snapshot covers the local `work` tree, including pending French builder, catalog, Modal and preset changes and ignored local artifacts. A fresh clone will differ. The private origin and public fork parent checked out, the recorded base is an ancestor of both work and upstream competition, and no monitored upstream rule files differed. The acknowledgment is recorded. App installation was not independently verified.

## Findings in priority order

1. **The evaluation rewards copying.** In [the scorer](../hub/tasks/fr_regulated/utils.py), an answer passes with citation IDs and a prefix of the support span. The [builder](../datasets/fr_regulated/build_examples.py) includes both in the excerpt. A refusal can pass on a keyword alone. All four displayed metrics return the same flag. On the current local insurance eval, returning only the input preceding the first `Question` passed **208/456**, including **192/192 answer** and **16/96 decision refusal** items. Banking and admin each gave 212/456, including four PII false positives each. Gold responses passed 456/456 per pack. These are scorer diagnostics, not model results. Require a correct requested value or decision separately from supporting evidence. Test wrong answers with valid citations, copied passages and disclosures containing refusal keywords. Compute each behavior rate on its own eligible examples. Keep a versioned scorer.
2. **The French pack cannot be rebuilt from Git alone.** [Ignore rules](../.gitignore#L22) exclude the source manuals, and generated train and evaluation files are also absent from Git. The loader skips missing folders. The README anticipates a Hub pack, but the [manifest](../../competition/submission.yaml) supplies no dataset or eval location. Provide a pinned, redistributable source or pack with hashes and a tested restore command. Fail on missing required splits. Verify a clean checkout before claiming reproducibility.
3. **The measured pilot and current data differ.** All four local comparison files use 11 insurance items. The [latest local comparison](../runs/experiments/mistral-20261211T161422Z-35ca18e8/comparison.json) records 7/11 base and 11/11 trained, seed 1234, zero-shot, one repeat, claim disabled. It establishes no score for the expanded pack. Treat inspected examples as development data. Reserve fresh documents, wording and issuers for final evaluation. Freeze hashes and score both checkpoints under identical settings across three seeds with a French retention check.
4. **Mix composition can change silently.** [The builder](../datasets/fr_regulated/build_examples.py#L438) always rewrites pilot_mix_train.jsonl from the selected domains. A single-domain rebuild can replace the combined mix. The catalog describes five domains and insurance weighting. The current file has three equal contributions. Build the mix explicitly, check counts and record the actual sampling rule. Halo dataset_ratio controls retention. Catalog mix_weight_intent is descriptive.
5. **Synthetic exports can drift across runs.** [RunWriter](../synth/writer.py#L27) truncates train and sidecar on open. Physics currently has zero train rows, two sidecar records, 55 enriched rows and 45 offline GRPO rows. Check provenance before reuse. Stage each run separately and promote a complete set with input hashes. [Compose](../scripts/compose_config.py#L250) requires a catalog domain even for synthetic data. Chemistry has 19 local SFT rows and a taxonomy entry but no catalog domain. The coding_python directory also lacks a catalog key. Register intended domains or map aliases explicitly.

## Workshop map

[Catalog](../datasets/catalog.yaml) → conversion or preparation → [config composition](../scripts/compose_config.py) → [Halo on Modal](../modal/halo_app.py) or local Halo → [evaluation and release](../modal/release_app.py). Track directories exist for Mistral, Qwen and Gemma. The manifest selects Mistral. Modal uses the image's Halo. Small-model helper runs are exploratory. Use explicit track and student IDs and preserve the generated recipe for the submission.

### Catalog and local datasets

The active YAML has **27 domains and 112 entries**. Of these entries, 69 are eval-only, 34 are repo-known without Halo readiness, four are repo-known and ready, and five are wired and ready. All nine ready entries have train policy ok. The [candidate inventory](../datasets/candidates/) has **165 entries across 17 files** excluding the index. Counts are records, potentially overlapping across files. Candidate status gives no permission to train or redistribute.

| Domain group | Current route |
|---|---|
| general, math, language | Ready Hub references for UltraChat and Tulu 3, OpenR1 Math, and Scholar French respectively |
| cyber, reasoning | Ready local Heimdall and Stratos exports with 21,254 and 5,227 rows |
| insurance, banking, admin, fr_regulated | Ready local French packs and combined mix |
| health_docs, utilities | Paths declared, readiness false, empty local files |
| code, finance, physics, engineering, biology, science, medicine, privacy, tool_use, customer_support | Train sources listed, direct catalog readiness false. Check preparation or synthetic routes individually |
| aa_intelligence_v3, aa_intelligence_v5, invoice_reconciliation, knowledge_work, general_worker | Evaluation references, no catalog train sources. general_worker also has a synthetic route |
| document_intake | No catalog train sources or benchmarks |

Other local exports include 182,822 converted MedMCQA rows, 64,711 in its ready file and eight Bitext support rows. File presence alone establishes neither eligibility nor successful training. Pin source revisions, licenses and splits. Keep eval-only rows out of training.

### French packs

[Deterministic generation](../datasets/fr_regulated/README.md) expands fictional manuals without a teacher API. Each populated domain has 1,520 training prompts over 80 sections from four manuals and 456 evaluation prompts over 24 sections from three manuals. Each section produces 19 variants. The combined train file has 4,560 rows. Evaluation totals 1,368 rows across nine manuals. Each domain has 192 answers, 96 decision refusals, 96 PII refusals and 72 abstentions.

Exact within-domain prompt and excerpt intersections between train and eval were empty. This check uses the user message and the text before the first `Question` respectively. It does not exclude semantic overlap or shared templates. Report by manual and label, and account for the small number of independent documents. The local mixed eval preset selects insurance, banking, admin and French BoolQA on one seed.

### Synthetic generation

[Taxonomy](../synth/taxonomy.yaml) and [settings](../synth/config.yaml) control [generation](../synth/generate.py). API writers are distinct from logit-distillation teachers in track registries.

| Mode | Domains | Main checks |
|---|---|---|
| Template | physics, math, biology, engineering, chemistry, cyber | Reference comparison, judge, optional fallback and revision, benchmark overlap at template release |
| Grounded | insurance | Seed evidence, claim matching and label checks. Lexical support does not prove semantic correctness |
| Code | code | Sandboxed execution and output checks |
| Tool trace | general_worker | Structured workplace traces |

Defaults select DeepSeek V4 Flash as writer, GLM 5.4 as judge and GPT-OSS Safeguard 20B for labels. Student scoring defaults off and names Inkling 2 Small. Verify the rollout model before describing pairs as on-policy for Ministral. Publishing defaults enabled, private and append. Use `--no-publish` for local work. No provider availability or remote dataset state was verified.

[Exports](../synth/export.py) support SFT, prompts, traces, student-derived length-matched DPO and offline GRPO groups. [Template release validation](../synth/release.py) checks kept attempts, matching evidence, duplicate prompts and benchmark coverage. Judge-only and program-verified examples should be reported separately. The [publisher](../synth/publish.py) calls this validator specifically for templates. Verify equivalent evidence and contamination coverage for other modes before release.

| Local directory | Train rows | DPO rows | Offline GRPO rows |
|---|---:|---:|---:|
| physics | 0 | 0 | 45 |
| code | 6 | 0 | 0 |
| chemistry | 19 | 0 | 2 |
| general_worker | 8 | 0 | 8 |
| coding_python | 2 | 0 | 10 |
| cyber | 2 | 0 | 0 |
| math | missing | missing | missing |

Math has three prompts and five sidecar records. Counts exclude hidden backups and Hub caches. Empty DPO files are consistent with student scoring being off. These files provide no evidence that a specific checkpoint consumed them.

## Verification and release

Local helper tests passed from the repository root using the existing workshop environment.

```bash
posttrain/.venv/bin/python -B -m unittest discover -s posttrain/datasets/fr_regulated -p 'test*.py'
posttrain/.venv/bin/python -B -m unittest discover -s posttrain/tests -p 'test_synth*.py'
```

The French suite passed 22 tests and the synthetic suite passed 126. The shared-document failure printed by the verifier is an expected negative test. No Halo training, GPU evaluation, external generation or publication was performed.

Before submission, reconcile the README and submission description with the measured run. Fill the manifest's reproduction command, hardware, recipe, training and evaluation commands, dataset, checkpoint, results, reuse, agents, artifacts and public links from verified evidence. Confirm public availability of the model, datasets, writeup and required post, and the final public fork branch. Leave final review off until explicitly authorized. The recorded cutoff is 13 December at 11:59 PM PT, 14 December at 07:59 UTC.
