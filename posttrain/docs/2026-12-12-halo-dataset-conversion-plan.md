# Halo dataset conversion plan for post-training

**Decision proposed for ft-mistral.** Run the first comparison on the existing French document SFT pack. In parallel, make the workshop report which training methods each source can support. Add the simplest missing conversions first. Collect new feedback only where a method requires it.

This is a design and audit of checkout `fb13080d` on 2026-12-12. Proposed features below are future work. The [format guide](2026-12-12-halo-training-and-eval-datasets.md) has JSONL examples and [Halo's format reference](../../agent-docs/data/dataset-formats.md) defines the trainer inputs.

## What we have today

I counted [catalog](../datasets/catalog.yaml) entries by whether they have a training section. The 27 domains are mixes and can share sources.

| Source status | Count | Interpretation |
|---|---:|---|
| Ready for chat training | 9 | Four Hub references and five generated files |
| Needs preparation, policy `ok` | 18 | Check format, source terms, quality and evaluation overlap |
| Needs preparation, policy `train_split_only` | 12 | Restrict to the source training split before any conversion |
| Policy `review_required` | 8 | Leave out until the recorded concerns are resolved |
| Evaluation without training data | 70 | Includes IFEval, whose status is `repo_known` |
| **Total** | **117** | **47 training sources and 70 evaluation entries** |

Nine domains currently have `halo_ready: true`. The count matches the number of ready sources by coincidence. General uses two sources and the French pilot reuses three packs.

| Domain | Available input | Evaluation starting point |
|---|---|---|
| General | UltraChat `train_sft` and Tulu 3 SFT | IFEval |
| Math | OpenR1 Math | GSM8K test, after a contamination check |
| Language | Scholar `scholar_all`, retain attribution | French Bench |
| Reasoning | Stratos, 5,227 local conversations | BBH, MuSR and ARC Challenge |
| Cyber | Heimdall, 21,254 local conversations | Catalog knowledge benchmarks |
| Insurance, banking, admin | 1,520 local conversations per pack | 456 held-out rows per pack |
| French regulated documents | 4,560 conversations in the combined pilot | All three pack evaluations and French BoolQA |

The local counts describe generated files under `datasets/out/`. They are absent from a clean clone. I checked JSON parsing, nonempty message text, a user turn and a final assistant turn. I did not download the four Hub datasets, verify licensing externally, tokenize the files or train a model. These are availability checks, not benchmark results.

**French pilot.** Each pack has four training document IDs and three held-out IDs. The source train and evaluation files shared no document IDs or exact first prompts within each pack. Many questions reuse a small number of documents. Check near duplicates and report results per document as well as per question. Use the [SFT config](../tracks/mistral/configs/sft_fr_regulated_ministral3_8b_instruct.yaml) and [full evaluation preset](../tracks/mistral/evals/fr_regulated.yaml). The catalog's primary task alone covers insurance. The recipe's 1% random validation split measures familiar documents. Reserve separate development documents for choosing checkpoints if document generalization is the goal.

**Preparation gaps.** Health documents and utilities have paths but zero local training and evaluation rows. MedMCQA has 182,822 converted rows and 64,711 rows in a file named `ready`. Bitext has eight sample rows. No domain preparation records were present in `datasets/out/ready/`. File names alone cannot establish provenance or preparation status. The five Harbor entries and xLAM have no domain training reference. Customer support and document intake have no catalog evaluation references.

## Options considered

| Approach | Benefit | Cost |
|---|---|---|
| Add a converter for every source and trainer pair | Fast for a single experiment | Repeats split, role and provenance handling across methods |
| Convert everything to SFT messages first | Reuses the current preparation path | Loses rejected answers, numeric scores, tool state and independent references |
| Normalize each source once and export by available feedback | Preserves the information needed for multiple methods | Requires a shared validation step and explicit routing |

Choose the third approach incrementally. Keep existing chat inputs and synthetic exports working. Use small adapters for existing source shapes. Avoid a new mandatory intermediate file or a copy of the whole corpus for every method.

## What needs converting

| Sources | Work required | First useful output |
|---|---|---|
| Alpaca, MetaMath, GSM8K train | Reuse the registered converters. Keep the final answer separately for grading and the worked response for imitation. | SFT, then verifiable prompts where the answer parser passes tests |
| Hendrycks algebra and geometry | Add a shared problem and solution mapping. Verify actual split names and answer extraction on fixtures. | SFT from train only |
| WebInstruct physics, engineering, biology, chemistry and OpenScience | Configure the existing columns converter for question/answer or input/output after checking the field names. Keep subject filters. | SFT without inventing reasoning steps |
| OpenCodeInstruct | Choose the existing score-filtered conversion or validate the Clean messages subset. Avoid mixing overlapping versions. | SFT |
| Finance Nemotron | Check roles, attribution, length and overlap. Preserve document context. | SFT |
| MedMCQA, MedQA and FrenchMedMCQA | Reuse the three MCQ converters. Test option order, zero-based indices, letter keys and multiple correct answers. | SFT plus a separately validated answer key |
| Gretel PII, Nemotron PII and Bitext | Reuse column mappings. Serialize entities and spans as stable JSON and verify offsets against untouched text. Add task-specific scoring. | Extraction or support SFT |
| ToolACE and xLAM | Preserve tool schemas, call IDs, arguments and observations. Test template rendering and gated access. | Tool-use SFT after validation |
| Existing preference source | Reuse the checked pair converter. Allow an explicitly selected pair file through composition. | DPO, SMPO or reward modeling |
| Harbor task bundles | Keep instruction seeds separate from verified solutions. Require admissible rows, split boundaries and permissions. | Seeds first, verified conversations or environments later |
| Health documents and utilities | Generate independent train and evaluation packs before enabling their domains. | French document SFT |

Hold the three review-required cyber sources, document-grounded finance variant, French insurance legal seed, EU compliance data and two MegaScience entries for review. Mixture of Thoughts science also has a licensing warning in its notes despite `train_policy: ok`. Resolve that warning and inspect token lengths first. Catalog policy alone cannot establish permission to redistribute a dataset for the competition.

## Export by method

Preserve source ID, revision, original split, problem or document group ID and converter version in an accompanying record. Keep grading answers, private hints and checks out of the student prompt. Split before creating variants. Every derivative inherits the source group and split.

| Halo method | Required information and output | Refuse or flag |
|---|---|---|
| SFT and teacher distillation | A verified demonstration in `messages`. Teacher distillation also needs a compatible teacher config. | Missing reply, invalid roles or truncation that removes the supervised answer |
| Self-distillation | Conversation plus a separately configured privileged answer | Hint present in the student input |
| DPO, SMPO and reward modeling | Shared `prompt` plus distinct assistant message lists in `chosen` and `rejected` | Different questions, identical replies or unsupported preference |
| KTO | `prompt`, `completion` and a Boolean `label` from real feedback | Missing label or a string such as `"false"` |
| Offline GRPO | One prompt per row, multiple nested `completions` and aligned finite `rewards` | Singletons, mismatched lengths or unverifiable scores. Count ties separately. |
| Online GRPO and online SDPG | `prompt` and a grader-compatible `answer` | Unparseable target, missing grader or leaked answer |
| Environmental GRPO | Initial prompt, environment-specific state and a reference where required | Missing environment, tool contract or success condition |

A worked solution can support SFT immediately. DPO needs a defensible comparison. Offline GRPO needs scored candidates for the same prompt. Generate candidates on training prompts only. Keep the grader version and candidate IDs. Never fabricate negatives or assign rewards from answer position.

## Fix the existing exports first

The [composer](../scripts/compose_config.py) currently supports SFT, teacher distillation, DPO and offline GRPO. The last two read synthetic files directly. The [converter](../datasets/convert.py) can separately emit preference pairs. Those files need an explicit route into composition.

All inspected local synthetic DPO files were empty. The [exporter](../synth/export.py) looks for length-matched student successes and failures. Report counts for missing student attempts, missing verdicts, one-sided outcomes and length filtering. Inspect those counts before spending compute on additional samples. Teacher attempts alone cannot fill this path.

| Local offline GRPO export | Singleton | Multiple candidates, tied | Different rewards |
|---|---:|---:|---:|
| Physics | 41 | 4 | 0 |
| Chemistry | 0 | 2 | 0 |
| Coding Python | 8 | 2 | 0 |
| Cyber CVE | 0 | 1 | 0 |
| General worker | 0 | 0 | 8 |
| **Total** | **49** | **9** | **8** |

The current exporter skips singletons and the composer rejects them. Rebuild stale files from their original records before evaluating readiness. Report all ties, including all-correct and all-wrong groups. Keep raw attempts for audit. Block a training export with zero informative groups. Eight groups with reward variation justify a format check only. Verify grader correctness and domain routing separately.

## Implementation order and acceptance checks

1. **Report readiness without writing files.** Extend [catalog resolution](../datasets/catalog_lib.py) and [validation](../datasets/validate.py) to report domain, method, selected source, file or Hub reference, allowed split, row counts, evaluation mapping and blocking reason. Distinguish an unverified Hub reference from a locally validated export. Flag unused entries, empty files, missing evaluation tasks and stale preparation records. Keep existing `halo_ready` behavior for chat recipes.
2. **Share method checks.** Run the same row checks after conversion and before composition. Stream JSONL, report bounded examples by ID and count every exclusion. Test malformed messages, empty files, nonfinite rewards, ties, wrong splits, duplicate IDs and stale source revisions. Preserve the existing singleton rejection.
3. **Add simple mappings.** Extend [catalog conversion specs](../datasets/catalog.yaml) for Hendrycks, WebInstruct and OpenScience. Reuse the existing column adapter where possible. Add fixtures for missing values, multiline solutions and nested labels. Make preparation records distinct by source, split, revision, method and conversion settings. Keep local checks independent of publication.
4. **Route real feedback.** Let the composer select a validated prepared file or the existing synthetic export explicitly. Reject ambiguous inputs. Test a valid preference pair through DPO and a scored group through offline GRPO. Add SMPO and reward modeling using the same pair validator. Add KTO, self-distillation and online methods only with matching configs, fixtures and launch checks.
5. **Verify the whole path.** Rebuild from clean inputs, check exact and near overlap against frozen evaluation data, render with the target tokenizer and inspect loss masks. Run small Halo image checks before full training. Keep `dataset_ratio` as a keep fraction. Never copy `mix_weight_intent` into it.

For the competition comparison, run the same evaluation command for base and trained checkpoints with fixed task versions, decoding, seeds and sample counts. Include a general regression check. Record the data generation recipe, licenses, attribution, dataset versions and reproducible artifacts. Keep final evaluation data outside conversion, reward tuning and checkpoint selection. Publication is a separate participant decision.
