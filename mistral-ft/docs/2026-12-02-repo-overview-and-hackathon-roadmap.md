# Repository overview and hackathon roadmap

Reviewed: 2026-12-02.

This repository is a useful post-training experimentation scaffold, but it does not yet contain a demonstrated hackathon result. The highest-value next step is to turn the existing data, configuration and compute tooling into one measured, reproducible model improvement.

## Review scope

Reviewed repository documentation, configuration composition, data validation and Modal run logging. The existing five local tests passed, the domain listing worked, and the local Halo launch preview succeeded. No training or cloud jobs were launched, and remote Modal results were not inspected. Absence of local results does not establish that no remote runs exist.

## Current capabilities

| Area | Implemented capability | Main gap |
| --- | --- | --- |
| Data | Catalogs, format conversion, schema checks and sampled contamination checks | Only general and math are currently marked ready for Halo |
| Configuration | Student × teacher × domain composition; tokenizer-family compatibility checks | Active model registry is narrow; broader surveys are research inventory |
| Training | SFT and teacher-distillation configs; Modal H100 launcher | No training result recorded locally |
| Tracking | Metadata, logs, persistent volumes and Trackio integration | No consolidated quality, cost or performance comparison |
| Evaluation | Benchmark references and experiment-planning worksheet | `eval/` is empty; task, metric, baseline and success criteria are unfrozen |
| Compression | Documented pruning → distillation → quantization proposal | No implemented pruning/export pipeline or measured size/quality result |

Main entry points:

- [Post-training plan](../POSTTRAINING.md): candidate recipes, experiment freeze and execution gates.
- [Config composer](../scripts/compose_config.py): generates experiment configurations and metadata.
- [Model registry](../models.yaml): active students and teachers.
- [Dataset tooling](../datasets/README.md): catalogs, validation and conversion.
- [Modal launcher](../modal/halo_app.py): remote parsing, launch previews and GPU execution.
- [Operator commands](../COMMANDS.md): local and cloud workflows.

## Feasible project directions

| Direction | Fit with the repository | Assessment |
| --- | --- | --- |
| Task-specific Ministral: SFT versus 8B→3B distillation | Existing configs and model registry | Recommended primary direction |
| Compact math specialist | Enabled math data and benchmark references | Fastest route to measurable results; differentiation needs more than ordinary fine-tuning |
| French educational specialist | Language and teaching catalogs provide candidate sources | More distinctive demo; requires training-data preparation and credible evaluation |
| Code specialist | Conversion tooling and benchmark references | Feasible after data preparation; needs isolated execution for code evaluation |
| Approximately 1 GB model | Detailed compression proposal | Stretch goal; pruning, recovery, quantization and deployment add uncertainty |
| Reusable experiment runner for other hackathons | Portable catalogs and configuration composition | Useful platform direction after completing one end-to-end example |

Recommendation: choose one task, one student and one teacher, then compare baseline, SFT and distillation under controlled conditions. Measure task quality, general capability retention, training cost and inference footprint. Expand the model inventory only when it serves a specific experiment.

## Competition fit

Mistral post-training is the intended entry. Hugging Face post-training and Best use of Modal are potential additional fits, subject to participant requirements and a corresponding scope update. A smaller distilled model does not itself demonstrate an optimization to Halo's training implementation.

The public competition page checked on December 2 lists 22 tracks, permits multiple-track submissions and gives December 10 as the submission deadline. These public descriptions do not establish eligibility or replace participant-specific requirements. Source: [official Halo competition page](https://whitecircle.com/halo/competition).

Acceptance, credits and official pins remain unrecorded locally rather than proven unavailable. Update [TRACK.md](../resources/TRACK.md) before planning competition compute. See also the [competition tracks audit](2026-12-01-competition-tracks-audit.md).

## Prioritized enhancements

### 1. Complete the evaluation loop

Freeze the task, held-out examples, primary metric and success criteria in the existing worksheet. Save per-example predictions and scores under identical decoding settings. Include a relevant instruction-tuned baseline alongside the base model and a general-capability guard benchmark.

Deliverable: one repeatable evaluation command and a baseline results file that later runs can be compared against.

### 2. Make runs fully reproducible

Save the resolved configuration, repository commit, model and dataset revisions, seed, image digest and artifact hashes with each run. Current metadata records commands and timing, but does not fully identify the inputs needed to reproduce a result.

Deliverable: a run manifest sufficient to reconstruct each comparison.

### 3. Strengthen data validation

The exclusion logic in [validate.py](../datasets/validate.py) sometimes matches whole dataset paths rather than exact dataset/subset/split identities. This can reject legitimate training splits when the same dataset also supplies evaluation. Make these checks split-aware and test both allowed train splits and forbidden evaluation splits.

Evaluation download failures and skipped token-length checks can currently remain warnings. Add a strict preflight mode for submission runs, requiring the intended checks to complete. Sampled n-gram overlap checks should retain their sample sizes and limitations in reports; they do not prove full-corpus decontamination.

Deliverable: a preflight report that distinguishes passed, failed and unperformed checks.

### 4. Turn logs into comparable results

Collect task score, peak GPU memory, tokens per second, elapsed time, cost estimate and checkpoint bytes automatically. Preserve partial metadata and logs on launch exceptions and interruptions, in addition to ordinary nonzero process exits.

Deliverable: a results table generated from run artifacts rather than assembled manually.

### 5. Make the checkout independently usable

Commands run from this repository root. Links that pointed outside this checkout are replaced with in-repo docs under `docs/` and `resources/`.

Fixtures exist locally and the five tests passed, but the fixture directory is ignored despite documentation describing committed fixtures. Resolve that mismatch and add lightweight CPU CI covering validation and configuration behavior.

Deliverable: setup and verification instructions that work from a fresh clone.

### 6. Package the result and demo

Provide one reproduction command, a baseline comparison, a downloadable artifact and inspectable examples of successes and failures. Confirm the official submission structure before packaging. A demo should show the measured task improvement and its practical use.

Deliverable: a reviewer can reproduce the result and understand its value without reconstructing the development history.

## Suggested execution order

1. Update acceptance, credit and participant-requirement records; freeze the task and evaluation plan.
2. Prepare evaluation and strict data preflight.
3. Run short SFT and distillation path checks, retaining exact inputs and logs.
4. Establish baseline, SFT and distillation results on the same evaluation protocol.
5. Produce the comparison table, reproducible artifact and demo.
6. Attempt pruning, quantization or broader model support only if the core result works and remaining time permits.

The main bottleneck is evidence: a completed evaluation and one controlled training comparison will add more value than additional catalogs or speculative recipes.
