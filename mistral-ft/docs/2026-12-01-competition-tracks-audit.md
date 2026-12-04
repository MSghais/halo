# Halo competition tracks and workshop audit

Audited: 2026-12-01. Read-only review of the public competition page and local workshop; no training or cloud jobs launched. Recommendations below are not a track selection or eligibility confirmation.

## Current competition tracks

The [official competition page](https://whitecircle.com/halo/competition) lists **22 tracks, $250k cash prizes, and $5M in compute/API credits**.

| Group | Tracks |
| --- | --- |
| OpenAI | gpt-oss optimization; post-training |
| Google DeepMind | Gemma optimization; post-training |
| Mistral | Mistral optimization; post-training |
| Thinking Machines | Inkling optimization; post-training |
| NVIDIA | Nemotron optimization; post-training |
| Meta | Muse optimization; post-training |
| Hugging Face | Optimize Halo's HF abstractions; post-train any HF model |
| Partner use | Modal, Baseten, Nebius Token Factory, Firecrawl, OpenRouter, Lovable |
| White Circle | Agent RL with White Circle trajectory scoring |
| AWS | Best overall project |

Multiple-track submissions are allowed. Applications closed November 30; submissions close December 10; judging runs December 11–17; winners are announced December 18. Optimization tracks are measured on organizer hardware; other tracks are judged by White Circle and the partner. Public code/configs and reproducibility are required. Detailed participant requirements still need checking.

## What this workshop contains

| Area | Observed state |
| --- | --- |
| Intended entry | Mistral post-training |
| Original proposal | Prune Ministral 3, distill, then quantize to approximately 1 GB |
| More recent working direction | Stock 8B → 3B task-focused distillation; pruning as a stretch, not a decision |
| Infrastructure | Modal H100 launcher, logging, config parsing and launch previews |
| Halo image | `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, provisional rather than an official track pin |
| Configs | SFT and teacher-distillation path checks; model/domain config composer |
| Data tooling | Catalog, conversion, validation and contamination checks; general, math, code, finance and language domains |
| Results | No training run recorded locally; `runs/` contains only its ignore file |
| Evaluation | `eval/` contains only a placeholder; task, set, metric and baseline remain unfrozen |
| Eligibility | Acceptance and official track requirements remain unconfirmed in local records |

Implementation presence does not establish successful execution. This audit inspected files; it did not run tests, validate datasets remotely, inspect the Modal volume, or execute training.

Local sources:

- [Workshop README](../README.md)
- [Post-training plan and candidate recipes](../POSTTRAINING.md)
- [Track rules stub and unresolved pins](../resources/TRACK.md)
- [Cached competition facts](../resources/COMPETITION.md)
- [Model registry](../models.yaml)
- [Modal launcher](../modal/halo_app.py)
- [Post-training plan](../POSTTRAINING.md)

## Recommended fit

1. **Primary: Mistral post-training.** Choose one measurable task and prove the stock distillation path first. The approximately 1 GB proposal adds pruning, recovery and export work, plus an unresolved question about derivative eligibility.
2. **Potential additional entry: Hugging Face post-training.** The same Ministral result appears to fit the public description, subject to participant requirements.
3. **Potential additional entry: Modal.** Existing integration provides a starting point, but a launcher alone is not a compelling submission; demonstrate a useful, reproducible project.
4. **Separate direction: Mistral optimization.** A smaller distilled model does not by itself establish an improvement to Halo's training implementation.

These are recommendations based on the public descriptions, not confirmations from organizers. The workshop README currently excludes non-Mistral tracks; adopting additional tracks would require updating its scope.

## Documentation drift and unresolved requirements

- `resources/COMPETITION.md` still records 20 tracks, $200k cash and $1.5M credits from November 29. The live page now includes Meta's two tracks and higher totals. The cached snapshot was not changed during this audit.
- The [public Halo repository README](https://github.com/whitecircle/halo) directs participants to the `competition` branch, its setup script and submission manifest, and states submitted branches must descend from that branch.
- Fetching `competition/README.md` on that branch returned 404 through both the GitHub connector and web fetch. The branch's participant instructions and manifest were therefore **not verified**. Do not treat the current workshop layout or provisional image as submission-ready.
- The local track stub records a prior 404 for `/halo/competition/rules`; this audit did not independently recheck that endpoint. Participant-only requirements may exist after acceptance.
- Whether a pruned Ministral derivative qualifies remains unresolved. Candidate recipes described locally as rule-safe still need confirmation against participant requirements.

## Immediate priorities

1. Record acceptance and available credits; obtain participant instructions and track rules.
2. Confirm required Halo version, branch ancestry, submission format and allowed model derivatives.
3. Select the task and evaluation set; complete the existing freeze worksheet in `POSTTRAINING.md`.
4. Run the short Ministral SFT and distillation path checks after prerequisites are satisfied; retain logs and exact version/config information.
5. Establish the baseline and a reproducible task result before adding pruning or additional track-specific features.

No eligibility decision, GPU run, or submission is authorized by this audit document itself.
