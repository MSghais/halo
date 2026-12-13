# Hub release: eval → card → publish

Turns a finished `halo_app.py::launch` run into a Hugging Face model repo with a card,
`model-index` scores, and provenance. Nothing here is a claim until
[`../tracks/mistral/POSTTRAINING.md`](../tracks/mistral/POSTTRAINING.md)'s freeze table is filled.

| File | Role |
| --- | --- |
| [`benchmarks.yaml`](benchmarks.yaml) | where a catalog eval id (`entry.eval[].benchmark`) maps to an lm-eval task (or `task: null` + reason); headline metric + Hub dataset id |
| [`card_template.md.j2`](card_template.md.j2) | card body (Jinja) |
| [`../scripts/build_model_card.py`](../scripts/build_model_card.py) | meta + config + eval JSON → `README.md` (laptop) |
| [`../modal/release_app.py`](../modal/release_app.py) | `::evaluate` (H100, lm-eval in the Halo image) and `::publish` |

## Flow

```bash
RID=<run_id from halo_app.py::launch>

# 1. Eval the run on its domain's catalog benchmarks (from meta.json), then the base
#    model with the same settings, so the card has a baseline column.
modal run modal/release_app.py::evaluate --run-id $RID --limit 50   # smoke, kept out of model-index
modal run modal/release_app.py::evaluate --run-id $RID --label full
modal run modal/release_app.py::evaluate --model mistralai/Ministral-3-3B-Base-2512 \
    --tasks gsm8k --label base

# 2. Fetch small files only (not the checkpoint)
mkdir -p runs/$RID
modal volume get halo-competition-runs $RID/meta.json runs/$RID/meta.json
modal volume get halo-competition-runs $RID/eval runs/$RID/eval
modal volume get halo-competition-runs baselines runs/baselines

# 3. Build the card (status: path-check | recipe-smoke | candidate | submission)
uv run --group hub python scripts/build_model_card.py --run-dir runs/$RID \
    --repo-id <user>/<name> --status candidate \
    --baseline runs/baselines/mistralai_Ministral-3-3B-Base-2512/eval/base/results.json \
    --baseline-name "Ministral-3-3B-Base"

# 4. Publish: plan first, then --yes. Private unless --public.
modal run modal/release_app.py::publish --run-id $RID --repo-id <user>/<name> \
    --card runs/$RID/README.md
modal run modal/release_app.py::publish --run-id $RID --repo-id <user>/<name> \
    --card runs/$RID/README.md --yes
```

The repo gets: checkpoint files (no optimizer / RNG / `run.log`), `README.md`,
`halo/config.yaml` + `halo/meta.json`, and `eval/<label>/results.json`. Per-sample
`samples_*.jsonl` stay on the volume (paired comparisons later).

## Custom eval tasks (`tasks/`)

lm-eval has no task for some catalog benchmarks, so their YAMLs live in `tasks/<domain>/`.
`::evaluate` loads them with `TaskManager(include_path=/workspace/posttrain/hub/tasks)`, so they run like
built-ins: `--tasks cti_mcq,cti_rcm`.

| Task | Dataset | n | Type |
| --- | --- | --- | --- |
| `cti_mcq` | AI4Sec/cti-bench `cti-mcq` | 2500 | 4-way log-likelihood |
| `cti_rcm` | AI4Sec/cti-bench `cti-rcm` | 1000 | generate; last `CWE-<n>` == gold |
| `cybermetric_2000` / `_500` | tihanyin/CyberMetric JSON | 2000 / 500 | 4-way log-likelihood |
| `secqa_v1` / `_v2` | zefang-liu/secqa | 110 / 100 | 4-way log-likelihood |
| `insurance_fr` | local JSONL under `tasks/fr_regulated/data/` | 456 | generate; citation / refusal / abstention |
| `banking_fr` / `health_docs_fr` / `admin_fr` / `utilities_fr` | local JSONL under `tasks/fr_regulated/data/` | from each manual | generate; citation / refusal / abstention |
| `tweet_human_vs_ai` | poseljacob/tweet-human-vs-ai-v5 `human_vs_ai_eval_v5.jsonl` (pinned) | 327 | 2-way log-likelihood; mcc headline (78% AI) |

Checked with lm-eval 0.4.13 and its `dummy` model: data loads, prompts and gold letters
render, filters and metric keys come out. Not checked: scores from a real model.
CTI-Bench and SecQA are CC-BY-NC-SA: eval only, and `publish` uploads only the summary
`results.json`, not samples.

Groups (`bbh_cot_fewshot`, `mmlu_pro`, `leaderboard_musr`) are folded to one card row
with n summed over subtasks. `wmdp_cyber` is `monitor: true` in `benchmarks.yaml`: shown in
the card table, never in `model-index`.

## Card rules

- `publish` refuses a repo that is already public unless `--public` is passed.
- The card names the run's track id and arm (from `meta.json`; `—` for runs before arms).
- `model-index` holds only full eval rows. Rows that used `--limit` show in the table with
  a `(limit)` mark and stay out of the metadata.
- Licence is read from the base model's Hub card unless `--license` is passed.
- `base_model_relation` is `adapter` when the YAML has `use_peft: true`, else `finetune`.
  Tags include `lora`, `qlora`, or `full` from that recipe (4-bit / 8-bit load marks `qlora`).
- Δ vs baseline is unpaired. Significance belongs to the POSTTRAINING freeze, not the card.
- A benchmark with no lm-eval task (`math_500` today) is skipped by `::evaluate`. Fill its
  `task:` after checking `lm_eval --tasks list`.

## Not verified yet

No Halo run exists, so these are untested on a real checkpoint:

- Halo's output layout (`output/` root vs `checkpoint-N/`). `_find_model_dir` handles both.
- Whether Halo saves the tokenizer + trained chat template beside the adapter.
  If not, eval uses the base tokenizer. Pass the template explicitly before trusting chat-format scores.
- A `mistral3` config is scored with `Mistral3ForConditionalGeneration` in `remote_evaluate`.
  Text tasks pass no images, so the forward runs the text tower. A finished Halo checkpoint
  has not been scored on this path yet.
- That `pip install lm-eval` leaves the Halo image's torch / transformers versions unchanged.

### Qwen defensive decision evaluation

Select `tracks/qwen/evals/cyber-decisions.yaml` from posttrain for a matched
base and adapter comparison. Keep the original five knowledge tasks separate
from the three synthetic tasks. Each new task has 100 deterministic four-choice
items with balanced answer positions, scored by letter log likelihood.

- `cyber_access` combines tenant scope, roles, expiry and suspension.
- `cyber_patch` ranks overdue tickets under a stated policy with exceptions.
- `cyber_recovery` checks backup dependencies, integrity and the corruption cutoff.

Report each task's accuracy and sample size. Use 100 for the per-task limit to
cover all scenarios. Keep these cases out of training. A score measures decisions
under the stated rules. It cannot establish performance in a live environment.

### Qwen4 defensive workflow smoke

From posttrain, use the training run ID and matching base revision from the
experiment state. The same GPU scores both conditions by disabling the LoRA
adapter for the baseline and restoring it for the second pass.

```bash
POSTTRAIN_TRACK=qwen POSTTRAIN_STUDENT=qwen4-35b-a3b uv run --group hub modal run \
  modal/release_app.py::cyber_workflows --run-id "$RUN_ID" --revision "$REVISION" --n-tasks 3
```

Three cases cover access renewal, backup readiness and privacy review. Six
add the opposite decisions. At each step the model ranks a changing menu
of simulated actions by next-letter log likelihood. A pass requires reading
the ticket, retrieving its current evidence and choosing the correct update.
Report supported and passed counts separately. No external tools are executed.
Native tool calling requires a separate evaluation.
Traces stay under the run's `eval/cyber-workflows-*/results.json` on Modal.

Add `--teams --n-tasks 3` for the paired team smoke. Each model answers
three knowledge questions and handles three simulated tickets per team.
Use `--n-tasks 6` to include reversed evidence for every ticket. Red covers
assessment scope, evidence minimization and corroboration. Blue covers incident
triage, recovery acceptance and access exceptions. Report knowledge correct,
evidence-supported workflows and completed workflows by team. Keep these
synthetic cases out of training. The small sample supports a pipeline check only.

### Frozen cyber evaluation

From the checkout root, rebuild the questions and workflow files under
`posttrain/datasets/out/cyber_eval` and check local cyber training exports.

```bash
posttrain/.venv/bin/python -m posttrain.scripts.cyber_eval
```

Add `--repo MSGEncrypted/halo-synth-cyber` to audit the private dataset too.
Revision `5dd48d84b7665be69f3d186f4e6864d3a5834108` holds version 1. Its
`cyber_eval/manifest.json` lists checksums and paths. Keep evaluation rows
out of training and seed generation. A text overlap scan can miss paraphrases.

Use `cyber_eval_validation` during development. Its 32 questions exercise
reasoning on separate scenario families. Freeze the model and settings before
running `tracks/qwen/evals/cyber-heldout.yaml`. The latter includes 160 paired
test questions alongside the knowledge and decision tasks. Each pair changes
one condition that affects the correct answer. Inspect both accuracy and
`pair_acc`, the fraction of complete pairs with both answers correct. Report
`complete_pairs` and the counts alongside each subgroup accuracy. Subject
scores have small denominators. Difficulty labels are estimates.

Lower `choice_nll` means higher probability assigned to the correct letter
after normalizing over the four options. This loss is in nats per question.
The training log's `eval_loss` measures token loss on the separate fixed
validation split described in [the data guide](../datasets/README.md).
Compare runs using the same split fingerprint, tokenizer and loss mask.

For simulated workflows, replace `--n-tasks 3` in the smoke command above
with `--heldout-split validation` (4 episodes) or `--heldout-split test`
(16 episodes). Report evidence retrieval and final decisions separately.
Red-team cases cover assessment scope and authorization.
