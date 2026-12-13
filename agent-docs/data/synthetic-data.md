# Synthetic training data

The workshop in `posttrain/synth/` generates worked answers from training-source
questions, grounded document answers, executable code puzzles, and workplace traces.
The loader combines `posttrain/synth/taxonomy.yaml` with taxonomy files in
`posttrain/synth/domains/`. Each domain package owns its checks.

## Reviewing a pilot

Generate with `--no-publish` in a fresh output directory. Review the accepted
messages and the rejected attempts in `sidecar.jsonl`. Publication checks
the combined dataset when appending, so a failed historical row can block a new batch.

| Domain | Generation command and publication mode | What to check |
| --- | --- | --- |
| `math` | `template` | The generator skips questions with signs of missing context. It compares rational numbers, percentages and supported matrices exactly. Inspect answers marked `judge_only` separately. |
| `cyber_controls` | `catalog`, publish with `--mode template` | The assistant must quote the requirement on the Evidence line, explain the choice on the Explanation line and finish with the correct letter on the Final line. |
| `general_worker` | `tool_trace` | The prompt lists tool arguments. Publication replays the trace checks against the current scenario and verifies the rewards. |
| `insurance` | `grounded` | Each manual cycle targets seven answers, one abstention and two refusals. Publication requires label evidence, at least 50% answers and at most 25% refusals across the accepted rows. |

## Paired cybersecurity assessments

From the checkout root, with the workshop environment active and its provider
keys loaded, generate up to ten fictional cases in pairs. Each case asks
whether a proposed review is authorized and whether a record supports a claim.

```bash
python -m posttrain.synth assessment --n 20 --samples 1 --seed 0 --no-teacher-fallback --no-publish --out-root posttrain/datasets/out/assessment-reviewed
```

Tavily searches for the NIST glossary entries on
[rules of engagement](https://csrc.nist.gov/glossary/term/rules_of_engagement)
and [assessment methods](https://csrc.nist.gov/glossary/term/assessment_method).
The generator checks the definitions and reads control titles from the pinned
SP 800-53 catalog. The cases and evidence labels are authored locally. The
teacher sees the question without the reference label or raw web pages.
Add `--offline` to replay cached sources. Teacher and judge calls still use the network.

Use an even count from 2 through 20. Under `cyber_assessment/`, `train.jsonl`
uses Halo's `conversation_field: messages`. Inspect `sidecar.jsonl` for the
source hashes, `source.case_id` and individual decisions. Either answer can
be rejected. Changing the seed reuses cases, so keep all variants of a case
together and avoid mixing reruns. A local run skips publication-time benchmark
checks. Run those before publishing.

The eight separately written questions in `assessment_holdout` are a smoke
test. Keep them out of training. Run from the checkout root with a local
model or Hub ID in `MODEL`.

```bash
python -m lm_eval --model hf --model_args "pretrained=$MODEL" --include_path posttrain/hub/tasks/cyber --tasks assessment_holdout
```

## Template correctness and publication

For difficult questions with machine-checkable answers, add
`--independent-teacher kimi-k3.1-pro --samples 1 --no-publish` to a
`template`, `cve` or `catalog` generation command. The primary and second
teacher each see only the question. Both final answers must match the source
reference before a separate judge reviews the primary solution. A rejection
ends that attempt. This replaces fallback and critic revision, costs two solves
per attempt, and excludes judge-only answers. The sidecar records both attempts
under `teachers` and the second comparison under `check.independent`.
Use distinct solver and judge models and leave the answer role unsplit.

Template solvers work without the reference answer. A blind fallback teacher may try
again; disagreement with the reference is recorded as `source_gold_conflict` and is
quarantined. It does not trigger a retry supplied with the reference answer.

Numeric comparisons preserve unit dimensions, case and scale. Unsupported units are
unverifiable. A reference comparison is recorded as `program_verified`; answers that
only a reasoning judge supports are `judge_only`. Neither label establishes that the
source reference itself is correct. Review source disagreements independently.

Template publication rechecks every accepted attempt and its exact SFT messages,
including existing Hub rows in append mode. Missing reasoning-judge evidence,
gold-conditioned solutions, reference conflicts, duplicates and benchmark overlap
block publication. Historical verdicts cannot substitute for a fresh comparison.

Every required benchmark must load successfully and contribute indexable questions.
Capped corpora are previews and cannot certify publication. Filtering with a cap
requires `--dry-run`. N-gram filtering detects textual overlap; it does not prove the
absence of paraphrased benchmark items.

## Generate complete examples for a local student

From the repository root:

```bash
uv run --project posttrain --group local python -m posttrain.synth.generate template \
  --domain physics --n 200 --no-publish --out-root /tmp/halo-synth-v2 \
  --student-tokenizer Qwen/Qwen2.5-0.5B-Instruct --max-training-tokens 384

uv run --project posttrain --group local python -m posttrain.synth.filter \
  --domain physics --out-root /tmp/halo-synth-v2 --skip-passk
```

Generation calls the configured teacher and judge APIs. Filtering with `--skip-passk`
does not call a student API. The tokenizer check counts the full rendered user and
assistant conversation, including its answer, and rejects overlong examples rather
than truncating them. Both tokenizer flags are required together. Without them,
generation does not certify fit for a particular training context length.

Review the local `train.jsonl`, `sidecar.jsonl` and filter summary before publication.
After the participant explicitly authorizes a Hub update, publish those exact files:

```bash
uv run --project posttrain --group local python -m posttrain.synth.publish \
  --domain physics --out-root /tmp/halo-synth-v2 --replace
```

The command uses the configured repository and visibility. `--replace` is needed for
a reviewed cleanup of historical rows; append mode validates the entire merged
dataset and refuses old uncertified rows. Preserve the previous Hub commit in
experiment records and pin the replacement revision in subsequent training runs.
