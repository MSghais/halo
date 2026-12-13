# Synthetic training data

The workshop in `posttrain/synth/` generates worked answers from training-source
questions, grounded document answers, executable code puzzles, and workplace traces.
Template sources and their revisions live in `posttrain/synth/taxonomy.yaml`.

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
