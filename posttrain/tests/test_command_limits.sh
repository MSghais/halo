#!/usr/bin/env bash
# Check shared size options, aliases, presets and foreign flags without downloads or GPU jobs.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TEST_DIR="$(mktemp -d)"
trap 'rm -rf "$TEST_DIR"' EXIT
cat > "$TEST_DIR/uv" <<'EOF'
#!/usr/bin/env bash
exit 0
EOF
chmod +x "$TEST_DIR/uv"
export PATH="$TEST_DIR:$PATH"
unset N_TRAIN N_EVAL EVAL_LIMIT STUDENT MODE POSTTRAIN_TRACK

for size in 100 full 0; do
  bash "$ROOT/posttrain/local-commands.sh" experiment --domain math \
    --train-limit "$size" --heldout-limit "$size" --eval-limit "$size" \
    --eval-tasks gsm8k --dry-run > "$TEST_DIR/local"
  grep -q -- "--n-train $size --n-eval $size" "$TEST_DIR/local"
  grep -q -- "--eval-limit $size" "$TEST_DIR/local"
  grep -q -- '--tasks gsm8k' "$TEST_DIR/local"
  bash "$ROOT/posttrain/modal-commands.sh" experiment --domain math \
    --train-limit "$size" --heldout-limit "$size" --eval-limit "$size" \
    --dry-run > "$TEST_DIR/modal"
  grep -q -- "--train-limit $size --heldout-limit $size --eval-limit $size" "$TEST_DIR/modal"
done

bash "$ROOT/posttrain/modal-commands.sh" train --domain math \
  --n-train 100 --n-eval 20 --dry-run > "$TEST_DIR/aliases"
grep -q -- '--train-limit 100 --heldout-limit 20' "$TEST_DIR/aliases"
bash "$ROOT/posttrain/local-commands.sh" train --domain math \
  --n-train 100 --n-eval 20 --dry-run > "$TEST_DIR/aliases"
grep -q -- '--n-train 100 --n-eval 20' "$TEST_DIR/aliases"

# --adapter / --mode and --student / --model are one flag each.
bash "$ROOT/posttrain/local-commands.sh" experiment --domain math \
  --adapter lora --model qwen2.5-0.5b --eval-tasks gsm8k --dry-run > "$TEST_DIR/local-mode"
grep -q -- '--mode lora' "$TEST_DIR/local-mode"
grep -q -- '--student qwen2.5-0.5b' "$TEST_DIR/local-mode"
bash "$ROOT/posttrain/modal-commands.sh" experiment --domain math \
  --mode qlora --dry-run > "$TEST_DIR/modal-mode"
grep -q -- 'compose .*--adapter qlora' "$TEST_DIR/modal-mode"
grep -q -- 'generated/ministral3-8b-instruct__math__sft__qlora.yaml' "$TEST_DIR/modal-mode"

# Local budget preset applies numeric caps and selects the smoke suite; stack presets need Modal.
bash "$ROOT/posttrain/local-commands.sh" experiment --domain insurance \
  --preset smoke --eval-tasks insurance_fr --dry-run > "$TEST_DIR/local-preset"
grep -q 'Preset smoke (mistral/insurance): steps=10 train-limit=16' "$TEST_DIR/local-preset"
grep -q 'eval-spec=tracks/mistral/evals/insurance-smoke.yaml' "$TEST_DIR/local-preset"
grep -q -- '--n-train 16' "$TEST_DIR/local-preset"
grep -q -- '--max-steps 10' "$TEST_DIR/local-preset"
# Suite summary limit lands through apply_eval_spec (not a preset eval_limit field).
grep -q -- '--eval-limit 5' "$TEST_DIR/local-preset"
if bash "$ROOT/posttrain/local-commands.sh" experiment --domain insurance \
  --preset sft-dpo --dry-run > "$TEST_DIR/stack-error" 2>&1; then
  echo 'local accepted a stack preset' >&2; exit 1
fi
grep -q 'modal-commands.sh' "$TEST_DIR/stack-error"

# Explicit size flags win over the preset.
bash "$ROOT/posttrain/local-commands.sh" experiment --domain insurance \
  --preset smoke --train-limit 40 --steps 7 --eval-tasks insurance_fr --dry-run \
  > "$TEST_DIR/local-preset-override"
grep -q -- '--n-train 40' "$TEST_DIR/local-preset-override"
grep -q -- '--max-steps 7' "$TEST_DIR/local-preset-override"

for helper in local modal; do
  for option in train-limit heldout-limit eval-limit; do
    for value in -1 1.5 invalid; do
      if bash "$ROOT/posttrain/$helper-commands.sh" experiment --domain math \
        "--$option" "$value" --dry-run > "$TEST_DIR/error" 2>&1; then
        echo "$helper accepted invalid --$option $value" >&2; exit 1
      fi
      grep -q 'nonnegative integer or full' "$TEST_DIR/error"
    done
  done
done
if bash "$ROOT/posttrain/modal-commands.sh" train --domain math --eval-limit full \
  --dry-run > "$TEST_DIR/error" 2>&1; then
  echo 'Modal train silently accepted a benchmark-only option' >&2; exit 1
fi
grep -q 'only to experiment/baseline' "$TEST_DIR/error"

# Modal recipe knobs patch the YAML and set --variant on train.
bash "$ROOT/posttrain/modal-commands.sh" train --domain math --mode qlora \
  --lr 1e-4 --lora-r 8 --dry-run > "$TEST_DIR/modal-knobs" 2>"$TEST_DIR/modal-knobs.err"
grep -q 'compose .*--adapter qlora' "$TEST_DIR/modal-knobs"
grep -q 'patch_recipe.py' "$TEST_DIR/modal-knobs.err"
grep -q -- '--variant' "$TEST_DIR/modal-knobs"
grep -q -- 'lr1e-4' "$TEST_DIR/modal-knobs"
grep -q -- 'r8' "$TEST_DIR/modal-knobs"

# Modal --eval-tasks on experiment; refused on train.
bash "$ROOT/posttrain/modal-commands.sh" experiment --domain math \
  --eval-tasks gsm8k --dry-run > "$TEST_DIR/modal-tasks"
grep -q -- '--eval-tasks gsm8k' "$TEST_DIR/modal-tasks"
if bash "$ROOT/posttrain/modal-commands.sh" train --domain math --eval-tasks gsm8k \
  --dry-run > "$TEST_DIR/error" 2>&1; then
  echo 'Modal train accepted --eval-tasks' >&2; exit 1
fi
grep -q 'only to experiment/baseline' "$TEST_DIR/error"

# Local --eval-spec maps tasks + limit; explicit flags win.
bash "$ROOT/posttrain/local-commands.sh" experiment --domain math \
  --eval-spec tracks/mistral/evals/math-smoke.yaml --dry-run > "$TEST_DIR/local-spec"
grep -q -- '--tasks gsm8k' "$TEST_DIR/local-spec"
grep -q -- '--eval-limit 50' "$TEST_DIR/local-spec"
bash "$ROOT/posttrain/local-commands.sh" experiment --domain math \
  --eval-spec tracks/mistral/evals/math-smoke.yaml --eval-tasks arc_easy --eval-limit 10 \
  --dry-run > "$TEST_DIR/local-spec-override"
grep -q -- '--tasks arc_easy' "$TEST_DIR/local-spec-override"
grep -q -- '--eval-limit 10' "$TEST_DIR/local-spec-override"

# Local --data synth maps to jsonl; missing file fails; stub file dry-runs.
if bash "$ROOT/posttrain/local-commands.sh" train --domain physics --data synth --dry-run \
  > "$TEST_DIR/error" 2>&1; then
  echo 'local accepted missing synth export' >&2; exit 1
fi
grep -q 'train.jsonl' "$TEST_DIR/error"
mkdir -p "$ROOT/posttrain/datasets/out/synth/physics"
printf '%s\n' '{"messages":[{"role":"user","content":"1+1"},{"role":"assistant","content":"2"}]}' \
  > "$ROOT/posttrain/datasets/out/synth/physics/train.jsonl"
bash "$ROOT/posttrain/local-commands.sh" train --domain physics --data synth --dry-run \
  > "$TEST_DIR/local-synth"
grep -q -- '--jsonl datasets/out/synth/physics/train.jsonl' "$TEST_DIR/local-synth"
rm -f "$ROOT/posttrain/datasets/out/synth/physics/train.jsonl"

# Remaining foreign flags still name the other script.
if bash "$ROOT/posttrain/local-commands.sh" train --domain math --method dpo --dry-run \
  > "$TEST_DIR/error" 2>&1; then
  echo 'local accepted --method dpo' >&2; exit 1
fi
grep -q 'modal-commands.sh' "$TEST_DIR/error"
if bash "$ROOT/posttrain/modal-commands.sh" train --domain math --sources math_gsm8k_train \
  --dry-run > "$TEST_DIR/error" 2>&1; then
  echo 'Modal accepted --sources' >&2; exit 1
fi
grep -q 'local-commands.sh' "$TEST_DIR/error"

echo 'Shared command size checks passed.'
