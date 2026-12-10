#!/usr/bin/env bash
# Check shared size options without downloads or GPU jobs.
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
unset N_TRAIN N_EVAL EVAL_LIMIT STUDENT POSTTRAIN_TRACK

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
echo 'Shared command size checks passed.'
