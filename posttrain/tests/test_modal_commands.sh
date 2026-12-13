#!/usr/bin/env bash
# Check command routing without network access, image builds or GPU jobs.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HELPER="$ROOT/posttrain/modal-commands.sh"
TEST_DIR="$(mktemp -d)"
trap 'rm -rf "$TEST_DIR"' EXIT
export MODAL_COMMAND_TEST_LOG="$TEST_DIR/calls"
export MODAL_COMMAND_TEST_PYTHON="$ROOT/posttrain/.venv/bin/python"
cat > "$TEST_DIR/uv" <<'EOF'
#!/usr/bin/env bash
printf 'track=%s push=%s' "$POSTTRAIN_TRACK" "$HALO_HF_PUSH" >> "$MODAL_COMMAND_TEST_LOG"
printf ' <%s>' "$@" >> "$MODAL_COMMAND_TEST_LOG"
printf '\n' >> "$MODAL_COMMAND_TEST_LOG"
if [[ "${1:-}" == run && "${2:-}" == python && "${3:-}" == -c ]]; then
  shift 2
  exec "$MODAL_COMMAND_TEST_PYTHON" "$@"
fi
# Run prepare --check-ready for real so domain readiness routing stays correct.
if [[ "$*" == *datasets/prepare.py* && "$*" == *--check-ready* ]]; then
  while [[ $# -gt 0 && "$1" != python ]]; do shift; done
  shift
  exec "$MODAL_COMMAND_TEST_PYTHON" "$@"
fi
EOF
chmod +x "$TEST_DIR/uv"
export PATH="$TEST_DIR:$PATH"
unset STUDENT POSTTRAIN_TRACK
cd "$TEST_DIR"

bash "$HELPER" experiment --domain math --dry-run > "$TEST_DIR/preview"
# readiness probe may hit the uv stub; dry-run must not compose or launch Modal for real
if [[ -f "$MODAL_COMMAND_TEST_LOG" ]] && grep -qE 'compose_config|modal/' "$MODAL_COMMAND_TEST_LOG"; then
  echo 'dry-run composed a recipe or called Modal' >&2
  exit 1
fi
grep -q 'modal/experiment_app.py::run' "$TEST_DIR/preview"

bash "$HELPER" train --track qwen --student qwen3.5-9b --domain math --steps 7 -- --report-to-none
grep -q 'track=qwen push=1.*<--student> <qwen3.5-9b> <--domain> <math>' "$MODAL_COMMAND_TEST_LOG"
grep -q '<modal/halo_app.py::launch>.*<generated/qwen3.5-9b__math__sft__lora.yaml> <--max-steps> <7> <--report-to-none>' "$MODAL_COMMAND_TEST_LOG"
if grep 'datasets/prepare.py' "$MODAL_COMMAND_TEST_LOG" | grep -vq -- '--check-ready'; then
  echo 'halo_ready math unexpectedly ran a full prepare' >&2
  exit 1
fi

: > "$MODAL_COMMAND_TEST_LOG"
bash "$HELPER" train --domain math --no-hf-push --steps 3
grep -q 'track=mistral push=0' "$MODAL_COMMAND_TEST_LOG"

: > "$MODAL_COMMAND_TEST_LOG"
mkdir -p "$ROOT/posttrain/datasets/out/synth/math"
printf '%s\n' '{"prompt":[{"role":"user","content":"1+1"}],"chosen":[{"role":"assistant","content":"2"}],"rejected":[{"role":"assistant","content":"3"}]}' \
  > "$ROOT/posttrain/datasets/out/synth/math/dpo.jsonl"
bash "$HELPER" train --domain math --method dpo --steps 5 --dry-run > "$TEST_DIR/dpo-preview"
grep -q 'compose .*--method dpo' "$TEST_DIR/dpo-preview"
grep -q 'halo_app.py::launch .*--method dpo' "$TEST_DIR/dpo-preview"
grep -q 'generated/ministral3-8b-instruct__math__dpo__lora.yaml' "$TEST_DIR/dpo-preview"
if grep -q 'datasets/prepare.py' "$TEST_DIR/dpo-preview"; then
  echo 'dpo unexpectedly ran prepare' >&2
  exit 1
fi
rm -f "$ROOT/posttrain/datasets/out/synth/math/dpo.jsonl"

: > "$MODAL_COMMAND_TEST_LOG"
if bash "$HELPER" train --domain math --method dpo > "$TEST_DIR/dpo-missing" 2>&1; then
  echo 'expected missing dpo export failure' >&2
  exit 1
fi
grep -q 'dpo.jsonl' "$TEST_DIR/dpo-missing"

: > "$MODAL_COMMAND_TEST_LOG"
mkdir -p "$ROOT/posttrain/datasets/out/synth/code"
kto_backup=""
if [[ -s "$ROOT/posttrain/datasets/out/synth/code/kto.jsonl" ]]; then
  kto_backup="$TEST_DIR/kto.jsonl.backup"
  cp "$ROOT/posttrain/datasets/out/synth/code/kto.jsonl" "$kto_backup"
fi
printf '%s\n' \
  '{"id":"t","prompt":[{"role":"user","content":"q"}],"completion":[{"role":"assistant","content":"ok"}],"label":true}' \
  '{"id":"f","prompt":[{"role":"user","content":"q"}],"completion":[{"role":"assistant","content":"bad"}],"label":false}' \
  > "$ROOT/posttrain/datasets/out/synth/code/kto.jsonl"
bash "$HELPER" train --domain code --method kto --steps 5 --dry-run > "$TEST_DIR/kto-preview"
grep -q 'compose .*--method kto' "$TEST_DIR/kto-preview"
grep -q 'halo_app.py::launch .*--method kto' "$TEST_DIR/kto-preview"
grep -q 'generated/ministral3-8b-instruct__code__kto__lora.yaml' "$TEST_DIR/kto-preview"
if grep -q 'datasets/prepare.py' "$TEST_DIR/kto-preview"; then
  echo 'kto unexpectedly ran prepare' >&2
  exit 1
fi

: > "$MODAL_COMMAND_TEST_LOG"
bash "$HELPER" experiment --domain code --method kto --dry-run > "$TEST_DIR/kto-experiment"
grep -q 'tracks/mistral/evals/code.yaml' "$TEST_DIR/kto-experiment"
if grep -q 'eval-spec is required' "$TEST_DIR/kto-experiment"; then
  echo 'code experiment required --eval-spec despite code.yaml' >&2
  exit 1
fi
# Resolve the default eval spec the same way the helper does (dry-run only prints the check).
PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" "$ROOT/posttrain/.venv/bin/python" -c '
from posttrain.experiments import load_eval_spec
spec = load_eval_spec("'"$ROOT"'/posttrain/tracks/mistral/evals/code.yaml")
assert spec["domain"] == "code" and "humaneval" in spec["tasks"], spec
print("evaluation tasks: " + ", ".join(spec["tasks"]))
' > "$TEST_DIR/kto-eval-tasks"
grep -q 'humaneval' "$TEST_DIR/kto-eval-tasks"
bash "$HELPER" experiment --track qwen --student qwen3.5-9b --domain code --method kto --dry-run \
  > "$TEST_DIR/kto-experiment-qwen"
grep -q 'tracks/qwen/evals/code.yaml' "$TEST_DIR/kto-experiment-qwen"
if [[ -n "$kto_backup" ]]; then
  mv "$kto_backup" "$ROOT/posttrain/datasets/out/synth/code/kto.jsonl"
else
  rm -f "$ROOT/posttrain/datasets/out/synth/code/kto.jsonl"
fi

: > "$MODAL_COMMAND_TEST_LOG"
printf '%s\n' '{"id":"g1","prompt":[{"role":"user","content":"1+1"}],"completions":[[{"role":"assistant","content":"2"}],[{"role":"assistant","content":"3"}]],"rewards":[1.0,0.0]}' \
  > "$ROOT/posttrain/datasets/out/synth/math/grpo_offline.jsonl"
bash "$HELPER" train --domain math --method grpo/offline --steps 5 --dry-run > "$TEST_DIR/grpo-preview"
grep -q 'compose .*--method grpo/offline' "$TEST_DIR/grpo-preview"
grep -q 'halo_app.py::launch .*--method grpo/offline' "$TEST_DIR/grpo-preview"
grep -q 'generated/ministral3-8b-instruct__math__grpo-offline__lora.yaml' "$TEST_DIR/grpo-preview"
if grep -q 'datasets/prepare.py' "$TEST_DIR/grpo-preview"; then
  echo 'grpo/offline unexpectedly ran prepare' >&2
  exit 1
fi
bash "$HELPER" train --domain math --method offline --steps 5 --dry-run > "$TEST_DIR/grpo-alias-preview"
grep -q 'compose .*--method grpo/offline' "$TEST_DIR/grpo-alias-preview"
rm -f "$ROOT/posttrain/datasets/out/synth/math/grpo_offline.jsonl"

: > "$MODAL_COMMAND_TEST_LOG"
if bash "$HELPER" train --domain math --method grpo/offline > "$TEST_DIR/grpo-missing" 2>&1; then
  echo 'expected missing grpo_offline export failure' >&2
  exit 1
fi
grep -q 'grpo_offline.jsonl' "$TEST_DIR/grpo-missing"

: > "$MODAL_COMMAND_TEST_LOG"
printf '%s\n' '{"messages":[{"role":"user","content":"1+1"},{"role":"assistant","content":"2"}]}' \
  > "$ROOT/posttrain/datasets/out/synth/math/train.jsonl"
bash "$HELPER" train --domain math --method teacher-distill \
  --student ministral3-3b-base --teacher ministral3-8b-base --data synth --steps 5 \
  --dry-run > "$TEST_DIR/distill-preview"
grep -q 'compose .*--method teacher-distill' "$TEST_DIR/distill-preview"
grep -q -- '--teacher' "$TEST_DIR/distill-preview"
grep -q -- '--data synth' "$TEST_DIR/distill-preview"
grep -q 'generated/ministral3-3b-base__math__teacher-distill__ministral3-8b-base__lora.yaml' "$TEST_DIR/distill-preview"
if grep -q 'datasets/prepare.py' "$TEST_DIR/distill-preview"; then
  echo 'teacher-distill --data synth unexpectedly ran prepare' >&2
  exit 1
fi
rm -f "$ROOT/posttrain/datasets/out/synth/math/train.jsonl"

: > "$MODAL_COMMAND_TEST_LOG"
if bash "$HELPER" train --domain math --method teacher-distill --data synth --dry-run \
  > "$TEST_DIR/distill-no-teacher" 2>&1; then
  echo 'expected missing --teacher failure' >&2
  exit 1
fi
grep -q 'requires --teacher' "$TEST_DIR/distill-no-teacher"

: > "$MODAL_COMMAND_TEST_LOG"
if bash "$HELPER" train --domain math --method teacher-distill \
  --student ministral3-3b-base --teacher ministral3-8b-base --data synth \
  > "$TEST_DIR/distill-missing-train" 2>&1; then
  echo 'expected missing train.jsonl failure' >&2
  exit 1
fi
grep -q 'train.jsonl' "$TEST_DIR/distill-missing-train"

: > "$MODAL_COMMAND_TEST_LOG"
bash "$HELPER" train --domain medicine --dry-run > "$TEST_DIR/medicine-preview"
grep -q 'datasets/prepare.py' "$TEST_DIR/medicine-preview"
grep -q 'compose' "$TEST_DIR/medicine-preview"
if grep -q 'modal/halo_app.py\|modal/experiment_app.py' "$MODAL_COMMAND_TEST_LOG"; then
  echo 'medicine dry-run called Modal' >&2
  exit 1
fi

: > "$MODAL_COMMAND_TEST_LOG"
bash "$HELPER" baseline --domain math --foreground
grep -q '<modal/experiment_app.py::run>.*<--stage> <baseline>' "$MODAL_COMMAND_TEST_LOG"
grep -q '<--group> <hub> <modal> <run>' "$MODAL_COMMAND_TEST_LOG"
if grep -q '<--detach>' "$MODAL_COMMAND_TEST_LOG"; then
  echo 'foreground baseline unexpectedly detached' >&2
  exit 1
fi

cp "$ROOT/posttrain/tracks/mistral/evals/math-smoke.yaml" "$TEST_DIR/eval spec.yaml"
: > "$MODAL_COMMAND_TEST_LOG"
bash "$HELPER" experiment --domain math --eval-spec 'eval spec.yaml'
grep -Fq "<--eval-spec> <$TEST_DIR/eval spec.yaml>" "$MODAL_COMMAND_TEST_LOG"
grep -q '<--group> <hub> <modal> <run>' "$MODAL_COMMAND_TEST_LOG"

for scenario in missing-domain missing-student missing-eval bad-steps conflicting-config; do
  : > "$MODAL_COMMAND_TEST_LOG"
  case "$scenario" in
    missing-domain) args=(train) ;;
    missing-student) args=(train --track qwen --domain math) ;;
    missing-eval) args=(experiment --domain general) ;;
    bad-steps) args=(train --domain math --steps -1) ;;
    conflicting-config) args=(train --domain math -- --config other.yaml) ;;
  esac
  if bash "$HELPER" "${args[@]}" > "$TEST_DIR/error" 2>&1; then
    echo "expected failure: $scenario" >&2
    exit 1
  fi
  test ! -s "$MODAL_COMMAND_TEST_LOG"
done
: > "$MODAL_COMMAND_TEST_LOG"
if bash "$HELPER" experiment --domain general --eval-spec "$TEST_DIR/eval spec.yaml" > "$TEST_DIR/error" 2>&1; then
  echo 'expected rejection of mismatched evaluation domain' >&2
  exit 1
fi
grep -q 'evaluation domain must match' "$TEST_DIR/error"
if grep -q '<compose>\|<modal>' "$MODAL_COMMAND_TEST_LOG"; then
  echo 'domain mismatch composed a recipe or called Modal' >&2
  exit 1
fi

for mode in train train-eval; do
  bash "$HELPER" experiment --domain math --synth-data-used "$mode" --dry-run > "$TEST_DIR/synth-$mode" 2>&1
  grep -q "compose .*--data catalog .*--synth-mix $mode" "$TEST_DIR/synth-$mode"
  grep -q "generated/ministral3-8b-instruct__math__sft__lora__synth-$mode.yaml" "$TEST_DIR/synth-$mode"
  grep -q 'would require datasets/out/synth/math/train.jsonl' "$TEST_DIR/synth-$mode"
done
bash "$HELPER" experiment --domain math --synth-data-used only --dry-run > "$TEST_DIR/synth-only" 2>&1
grep -q 'compose .*--data synth' "$TEST_DIR/synth-only"
grep -q 'generated/ministral3-8b-instruct__math__sft__lora.yaml' "$TEST_DIR/synth-only"
if grep -q -- '--synth-mix\|datasets/prepare.py' "$TEST_DIR/synth-only"; then
  echo '--synth-data-used only composed a mix or ran prepare' >&2
  exit 1
fi
for refused in "--synth-data-used only --method dpo" "--data synth --synth-data-used only" \
  "--method dpo --synth-data-used train" "--data synth --synth-data-used train" \
  "--synth-data-used bogus" "--preset sft-dpo --synth-data-used train"; do
  # shellcheck disable=SC2086
  if bash "$HELPER" experiment --domain insurance $refused --dry-run > "$TEST_DIR/synth-refused" 2>&1; then
    echo "--synth-data-used accepted $refused" >&2
    exit 1
  fi
done

bash "$HELPER" experiment --domain code --traces-used domain --dry-run > "$TEST_DIR/traces-mix" 2>&1
grep -q 'compose .*--data catalog .*--traces-mix domain' "$TEST_DIR/traces-mix"
grep -q 'generated/ministral3-8b-instruct__code__sft__lora__traces.yaml' "$TEST_DIR/traces-mix"
bash "$HELPER" experiment --domain code --synth-data-used train --traces-used domain --dry-run > "$TEST_DIR/traces-synth" 2>&1
grep -q 'generated/ministral3-8b-instruct__code__sft__lora__synth-train__traces.yaml' "$TEST_DIR/traces-synth"
bash "$HELPER" experiment --domain code --data traces --dry-run > "$TEST_DIR/traces-only" 2>&1
grep -q 'compose .*--data traces' "$TEST_DIR/traces-only"
if grep -q -- '--traces-mix\|datasets/prepare.py' "$TEST_DIR/traces-only"; then
  echo '--data traces composed a mix or ran prepare' >&2
  exit 1
fi
for refused in "--traces-used bogus" "--data synth --traces-used domain" "--synth-data-used only --traces-used domain" \
  "--method dpo --traces-used domain" "--method dpo --data traces" "--data traces --traces-used domain" \
  "--preset sft-dpo --traces-used domain"; do
  # shellcheck disable=SC2086
  if bash "$HELPER" experiment --domain insurance $refused --dry-run > "$TEST_DIR/traces-refused" 2>&1; then
    echo "--traces-used / --data traces accepted $refused" >&2
    exit 1
  fi
done
echo 'Modal command routing checks passed.'
