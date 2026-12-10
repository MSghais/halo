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
grep -q '<modal/halo_app.py::launch>.*<generated/qwen3.5-9b__math__sft.yaml> <--max-steps> <7> <--report-to-none>' "$MODAL_COMMAND_TEST_LOG"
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
grep -q 'generated/ministral3-8b-instruct__math__dpo.yaml' "$TEST_DIR/dpo-preview"
if grep -q 'datasets/prepare.py' "$TEST_DIR/dpo-preview"; then
  echo 'dpo unexpectedly ran prepare' >&2
  exit 1
fi
rm -f "$ROOT/posttrain/datasets/out/synth/math/dpo.jsonl"

: > "$MODAL_COMMAND_TEST_LOG"
if bash "$HELPER" train --domain math --method dpo --dry-run > "$TEST_DIR/dpo-missing" 2>&1; then
  echo 'expected missing dpo export failure' >&2
  exit 1
fi
grep -q 'synth DPO export' "$TEST_DIR/dpo-missing"

: > "$MODAL_COMMAND_TEST_LOG"
printf '%s\n' '{"id":"g1","prompt":[{"role":"user","content":"1+1"}],"completions":[[{"role":"assistant","content":"2"}],[{"role":"assistant","content":"3"}]],"rewards":[1.0,0.0]}' \
  > "$ROOT/posttrain/datasets/out/synth/math/grpo_offline.jsonl"
bash "$HELPER" train --domain math --method grpo/offline --steps 5 --dry-run > "$TEST_DIR/grpo-preview"
grep -q 'compose .*--method grpo/offline' "$TEST_DIR/grpo-preview"
grep -q 'halo_app.py::launch .*--method grpo/offline' "$TEST_DIR/grpo-preview"
grep -q 'generated/ministral3-8b-instruct__math__grpo-offline.yaml' "$TEST_DIR/grpo-preview"
if grep -q 'datasets/prepare.py' "$TEST_DIR/grpo-preview"; then
  echo 'grpo/offline unexpectedly ran prepare' >&2
  exit 1
fi
bash "$HELPER" train --domain math --method offline --steps 5 --dry-run > "$TEST_DIR/grpo-alias-preview"
grep -q 'compose .*--method grpo/offline' "$TEST_DIR/grpo-alias-preview"
rm -f "$ROOT/posttrain/datasets/out/synth/math/grpo_offline.jsonl"

: > "$MODAL_COMMAND_TEST_LOG"
if bash "$HELPER" train --domain math --method grpo/offline --dry-run > "$TEST_DIR/grpo-missing" 2>&1; then
  echo 'expected missing grpo_offline export failure' >&2
  exit 1
fi
grep -q 'synth grpo_offline export' "$TEST_DIR/grpo-missing"

: > "$MODAL_COMMAND_TEST_LOG"
printf '%s\n' '{"messages":[{"role":"user","content":"1+1"},{"role":"assistant","content":"2"}]}' \
  > "$ROOT/posttrain/datasets/out/synth/math/train.jsonl"
bash "$HELPER" train --domain math --method teacher-distill \
  --student ministral3-3b-base --teacher ministral3-8b-base --data synth --steps 5 \
  --dry-run > "$TEST_DIR/distill-preview"
grep -q 'compose .*--method teacher-distill' "$TEST_DIR/distill-preview"
grep -q -- '--teacher' "$TEST_DIR/distill-preview"
grep -q -- '--data synth' "$TEST_DIR/distill-preview"
grep -q 'generated/ministral3-3b-base__math__teacher-distill__ministral3-8b-base.yaml' "$TEST_DIR/distill-preview"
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
  --student ministral3-3b-base --teacher ministral3-8b-base --data synth --dry-run \
  > "$TEST_DIR/distill-missing-train" 2>&1; then
  echo 'expected missing train.jsonl failure' >&2
  exit 1
fi
grep -q 'synth train export' "$TEST_DIR/distill-missing-train"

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
echo 'Modal command routing checks passed.'
