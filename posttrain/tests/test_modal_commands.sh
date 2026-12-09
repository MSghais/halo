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
EOF
chmod +x "$TEST_DIR/uv"
export PATH="$TEST_DIR:$PATH"
unset STUDENT POSTTRAIN_TRACK
cd "$TEST_DIR"

bash "$HELPER" experiment --domain math --dry-run > "$TEST_DIR/preview"
test ! -e "$MODAL_COMMAND_TEST_LOG"
grep -q 'modal/experiment_app.py::run' "$TEST_DIR/preview"

bash "$HELPER" train --track qwen --student qwen3.5-9b --domain math --steps 7 -- --report-to-none
grep -q 'track=qwen push=0.*<--student> <qwen3.5-9b> <--domain> <math>' "$MODAL_COMMAND_TEST_LOG"
grep -q '<modal/halo_app.py::launch>.*<generated/qwen3.5-9b__math__sft.yaml> <--max-steps> <7> <--report-to-none>' "$MODAL_COMMAND_TEST_LOG"

: > "$MODAL_COMMAND_TEST_LOG"
bash "$HELPER" baseline --domain math --foreground
grep -q '<modal/experiment_app.py::run>.*<--stage> <baseline>' "$MODAL_COMMAND_TEST_LOG"
if grep -q '<--detach>' "$MODAL_COMMAND_TEST_LOG"; then
  echo 'foreground baseline unexpectedly detached' >&2
  exit 1
fi

cp "$ROOT/posttrain/tracks/mistral/evals/math-smoke.yaml" "$TEST_DIR/eval spec.yaml"
: > "$MODAL_COMMAND_TEST_LOG"
bash "$HELPER" experiment --domain math --eval-spec 'eval spec.yaml'
grep -Fq "<--eval-spec> <$TEST_DIR/eval spec.yaml>" "$MODAL_COMMAND_TEST_LOG"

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
