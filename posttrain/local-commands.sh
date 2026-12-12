#!/usr/bin/env bash
# Local small-train commands for a 4 GB GPU (plain Transformers + PEFT, NOT Halo).
# Run from anywhere:  bash posttrain/local-commands.sh help
#
# Defaults fit an RTX 3050 4 GB with minicpm5-1b (QLoRA, 384 tokens, batch 1).
# A dataset that is not already on disk is downloaded. Override with env vars, e.g.
#   STUDENT=qwen2.5-0.5b N_TRAIN=400 bash posttrain/local-commands.sh domain math
# Extra arguments after a command go to small_train/local_run.py, e.g. --seed 1.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
PY="$HERE/.venv/bin/python"
RUN=("$PY" small_train/local_run.py)
DATA=("$PY" small_train/data.py)

STUDENT="${STUDENT:-minicpm5-1b}"
MODE="${MODE:-qlora}"
N_TRAIN="${N_TRAIN:-200}"
N_EVAL="${N_EVAL:-50}"
MAX_LENGTH="${MAX_LENGTH:-384}"
EVAL_POINTS="${EVAL_POINTS:-4}"
EVAL_TASKS="${EVAL_TASKS:-}"      # lm-eval task names; empty = loss only
EVAL_LIMIT="${EVAL_LIMIT:-50}"
MIN_FREE_KB="${MIN_FREE_KB:-1500000}"

# Normalize the shared size options before dispatch so domain, sources and sweep agree.
cmd="${1:-help}"; shift || true
size_args=()
train_size_set=0
heldout_size_set=0
while (( $# )); do
  case "$1" in
    --train-limit|--heldout-limit|--eval-limit|--n-train|--n-eval)
      option="$1"
      [[ $# -ge 2 && ( "$2" == full || "$2" =~ ^[0-9]+$ ) ]] || {
        echo "$option needs a nonnegative integer or full" >&2; exit 2;
      }
      case "$option" in
        --train-limit|--n-train) N_TRAIN="$2"; train_size_set=1 ;;
        --heldout-limit|--n-eval) N_EVAL="$2"; heldout_size_set=1 ;;
        --eval-limit) EVAL_LIMIT="$2" ;;
      esac
      shift 2 ;;
    *) size_args+=("$1"); shift ;;
  esac
done
set -- "${size_args[@]}"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TRACKIO_DIR="${TRACKIO_DIR:-$HERE/small_train/runs/trackio}"

train_args() {
  local args=(--student "$STUDENT" --mode "$MODE" --n-train "$N_TRAIN" --n-eval "$N_EVAL"
    --max-length "$MAX_LENGTH" --batch-size 1 --grad-accum 4 --eval-batch-size 2
    --eval-points "$EVAL_POINTS" --eval-limit "$EVAL_LIMIT" --no-progress)
  if [[ -n "$EVAL_TASKS" ]]; then
    args+=(--tasks "$EVAL_TASKS")
  else
    args+=(--skip-lm-eval)
  fi
  printf '%s\n' "${args[@]}"
}

guard() {
  [[ -x "$PY" ]] || { echo "missing $PY: run 'uv sync --group local --group local-gpu --group small-train' in posttrain/" >&2; exit 1; }
  local free
  free=$(df --output=avail -k "$HERE" | tail -1)
  (( free > MIN_FREE_KB )) || { echo "only $((free / 1024)) MB free; need $((MIN_FREE_KB / 1024)) MB" >&2; exit 1; }
  nvidia-smi --query-gpu=name,memory.free --format=csv,noheader || { echo "no GPU" >&2; exit 1; }
}

# Stream the lines a person watches. The full output, including carriage-return bars, stays in the log.
stream_lines() {  # <logfile> <command...>
  local log="$1"; shift
  set +e
  "$@" 2>&1 | tee "$log" | grep --line-buffered -E \
    '\[(data|lm-eval|cell|local|eval|mem|model|train)\]|Error|SystemExit'
  local status=${PIPESTATUS[0]}
  set -e
  return "$status"
}

train() {  # train <--domain|--sources> <value> [extra args]
  local kind="$1" value="$2"; shift 2
  local tag="${TAG:-local-$(date +%m%d-%H%M)}"
  mapfile -t base < <(train_args)
  guard
  "${RUN[@]}" train "$kind" "$value" "${base[@]}" --tag "$tag" "$@"
}

train_custom() {  # train [--domain D | --sources IDS | --jsonl PATH] [--student S] [--steps N] [--lr X] ... [--dry-run]
  local extra=() dry=0 has_eval=0 has_tag=0 has_target=0 prepare_only=0 tag="" domain="" experiment="${EXPERIMENT:-0}"
  while (( $# )); do
    case "$1" in
      --dry-run) dry=1 ;;
      --prepare-only) extra+=("$1"); prepare_only=1 ;;
      --dataset-output)
        (( !experiment )) || { echo "--dataset-output applies to train, not experiment" >&2; exit 1; }
        extra+=("$1" "${2:?}"); shift ;;
      --steps) extra+=(--max-steps "${2:?--steps needs a value}"); shift ;;
      --eval-tasks) extra+=(--tasks "${2:?--eval-tasks needs a value}"); has_eval=1; shift ;;
      --tasks) extra+=("$1" "${2:?}"); has_eval=1; shift ;;
      --skip-lm-eval) extra+=("$1"); has_eval=1 ;;
      --tag) extra+=("$1" "${2:?}"); has_tag=1; tag="$2"; shift ;;
      --domain|--sources|--jsonl|--domains-multiple|--dataset-dir)
        extra+=("$1" "${2:?}"); has_target=1
        [[ "$1" == --domain || "$1" == --domains-multiple ]] && domain="$2"
        shift ;;
      *) extra+=("$1") ;;
    esac
    shift
  done
  (( has_target )) || { echo "train needs --domain, --sources, --jsonl, --domains-multiple or --dataset-dir" >&2; exit 1; }
  (( !prepare_only || !experiment )) || { echo "--prepare-only applies to train, not experiment" >&2; exit 1; }
  local defaults=(--student "$STUDENT" --mode "$MODE" --n-train "$N_TRAIN" --n-eval "$N_EVAL"
    --max-length "$MAX_LENGTH" --batch-size 1 --grad-accum 4 --eval-batch-size 2
    --eval-points "$EVAL_POINTS" --eval-limit "$EVAL_LIMIT" --no-progress)
  if (( experiment && !has_eval )) && [[ ",$domain," == *,code,* ]]; then
    echo "code benchmarks run model-written code on this machine: pass --eval-tasks explicitly" >&2; exit 1
  fi
  (( has_eval || experiment )) || defaults+=(--skip-lm-eval)
  (( has_tag )) || { tag="local-$(date +%m%d-%H%M)"; defaults+=(--tag "$tag"); }
  # argparse keeps the last value, so a flag you pass overrides a default above.
  local cmd=("${RUN[@]}" train "${defaults[@]}" "${extra[@]}")
  local base_cmd=("${RUN[@]}" baseline "${defaults[@]}" "${extra[@]}")
  if (( dry )); then
    (( experiment )) && { printf '%q ' "${base_cmd[@]}"; echo; }
    printf '%q ' "${cmd[@]}"; echo; return
  fi
  if (( prepare_only )); then
    "${cmd[@]}"
    return
  fi
  guard
  local log="$HERE/small_train/runs/last-train.log"
  mkdir -p "$(dirname "$log")"
  echo "log: $log"
  echo "data lines stream below; the full output stays in the log."
  export PYTHONUNBUFFERED=1
  if (( experiment )); then
    echo "== 1/3 base model benchmarks (only tasks with no cached score run)"
    local base_log="$HERE/small_train/runs/last-baseline.log"
    if ! stream_lines "$base_log" "${base_cmd[@]}"; then
      echo "baseline failed. last lines:"
      tail -25 "$base_log"
      exit 1
    fi
    echo "== 2/3 training, 3/3 tuned benchmarks"
  fi
  if ! stream_lines "$log" "${cmd[@]}"; then
    status=1
  else
    status=0
  fi
  if (( status == 0 )); then
    (( experiment )) && "${RUN[@]}" report --tag "$tag" | grep -E '^\| `|wrote'
    echo "done. next: bash local-commands.sh report $tag   |   bash local-commands.sh trackio"
  else
    echo "failed (exit $status). last lines:"
    tail -25 "$log"
    exit "$status"
  fi
}

usage() {
  cat <<'EOF'
Commands:
  check                    GPU, disk, cached models and data per domain
  models                   local students, plus each track's students and teachers
  domains                  catalog domains (train/eval counts, Halo-ready)
  list [domain]            domains as small_train sees them, or one domain's entries
  preview <sources>        show converted rows (comma-separated entry ids)
  convert --entry ID [-n N]   Hub → messages JSONL under datasets/out/ (CPU; -n 0 = all)
  prepare --domain NAME [flags]  convert a non-halo_ready domain, drop eval overlap, publish Hub
  smoke                    4-step run on UltraChat (~2 min), loss only
  experiment [flags]       base benchmarks (cached) -> train -> tuned benchmarks -> table
  baseline [flags]         base-model benchmarks only; cached tasks are not rerun
  train [flags]            full control: domain/sources/jsonl, student, steps, epochs, lr, ... (see below)
  domain <name> [args]     train + before/after on a catalog domain (general, math, ...)
  sources <ids> [args]     train on specific catalog entries, e.g. math_gsm8k_train
  synth <mode> [flags]     synthetic data (no GPU): template|grounded|export → datasets/out/synth/
  sweep <domains> [args]   one run per domain and per source, then a report
  report [tag]             markdown + csv table of finished runs
  logs <run id part>       step table of one run
  runs                     runs in the local Trackio database
  trackio                  open the dashboard at http://127.0.0.1:7860
  trackio-modal [--show]   pull Modal halo-small-train-modal.db into trackio-modal/
  help                     this text

train flags (all optional except --domain, --sources, or --jsonl; any local_run.py flag also passes through):
  --domain D | --sources IDS | --jsonl PATH   what to train on   --student S    model (see 'models')
  --domains-multiple D1,D2   mix domains in one model; save train/eval JSONL and manifest
  --prepare-only            create the mixture without a GPU or model download
  --dataset-output DIR      new mixture directory (default: run directory/data)
  --dataset-dir DIR         reuse the saved split exactly; row limits are ignored
  --steps N (0 = use epochs)     --epochs E                   --lr 1e-4      learning rate (0 = mode default)
  --lr-scheduler cosine          --warmup-ratio 0.03          --lora-r 16    --lora-alpha 32
  --batch-size 1  --grad-accum 4 --max-length 384             --n-train N    --n-eval N
  --train-limit N|full       training rows (alias: --n-train; default 200)
  --heldout-limit N|full     held-out loss rows (alias: --n-eval; default 50)
  --eval-limit N|full        examples per benchmark task (default 50; 0 also means full)
  Full or 0 removes a row limit. Both full reserve 20% for held-out; one full takes the remainder.
  --eval-tasks gsm8k --eval-limit 50   --extra-tasks arc_easy  --skip-lm-eval
  --eval-points 4  --seed 0  --tag NAME  --mode qlora  --dry-run (print the command only)

  convert / prepare (CPU; same as datasets/convert.py and datasets/prepare.py):
  convert --entry med_medqa -n 200
  convert --entry med_medmcqa -n 0
  prepare --domain medicine                 # needs HF_TOKEN; publishes public Hub datasets
  prepare --domain medicine --limit 200     # smoke size
  prepare --domain medicine --force         # re-convert + re-upload
  prepare --domain medicine --private       # draft Hub repos
  # Local train already converts medicine / alpaca / MetaMath at load (no Hub publish).
  # prepare is for Halo / Modal when the catalog still has halo_ready: false.

  synth flags (keys in .env; no GPU):
  template --domain physics|math|biology|… [--n 200]  # Hub defaults from synth/taxonomy.yaml; --dataset overrides
  grounded --domain insurance --doc conditions_generales [--web QUERY] [--no-publish]
  export --domain physics   rebuild dpo / grpo_offline / prompts / traces from sidecar.jsonl
  filter --domain physics [--student-model inkling-2-small] [--pass-k 4] [--n-limit N]
  # filter: n-gram decontam vs hub evals + student pass@k band (rewrites train + exports)
  # Hub: private by default; appends to an existing repo (pull+dedupe); --replace overwrites.
  # multi-config for non-empty exports; empty splits are not uploaded.
  # models in synth/config.yaml (all Nebius): deepseek-v4-flash, glm-5.4, minimax-m3.1-flash, inkling-2-small, kimi-k3.1-pro, deepseek-v3

Env: STUDENT (minicpm5-1b | qwen2.5-0.5b | smollm2-360m), MODE, N_TRAIN, N_EVAL, MAX_LENGTH,
     EVAL_POINTS, EVAL_TASKS (e.g. gsm8k, arc_easy), EVAL_LIMIT, TAG.
     A dataset that is not already cached is downloaded (a gated set still needs HF_TOKEN).

Examples:
  bash posttrain/local-commands.sh train --domains-multiple finance,customer_support --student qwen2.5-0.5b --steps 10 --train-limit 200 --heldout-limit 40
  bash posttrain/local-commands.sh train --domains-multiple finance,customer_support --prepare-only --dataset-output /tmp/finance-support
  bash posttrain/local-commands.sh experiment --domain math --train-limit 1000 --heldout-limit 100 --eval-limit 50
  bash posttrain/local-commands.sh experiment --domain math --train-limit full --heldout-limit full --eval-limit full --steps 0 --epochs 1
  bash posttrain/local-commands.sh experiment --domain math --steps 100 --eval-tasks gsm8k --eval-limit 50
  bash posttrain/local-commands.sh baseline --domain math --student qwen2.5-0.5b --tasks gsm8k
  bash posttrain/local-commands.sh train --domain math --student qwen2.5-0.5b --steps 100 --lr 1e-4 --eval-tasks gsm8k --eval-limit 50
  bash posttrain/local-commands.sh train --domain medicine --student qwen2.5-0.5b --steps 50 --skip-lm-eval
  bash posttrain/local-commands.sh train --sources code_python_alpaca --epochs 1 --n-train 400 --lora-r 8 --dry-run
  bash posttrain/local-commands.sh convert --entry med_medqa -n 200
  bash posttrain/local-commands.sh prepare --domain medicine --limit 200
  bash posttrain/local-commands.sh smoke
  bash posttrain/local-commands.sh domain math
  EVAL_TASKS=gsm8k EVAL_LIMIT=50 bash posttrain/local-commands.sh domain math
  STUDENT=qwen2.5-0.5b bash posttrain/local-commands.sh sources code_python_alpaca
  bash posttrain/local-commands.sh sweep general,math --seed 1
  bash posttrain/local-commands.sh synth template --domain physics --n 50 --no-publish
  bash posttrain/local-commands.sh synth template --domain math --n 10 --no-publish
  bash posttrain/local-commands.sh synth template --domain physics --reasoning-model glm-5.4 --answer-model deepseek-v4-flash --n 50 --no-publish
  bash posttrain/local-commands.sh synth template --domain chemistry --n 20 --no-publish
  bash posttrain/local-commands.sh synth template --domain code --n 2 --no-publish
  # cyber defaults to harness-hub/UltraCyber train; the question is instruction.md in tasks_new/.
  # override Hub defaults: --dataset … --question-field … --answer-field … --source-license …
  bash posttrain/local-commands.sh synth grounded --domain insurance --doc conditions_generales --no-publish
  bash posttrain/local-commands.sh synth export --domain physics
  bash posttrain/local-commands.sh synth filter --domain physics --pass-k 2 --n-limit 4
  bash posttrain/local-commands.sh train --domain physics --jsonl datasets/out/synth/physics/train.jsonl --student qwen2.5-0.5b

Base benchmark scores are cached per task in small_train/runs/baselines/<student>/ and reused by
baseline, experiment and train (delete a task's file to rerun it).

Notes: no --save-model (the disk is small); NLTK blocks the ifeval task until ~/nltk_data is
private (chmod go-w ~/nltk_data); code evals run model-written code, so EVAL_TASKS stays off for code.
EOF
}

case "$cmd" in
  check)
    guard
    free=$(df -h --output=avail "$HERE" | tail -1 | tr -d ' ')
    echo "free disk: $free"
    ls "${HF_HOME:-$HOME/.cache/huggingface}/hub" | grep -E "MiniCPM5-1B$|Qwen2.5-0.5B-Instruct|SmolLM2-360M-Instruct" || true
    for d in general math code; do echo "-- $d"; "${DATA[@]}" cache --domain "$d" | tail -n +3; done ;;
  models)
    echo "== small_train students (local runs; STUDENT=<id>)"
    "$PY" -c "import yaml; d = yaml.safe_load(open('small_train/students.yaml')); [print(f'  {k:20s} {v[\"model_name_or_path\"]}') for k, v in d['students'].items()]"
    for t in tracks/*/; do
      t="$(basename "$t")"
      for kind in students teachers; do echo "== track $t $kind (Halo / Modal)"; POSTTRAIN_TRACK="$t" "$PY" scripts/compose_config.py list "$kind"; done
    done ;;
  domains) "$PY" datasets/list_catalog.py --domains ;;
  list) if [[ $# -gt 0 ]]; then "${DATA[@]}" list --domain "$1"; else "${DATA[@]}" list; fi ;;
  preview) "${DATA[@]}" preview --sources "${1:?entry ids}" -n 2 ;;
  convert)
    [[ -x "$PY" ]] || { echo "missing $PY: run 'uv sync --group local' in posttrain/" >&2; exit 1; }
    [[ -f "$HERE/.env" ]] && set -a && # shellcheck disable=SC1091
      source "$HERE/.env" && set +a
    exec "$PY" datasets/convert.py "$@" ;;
  prepare)
    [[ -x "$PY" ]] || { echo "missing $PY: run 'uv sync --group local' in posttrain/" >&2; exit 1; }
    [[ -f "$HERE/.env" ]] && set -a && # shellcheck disable=SC1091
      source "$HERE/.env" && set +a
    exec "$PY" datasets/prepare.py "$@" ;;
  smoke)
    (( train_size_set )) || N_TRAIN=40
    (( heldout_size_set )) || N_EVAL=20
    EVAL_POINTS=2 TAG="${TAG:-smoke}" train --sources chat_ultrachat --max-steps 4 "$@" ;;
  train) train_custom "$@" ;;
  experiment) EXPERIMENT=1 train_custom "$@" ;;
  baseline)
    shift_args=("$@"); has_t=0
    for a in "${shift_args[@]}"; do
      [[ "$a" == --domain || "$a" == --sources || "$a" == --domains-multiple || "$a" == --dataset-dir ]] && has_t=1
    done
    (( has_t )) || { echo "baseline needs --domain <name> or --sources <ids>" >&2; exit 1; }
    guard
    "${RUN[@]}" baseline --student "$STUDENT" --eval-batch-size 2 --eval-limit "$EVAL_LIMIT" "$@" 2>&1 \
      | grep -E '\[lm-eval\] base|^base scores|^  |Error|error' ;;
  domain) train --domain "${1:?domain name}" "${@:2}" ;;
  sources) train --sources "${1:?entry ids}" "${@:2}" ;;
  synth)
    # No GPU. Load .env if present; run from repo root so `posttrain` imports resolve.
    [[ -f "$HERE/.env" ]] && set -a && # shellcheck disable=SC1091
      source "$HERE/.env" && set +a
    mode="${1:?template, grounded, export, or filter}"; shift
    if [[ "$mode" == "export" ]]; then
      (cd "$HERE/.." && "$PY" -m posttrain.synth.export "$@")
    elif [[ "$mode" == "filter" ]]; then
      (cd "$HERE/.." && "$PY" -m posttrain.synth.filter "$@")
    else
      (cd "$HERE/.." && "$PY" -m posttrain.synth.generate "$mode" "$@")
    fi ;;
  sweep)
    domains="${1:?domains}"; shift
    tag="${TAG:-sweep-$(date +%m%d-%H%M)}"
    mapfile -t base < <(train_args)
    guard
    "${RUN[@]}" sweep --domains "$domains" --modes "$MODE" --per-source "${base[@]}" --tag "$tag" "$@" ;;
  report) "${RUN[@]}" report ${1:+--tag "$1"} ;;
  logs) "${RUN[@]}" logs "${1:?run id part}" ;;
  runs) "$HERE/.venv/bin/trackio" list runs --project halo-small-train ;;
  trackio) exec "$HERE/.venv/bin/trackio" show --project halo-small-train --host 127.0.0.1 ;;
  trackio-modal) exec bash "$HERE/scripts/pull_trackio_modal.sh" "$@" ;;
  help|-h|--help) usage ;;
  *) echo "unknown command: $cmd" >&2; usage >&2; exit 1 ;;
esac
