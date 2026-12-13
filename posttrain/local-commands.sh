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
CALLER_DIR="$PWD"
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
PRESET=""
STEPS=""
TRACK="${POSTTRAIN_TRACK:-mistral}"
DATA_SOURCE=catalog
EVAL_SPEC=""
eval_tasks_set=0

# Normalize shared options before dispatch so domain, sources and sweep agree.
# --adapter/--mode and --student/--model are one flag each (local emits --mode / --student).
cmd="${1:-help}"; shift || true
size_args=()
train_size_set=0
heldout_size_set=0
eval_size_set=0
steps_set=0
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
        --eval-limit) EVAL_LIMIT="$2"; eval_size_set=1 ;;
      esac
      shift 2 ;;
    --adapter|--mode)
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "$1 needs a value" >&2; exit 2; }
      case "$2" in
        lora|qlora|full) MODE="$2" ;;
        *) echo "unsupported $1: $2 (expected lora, qlora, or full)" >&2; exit 2 ;;
      esac
      shift 2 ;;
    --student|--model)
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "$1 needs a value" >&2; exit 2; }
      STUDENT="$2"
      shift 2 ;;
    --steps)
      [[ $# -ge 2 && "$2" =~ ^[0-9]+$ ]] || { echo "--steps needs a nonnegative integer" >&2; exit 2; }
      STEPS="$2"; steps_set=1
      shift 2 ;;
    --preset)
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "--preset needs a value" >&2; exit 2; }
      PRESET="$2"
      shift 2 ;;
    --eval-spec)
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "--eval-spec needs a value" >&2; exit 2; }
      EVAL_SPEC="$2"
      shift 2 ;;
    --method)
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "--method needs a value" >&2; exit 2; }
      [[ "$2" == sft ]] || {
        echo "--method $2 needs modal-commands.sh (local PEFT trains SFT only)" >&2; exit 2;
      }
      shift 2 ;;
    --data)
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "--data needs a value" >&2; exit 2; }
      case "$2" in
        catalog|synth) DATA_SOURCE="$2" ;;
        *) echo "unsupported --data: $2 (expected catalog or synth)" >&2; exit 2 ;;
      esac
      shift 2 ;;
    --teacher|--foreground|--no-hf-push|--no-prepare|--track)
      echo "$1 needs modal-commands.sh" >&2; exit 2 ;;
    *) size_args+=("$1"); shift ;;
  esac
done
set -- "${size_args[@]}"

if [[ -n "$PRESET" && "$cmd" != experiment && "$cmd" != baseline ]]; then
  echo "--preset applies only to experiment/baseline" >&2; exit 2
fi
if [[ -n "$EVAL_SPEC" && "$cmd" != experiment && "$cmd" != baseline ]]; then
  echo "--eval-spec applies only to experiment/baseline" >&2; exit 2
fi

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TRACKIO_DIR="${TRACKIO_DIR:-$HERE/small_train/runs/trackio}"
export POSTTRAIN_TRACK="$TRACK"

# Apply a budget preset's numeric caps. Stack presets need Modal (DPO / offline GRPO).
apply_budget_preset() {
  local domain="$1"
  [[ -n "$PRESET" ]] || return 0
  [[ -x "$PY" ]] || { echo "missing $PY: run 'uv sync --group local --group local-gpu --group small-train' in posttrain/" >&2; exit 1; }
  local preset_shell preset_kind="" preset_steps="" preset_train="" preset_heldout="" preset_eval_spec=""
  preset_shell=$("$PY" scripts/experiment_preset.py --track "$TRACK" --domain "$domain" --preset "$PRESET" --format shell) || {
    echo "could not resolve preset $PRESET for $TRACK/$domain" >&2; exit 2;
  }
  while IFS= read -r line; do
    [[ -n "$line" ]] || continue
    local key=${line%%=*} value=${line#*=}
    case "$key" in
      kind) preset_kind="$value" ;;
      steps) preset_steps="$value" ;;
      train_limit) preset_train="$value" ;;
      heldout_limit) preset_heldout="$value" ;;
      eval_spec) preset_eval_spec="$value" ;;
    esac
  done <<< "$preset_shell"
  [[ -n "$preset_kind" ]] || { echo "preset $PRESET produced no kind" >&2; exit 2; }
  if [[ "$preset_kind" == stack ]]; then
    echo "stack preset $PRESET needs modal-commands.sh (local PEFT has no DPO)" >&2; exit 2
  fi
  [[ "$preset_kind" == budget ]] || { echo "unknown preset kind: $preset_kind" >&2; exit 2; }
  (( train_size_set )) || { N_TRAIN="$preset_train"; train_size_set=1; }
  (( heldout_size_set )) || { N_EVAL="$preset_heldout"; heldout_size_set=1; }
  [[ -n "$EVAL_SPEC" ]] || EVAL_SPEC="$preset_eval_spec"
  (( steps_set )) || { STEPS="$preset_steps"; steps_set=1; }
  printf 'Preset %s (%s/%s): steps=%s train-limit=%s heldout-limit=%s eval-spec=%s\n' \
    "$PRESET" "$TRACK" "$domain" "$STEPS" "$N_TRAIN" "$N_EVAL" "$EVAL_SPEC"
}

# Load a Halo eval YAML into EVAL_TASKS / EVAL_LIMIT. Explicit --eval-tasks / --eval-limit win.
apply_eval_spec() {
  local domain="$1"
  [[ -n "$EVAL_SPEC" ]] || return 0
  [[ -x "$PY" ]] || { echo "missing $PY: run 'uv sync --group local --group local-gpu --group small-train' in posttrain/" >&2; exit 1; }
  local spec_path="$EVAL_SPEC"
  if [[ "$spec_path" != /* && -f "$CALLER_DIR/$spec_path" ]]; then
    spec_path="$CALLER_DIR/$spec_path"
  elif [[ "$spec_path" != /* && -f "$HERE/$spec_path" ]]; then
    spec_path="$HERE/$spec_path"
  fi
  [[ -f "$spec_path" ]] || { echo "evaluation spec not found: $EVAL_SPEC" >&2; exit 2; }
  local resolved
  resolved=$(PYTHONPATH="$HERE/..${PYTHONPATH:+:$PYTHONPATH}" "$PY" -c '
import sys
from posttrain.experiments import load_eval_spec
spec = load_eval_spec(sys.argv[1])
if spec["domain"] != sys.argv[2]:
    raise SystemExit("evaluation domain must match --domain: " + spec["domain"])
tasks = ",".join(spec["tasks"])
limit = spec["limit"]
limit_text = "full" if limit in (0, None) else str(limit)
print(tasks)
print(limit_text)
' "$spec_path" "$domain") || exit 2
  local spec_tasks spec_limit
  spec_tasks=$(printf '%s\n' "$resolved" | sed -n '1p')
  spec_limit=$(printf '%s\n' "$resolved" | sed -n '2p')
  (( eval_tasks_set )) || EVAL_TASKS="$spec_tasks"
  (( eval_size_set )) || { EVAL_LIMIT="$spec_limit"; eval_size_set=1; }
  printf 'evaluation tasks: %s (limit %s)\n' "${EVAL_TASKS:-$spec_tasks}" "$EVAL_LIMIT"
}

# Map --data synth to the domain's synth train.jsonl.
apply_synth_data() {
  local domain="$1"
  [[ "$DATA_SOURCE" == synth ]] || return 0
  [[ -n "$domain" && "$domain" != *,* ]] || {
    echo "--data synth needs a single --domain" >&2; exit 2;
  }
  local synth_export="datasets/out/synth/${domain}/train.jsonl"
  if [[ -s "$HERE/$synth_export" ]]; then
    return 0
  fi
  echo "missing synth export: $synth_export; run synth generate for domain $domain" >&2
  exit 2
}

train_args() {
  local args=(--student "$STUDENT" --mode "$MODE" --n-train "$N_TRAIN" --n-eval "$N_EVAL"
    --max-length "$MAX_LENGTH" --batch-size 1 --grad-accum 4 --eval-batch-size 2
    --eval-points "$EVAL_POINTS" --eval-limit "$EVAL_LIMIT" --no-progress)
  (( steps_set )) && args+=(--max-steps "$STEPS")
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
  local extra=() dry=0 has_eval=0 has_tag=0 has_target=0 has_jsonl=0 prepare_only=0 tag="" domain="" experiment="${EXPERIMENT:-0}"
  while (( $# )); do
    case "$1" in
      --dry-run) dry=1 ;;
      --prepare-only) extra+=("$1"); prepare_only=1 ;;
      --dataset-output)
        (( !experiment )) || { echo "--dataset-output applies to train, not experiment" >&2; exit 1; }
        extra+=("$1" "${2:?}"); shift ;;
      --eval-tasks)
        extra+=(--tasks "${2:?--eval-tasks needs a value}"); has_eval=1; eval_tasks_set=1
        EVAL_TASKS="$2"; shift ;;
      --tasks) extra+=("$1" "${2:?}"); has_eval=1; eval_tasks_set=1; EVAL_TASKS="$2"; shift ;;
      --skip-lm-eval) extra+=("$1"); has_eval=1 ;;
      --tag) extra+=("$1" "${2:?}"); has_tag=1; tag="$2"; shift ;;
      --domain|--sources|--jsonl|--domains-multiple|--dataset-dir)
        extra+=("$1" "${2:?}"); has_target=1
        [[ "$1" == --jsonl ]] && has_jsonl=1
        [[ "$1" == --domain || "$1" == --domains-multiple ]] && domain="$2"
        shift ;;
      --adapter|--mode|--student|--model|--steps|--preset|--method|--data|--eval-spec)
        echo "$1 was already applied; do not repeat it after other flags" >&2; exit 2 ;;
      --teacher|--foreground|--no-hf-push|--no-prepare|--track)
        echo "$1 needs modal-commands.sh" >&2; exit 2 ;;
      *) extra+=("$1") ;;
    esac
    shift
  done
  if [[ "$DATA_SOURCE" == synth ]]; then
    (( has_jsonl )) && { echo "--data synth cannot be combined with --jsonl" >&2; exit 2; }
    [[ -n "$domain" && "$domain" != *,* ]] || {
      echo "--data synth needs a single --domain" >&2; exit 2;
    }
    apply_synth_data "$domain"
    extra+=(--jsonl "datasets/out/synth/${domain}/train.jsonl")
    has_target=1
  fi
  (( has_target )) || { echo "train needs --domain, --sources, --jsonl, --domains-multiple or --dataset-dir" >&2; exit 1; }
  (( !prepare_only || !experiment )) || { echo "--prepare-only applies to train, not experiment" >&2; exit 1; }
  if [[ -n "$PRESET" ]]; then
    [[ -n "$domain" && "$domain" != *,* ]] || {
      echo "--preset needs a single --domain (not sources or a multi-domain mix)" >&2; exit 2;
    }
    apply_budget_preset "$domain"
  fi
  if [[ -n "$EVAL_SPEC" ]]; then
    [[ -n "$domain" && "$domain" != *,* ]] || {
      echo "--eval-spec needs a single --domain" >&2; exit 2;
    }
    apply_eval_spec "$domain"
    if (( !has_eval )) && [[ -n "$EVAL_TASKS" ]]; then
      extra+=(--tasks "$EVAL_TASKS")
      has_eval=1
    fi
  fi
  local defaults=(--student "$STUDENT" --mode "$MODE" --n-train "$N_TRAIN" --n-eval "$N_EVAL"
    --max-length "$MAX_LENGTH" --batch-size 1 --grad-accum 4 --eval-batch-size 2
    --eval-points "$EVAL_POINTS" --eval-limit "$EVAL_LIMIT" --no-progress)
  (( steps_set )) && defaults+=(--max-steps "$STEPS")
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
Usage: bash posttrain/local-commands.sh COMMAND [OPTIONS]

Shared with modal-commands.sh (same words, same meaning; each script emits its own backend flags):
  --student ID | --model ID   local student (default minicpm5-1b; see 'models')
  --adapter NAME | --mode NAME   lora, qlora (default), or full; local emits --mode
  --domain NAME               catalog domain
  --method sft                accepted as the local default; other methods need Modal
  --data catalog|synth        catalog (default) or datasets/out/synth/<domain>/train.jsonl
  --preset NAME               smoke / pilot / full budgets on experiment/baseline
                              (insurance, banking, admin, fr_regulated); stack presets need Modal
  --steps N                   optimizer steps (0 = use epochs); preset may set this
  --train-limit N|full        training rows (alias: --n-train; default 200)
  --heldout-limit N|full      held-out loss rows (alias: --n-eval; default 50)
  --eval-limit N|full         one number for every task (default 50; 0 = full; suite caps otherwise)
  --eval-tasks T              lm-eval tasks (comma-separated)
  --eval-spec PATH            Halo eval YAML on experiment/baseline → tasks + summary limit
  --lr X | --lora-r N | --lora-alpha N | --max-length N | --epochs E | --seed N | --tag NAME
  --dry-run                   print the command only

Local only:
  --sources IDS | --jsonl PATH | --domains-multiple D1,D2 | --dataset-dir DIR
  --skip-lm-eval | --extra-tasks T | --prepare-only | --dataset-output DIR | --eval-points N
  convert / prepare / synth / sweep / report / trackio (see commands)

Needs modal-commands.sh (rejected here): --teacher, --foreground, --no-hf-push,
  --no-prepare, --track, --method other than sft, stack presets (sft-dpo).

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
  train [flags]            full control: domain/sources/jsonl, student, steps, epochs, lr, ...
  domain <name> [args]     train + before/after on a catalog domain (general, math, ...)
  sources <ids> [args]     train on specific catalog entries, e.g. math_gsm8k_train
  synth <mode> [flags]     synthetic data (no GPU): template|grounded|export → datasets/out/synth/
  sweep <domains> [args]   one run per domain and per source, then a report
  report [tag]             markdown + csv table of finished runs
  logs <run id part>       step table of one run
  runs                     runs in the local Trackio database
  trackio                  open the dashboard at http://127.0.0.1:7860
  trackio-modal [--show]   pull Modal Trackio DB (default: Halo ft-mistral → trackio-halo/)
  help                     this text

  convert / prepare (CPU; same as datasets/convert.py and datasets/prepare.py):
  convert --entry med_medqa -n 200
  prepare --domain medicine --limit 200     # needs HF_TOKEN for Hub publish

  synth flags (keys in .env; no GPU):
  template --domain physics|math|biology|… [--n 200]
  grounded --domain insurance --doc conditions_generales [--no-publish]
  export --domain physics
  filter --domain physics [--pass-k 4] [--n-limit N]

Env: STUDENT, MODE (or --adapter), N_TRAIN, N_EVAL, MAX_LENGTH, EVAL_POINTS,
     EVAL_TASKS, EVAL_LIMIT, TAG, POSTTRAIN_TRACK (preset files under tracks/<track>/presets/).
     A dataset that is not already cached is downloaded (a gated set still needs HF_TOKEN).

Examples:
  bash posttrain/local-commands.sh experiment --domain insurance --preset smoke --dry-run
  bash posttrain/local-commands.sh experiment --domain math --eval-spec tracks/mistral/evals/math-smoke.yaml
  bash posttrain/local-commands.sh train --domain physics --data synth --steps 50 --dry-run
  bash posttrain/local-commands.sh train --domain math --model qwen2.5-0.5b --steps 100 --lr 1e-4
  bash posttrain/local-commands.sh train --domains-multiple finance,customer_support --prepare-only
  bash posttrain/local-commands.sh baseline --domain math --student qwen2.5-0.5b --tasks gsm8k
  bash posttrain/local-commands.sh smoke
  bash posttrain/local-commands.sh synth template --domain physics --n 50 --no-publish

Base benchmark scores are cached per task in small_train/runs/baselines/<student>/ and reused by
baseline, experiment and train (delete a task's file to rerun it).

Notes: no --save-model (the disk is small); NLTK blocks the ifeval task until ~/nltk_data is
private (chmod go-w ~/nltk_data); code evals run model-written code, so EVAL_TASKS stays off for code.
Preset is a row/step budget, not LoRA vs full; --adapter / --mode selects the training mode.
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
    shift_args=("$@"); has_t=0; baseline_domain=""
    baseline_extra=()
    local_i=0
    while (( local_i < ${#shift_args[@]} )); do
      a="${shift_args[$local_i]}"
      case "$a" in
        --domain|--sources|--domains-multiple|--dataset-dir) has_t=1
          [[ "$a" == --domain ]] && baseline_domain="${shift_args[$((local_i + 1))]:-}"
          baseline_extra+=("$a" "${shift_args[$((local_i + 1))]:-}")
          (( local_i += 2 )) || true
          continue ;;
        --eval-tasks|--tasks)
          eval_tasks_set=1
          EVAL_TASKS="${shift_args[$((local_i + 1))]:-}"
          baseline_extra+=(--tasks "$EVAL_TASKS")
          (( local_i += 2 )) || true
          continue ;;
        --teacher|--foreground|--no-hf-push|--no-prepare|--track)
          echo "$a needs modal-commands.sh" >&2; exit 2 ;;
        *) baseline_extra+=("$a") ;;
      esac
      (( local_i++ )) || true
    done
    (( has_t )) || { echo "baseline needs --domain <name> or --sources <ids>" >&2; exit 1; }
    if [[ -n "$PRESET" ]]; then
      [[ -n "$baseline_domain" ]] || {
        echo "--preset needs a single --domain (not sources or a multi-domain mix)" >&2; exit 2;
      }
      apply_budget_preset "$baseline_domain"
    fi
    if [[ -n "$EVAL_SPEC" ]]; then
      [[ -n "$baseline_domain" ]] || {
        echo "--eval-spec needs a single --domain" >&2; exit 2;
      }
      apply_eval_spec "$baseline_domain"
      (( eval_tasks_set )) || baseline_extra+=(--tasks "$EVAL_TASKS")
    fi
    guard
    "${RUN[@]}" baseline --student "$STUDENT" --mode "$MODE" --eval-batch-size 2 \
      --eval-limit "$EVAL_LIMIT" "${baseline_extra[@]}" 2>&1 \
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
