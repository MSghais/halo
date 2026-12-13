#!/usr/bin/env bash
# Compose Halo recipes and invoke the existing Modal apps from any working directory.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CALLER_DIR="$PWD"
cd "$HERE"
# Prepare runs on this machine before Modal; the Modal `huggingface` secret is not visible here.
if [[ -f "$HERE/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$HERE/.env"
  set +a
fi

usage() {
  cat <<'EOF'
Usage: bash posttrain/modal-commands.sh COMMAND [OPTIONS] [-- MODAL_APP_OPTIONS]

Shared with local-commands.sh (same words, same meaning; each script emits its own backend flags):
  --student ID | --model ID   track registry ID (default ministral3-8b-instruct on mistral)
  --adapter NAME | --mode NAME   lora (default), qlora, or full; Modal emits --adapter
  --domain NAME               catalog domain (required for compose/parse/train/experiment/baseline)
  --method NAME               sft (default), dpo, kto, grpo/offline (alias: offline), teacher-distill
  --data SOURCE               catalog (default), synth, or traces (the domain's trace_sources
                              alone; sft / teacher-distill)
  --synth-data-used MODE      none (default), only, train or train-eval (sft / teacher-distill;
                              not with --data synth or a stack preset). only: synth train.jsonl
                              alone, held-out loss on synth rows (same as --data synth). train /
                              train-eval add it to the catalog (HF) mix: train keeps held-out loss
                              on catalog rows; train-eval splits synth like every source
  --traces-used MODE          none (default) or domain: add the converted agent traces the domain
                              lists under trace_sources to the catalog mix (sft / teacher-distill;
                              not with --data synth or a stack preset)
  --split-preset NAME         use only train and held-out caps (train, parse or experiment)
  --preset NAME               smoke / pilot / full budgets; sft-dpo stack (insurance)
                              for insurance, banking, admin, fr_regulated. Qwen cyber adds sft-kto and sft-grpo;
                              Inkling cyber adds sft-grpo. smoke / pilot / full stay budgets on both.
  --steps N                   training steps (default 10, or preset); 0 uses the recipe budget
  --train-limit N|full        training rows (alias: --n-train; default: recipe dataset)
  --heldout-limit N|full      held-out loss rows (alias: --n-eval; default: recipe split)
  --eval-limit N|full         replace every task's suite cap with one number (0 = full)
  --eval-tasks T              override eval-spec tasks on experiment/baseline
  --eval-spec PATH            evaluation YAML (math defaults to tracks/mistral/evals/math-smoke.yaml)
  --lr X | --lora-r N | --lora-alpha N | --max-length N|auto | --epochs E | --seed N
  --batch-size N | --grad-accum N   per-GPU train batch and accumulation steps (any method;
                              rows per step = batch-size x grad-accum x GPUs; set after --gpus)
                              patch the composed recipe; train gets an auto --variant
  --tag NAME                  experiment-id prefix; on train, Halo --variant (lowercase)
  --dry-run                   print commands only; no files, downloads or Modal calls

Modal only:
  --track NAME                mistral (default, or POSTTRAIN_TRACK) / qwen / inkling / nemotron
  --gpus N                    GPUs to train on (default 1). Requests N of the track's GPU on
                              Modal, launches N ranks, divides gradient_accumulation_steps by N
                              (same rows per step) and sets expert_parallel_size N on an MoE
                              recipe (Nemotron: 1, 2 or 8)
  --max-length auto           size Qwen4 SFT from local JSONL conversations before row caps
  --teacher ID                required for teacher-distill
  --foreground                keep Modal attached (default: --detach)
  --no-prepare                do not auto-convert a domain that is not halo_ready
  --no-hf-push                skip pushing the trained model to Hugging Face
  -- --report-to-none --sweep-lrs 5e-5,1e-4   train only, Qwen4 LoRA, requires --no-hf-push

Needs local-commands.sh (rejected here): --sources, --jsonl, --domains-multiple,
  --dataset-dir.

Commands:
  models        list students for the selected track
  domains       list catalog domains and Halo readiness
  compose       generate the selected recipe locally
  parse         generate and parse the recipe in Modal (CPU)
  train         generate a recipe and train with Halo on Modal GPU
  experiment    baseline -> Halo training -> trained evaluation -> comparison
  baseline      run only the experiment's baseline stage
  help          show this help

Examples:
  bash posttrain/modal-commands.sh experiment --domain insurance --preset smoke --mode qlora
  bash posttrain/modal-commands.sh train --domain math --lr 1e-4 --lora-r 8 --steps 10
  bash posttrain/modal-commands.sh experiment --domain math --eval-tasks gsm8k --steps 20
  bash posttrain/modal-commands.sh experiment --domain insurance --preset sft-dpo
  bash posttrain/modal-commands.sh experiment --domain cyber --synth-data-used only --steps 50
  bash posttrain/modal-commands.sh experiment --domain code --synth-data-used train --steps 50
  bash posttrain/modal-commands.sh train --domain code --synth-data-used train-eval --steps 50
  bash posttrain/modal-commands.sh experiment --domain code --traces-used domain --steps 50
  bash posttrain/modal-commands.sh experiment --domain math --steps 100 \
    --train-limit 1000 --heldout-limit 100 --eval-limit 50
  bash posttrain/modal-commands.sh experiment --track qwen --student qwen3.5-9b --domain math --dry-run
  bash posttrain/modal-commands.sh experiment --domain math -- --rerun-baseline --report-to-none

The track selects the GPU/image. These are Halo runs; no local GPU is needed.
Preset is a row/step budget (or a method stack), not LoRA vs full; --adapter / --mode
selects the training mode. Trackio logging follows the apps' defaults. Trained checkpoints
are pushed to Hugging Face by default (HALO_HF_PUSH=1); pass --no-hf-push to skip.
For SFT / teacher-distill with --data catalog, a domain that is not halo_ready is converted
with datasets/prepare.py first. DPO, KTO, grpo/offline, and --data synth skip prepare and
require the matching file under datasets/out/synth/<domain>/. A stack preset owns methods, data and
per-stage steps; --method / --data / --steps are refused with it. Extra options after -- go
to the app (e.g. --resume ID). Install with `uv sync` in posttrain/ and authenticate with Modal.
EOF
}

fail() { echo "$*" >&2; exit 2; }
run() {
  if (( dry )); then
    printf '%q ' "$@"
    printf '\n'
  else
    if [[ "${1:-}" == uv && " $* " == *" modal run "* ]]; then
      export POSTTRAIN_DEPLOY_START
      POSTTRAIN_DEPLOY_START=$(date +%s)
      printf 'Starting Modal deployment for %s/%s (Hub push=%s)\n' "$track" "$domain" "$hf_push" >&2
    fi
    "$@"
  fi
}

config_stem() {
  local method_slug="${1//\//-}" adapter="$2" suffix=""
  [[ "$synth_used" == none ]] || suffix="__synth-$synth_used"
  [[ "$traces_used" == none ]] || suffix="${suffix}__traces"
  if [[ "$1" == teacher-distill ]]; then
    printf 'generated/%s__%s__%s__%s__%s%s.yaml' "$student" "$domain" "$method_slug" "$teacher" "$adapter" "$suffix"
  else
    printf 'generated/%s__%s__%s__%s%s.yaml' "$student" "$domain" "$method_slug" "$adapter" "$suffix"
  fi
}

require_synth_export() {
  local synth_export="$1" remedy="$2"
  if [[ -s "$HERE/$synth_export" ]]; then
    return 0
  fi
  if (( dry )); then
    printf 'dry-run: would require %s (%s)\n' "$synth_export" "$remedy"
    return 0
  fi
  fail "missing synth export: $synth_export; $remedy"
}

prepare_method_data() {
  local method="$1" data="$2"
  case "$method" in
    dpo)
      require_synth_export \
        "datasets/out/synth/${domain}/dpo.jsonl" \
        "run: python -m posttrain.synth.export --domain $domain"
      ;;
    kto)
      require_synth_export \
        "datasets/out/synth/${domain}/kto.jsonl" \
        "run: python -m posttrain.synth.export --domain $domain"
      ;;
    grpo/offline)
      require_synth_export \
        "datasets/out/synth/${domain}/grpo_offline.jsonl" \
        "run: python -m posttrain.synth.export --domain $domain"
      ;;
    *)
      if [[ "$synth_used" != none ]]; then
        require_synth_export \
          "datasets/out/synth/${domain}/train.jsonl" \
          "run synth generate for domain $domain"
      fi
      if [[ "$data" == synth ]]; then
        require_synth_export \
          "datasets/out/synth/${domain}/train.jsonl" \
          "run synth generate for domain $domain"
      elif [[ "$data" == traces ]]; then
        # compose_config.py refuses a missing or empty trace JSONL with its convert command.
        return 0
      else
        if [[ "$domain" == cyber ]]; then
          local file=datasets/out/cyber_heimdall.messages.jsonl
          if [[ ! -s "$file" ]]; then
            (( ! no_prepare )) || fail "missing $file; omit --no-prepare to convert Heimdall"
            run uv run --group local python datasets/convert.py --entry cyber_heimdall -n 0
          fi
          run uv run python datasets/convert.py --entry cyber_heimdall --check-full-messages ||
            fail "rebuild with: cd posttrain && uv run --group local python datasets/convert.py --entry cyber_heimdall -n 0"
          return 0
        fi
        local domain_ready=0
        if uv run --group local python datasets/prepare.py --domain "$domain" --check-ready; then
          domain_ready=1
        fi
        if (( ! no_prepare && ! domain_ready )); then
          run uv run --group local python datasets/prepare.py --domain "$domain"
        fi
      fi
      ;;
  esac
}

compose_one() {
  local method="$1" data="$2" adapter="$3"
  local compose_args=(compose --method "$method" --student "$student" --domain "$domain" --data "$data" --adapter "$adapter" --gpus "$gpus")
  [[ "$synth_used" == none ]] || compose_args+=(--synth-mix "$synth_used")
  [[ "$traces_used" == none ]] || compose_args+=(--traces-mix "$traces_used")
  if [[ -n "$teacher" ]]; then
    compose_args+=(--teacher "$teacher")
  fi
  run "${compose[@]}" "${compose_args[@]}"
}

# Patch composed YAML with shared knobs. Prints the variant slug on stdout (may be empty).
patch_composed() {
  local config_rel="$1"
  local recipe_path="tracks/$track/configs/$config_rel"
  local patch_args=(uv run python scripts/patch_recipe.py "$recipe_path")
  if [[ "$max_length" == auto ]]; then
    [[ "$method" == sft && "$student" == qwen4-35b-a3b && "$preset_kind" != stack ]] ||
      fail "--max-length auto requires single-stage Qwen4 SFT"
    patch_args=(uv run --group local python scripts/patch_recipe.py "$recipe_path")
  fi
  [[ -n "$lr" ]] && patch_args+=(--learning-rate "$lr")
  [[ -n "$lora_r" ]] && patch_args+=(--lora-r "$lora_r")
  [[ -n "$lora_alpha" ]] && patch_args+=(--lora-alpha "$lora_alpha")
  [[ -n "$max_length" ]] && patch_args+=(--max-length "$max_length")
  [[ -n "$epochs" ]] && patch_args+=(--num-train-epochs "$epochs")
  [[ -n "$seed" ]] && patch_args+=(--seed "$seed")
  [[ -n "$batch_size" ]] && patch_args+=(--per-device-train-batch-size "$batch_size")
  [[ -n "$grad_accum" ]] && patch_args+=(--gradient-accumulation-steps "$grad_accum")
  if (( ${#patch_args[@]} == 5 )); then
    # uv run python scripts/patch_recipe.py <path> — no knobs.
    printf ''
    return 0
  fi
  if (( dry )); then
    # Command preview on stderr so command substitution only captures the slug.
    printf '%q ' "${patch_args[@]}" >&2
    printf '\n' >&2
    # Deterministic dry-run slug so tests can see a variant without writing the YAML.
    local parts=()
    [[ -n "$lr" ]] && parts+=("lr${lr}")
    [[ -n "$lora_r" ]] && parts+=("r${lora_r}")
    [[ -n "$lora_alpha" ]] && parts+=("a${lora_alpha}")
    [[ -n "$max_length" ]] && parts+=("len${max_length}")
    [[ -n "$epochs" ]] && parts+=("ep${epochs}")
    [[ -n "$seed" ]] && parts+=("seed${seed}")
    [[ -n "$batch_size" ]] && parts+=("bs${batch_size}")
    [[ -n "$grad_accum" ]] && parts+=("ga${grad_accum}")
    local IFS=-
    printf '%s' "${parts[*]}"
    return 0
  fi
  "${patch_args[@]}"
}

resolve_variant() {
  local patch_slug="$1"
  if [[ -n "$tag" ]]; then
    [[ "$tag" =~ ^[a-z0-9][a-z0-9.-]*$ ]] || fail "--tag for train must be a Halo variant (lowercase [a-z0-9.-])"
    printf '%s' "$tag"
    return 0
  fi
  printf '%s' "$patch_slug"
}

command="${1:-help}"
[[ $# -eq 0 ]] || shift
case "$command" in
  help|-h|--help) usage; exit 0 ;;
  models|domains|compose|parse|train|experiment|baseline) ;;
  *) fail "unknown command: $command (use help)" ;;
esac

track="${POSTTRAIN_TRACK:-mistral}"
student="${STUDENT:-}"
domain=""
method=sft
adapter=lora
adapter_set=0
teacher=""
data=catalog
synth_used=none
traces_used=none
steps=""
preset=""
split_preset=""
train_limit=""
heldout_limit=""
eval_limit=""
eval_spec=""
eval_tasks=""
lr=""
lora_r=""
lora_alpha=""
batch_size=""
grad_accum=""
max_length=""
epochs=""
seed=""
gpus=1
tag=""
dry=0
detached=1
no_prepare=0
hf_push=1
size_args=()
eval_args=()
extra=()
while (( $# )); do
  case "$1" in
    --track|--student|--model|--domain|--method|--adapter|--mode|--teacher|--data|--steps|--eval-spec|--preset|--split-preset|--eval-tasks|--tag|--lr|--lora-r|--lora-alpha|--max-length|--epochs|--seed|--batch-size|--grad-accum|--gpus|--synth-data-used|--traces-used)
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || fail "$1 needs a value"
      case "$1" in
        --track) track="$2" ;;
        --student|--model) student="$2" ;;
        --domain) domain="$2" ;;
        --method) method="$2" ;;
        --adapter|--mode) adapter="$2"; adapter_set=1 ;;
        --teacher) teacher="$2" ;;
        --data) data="$2" ;;
        --synth-data-used) synth_used="$2" ;;
        --traces-used) traces_used="$2" ;;
        --steps) steps="$2" ;;
        --split-preset) split_preset="$2" ;;
        --preset) preset="$2" ;;
        --eval-spec) eval_spec="$2" ;;
        --eval-tasks) eval_tasks="$2" ;;
        --tag) tag="$2" ;;
        --lr) lr="$2" ;;
        --lora-r) lora_r="$2" ;;
        --lora-alpha) lora_alpha="$2" ;;
        --max-length) max_length="$2" ;;
        --epochs) epochs="$2" ;;
        --seed) seed="$2" ;;
        --batch-size) batch_size="$2" ;;
        --grad-accum) grad_accum="$2" ;;
        --gpus) gpus="$2" ;;
      esac
      shift 2 ;;
    --dry-run) dry=1; shift ;;
    --foreground) detached=0; shift ;;
    --no-prepare) no_prepare=1; shift ;;
    --no-hf-push) hf_push=0; shift ;;
    --train-limit|--heldout-limit|--eval-limit|--n-train|--n-eval)
      [[ $# -ge 2 && ( "$2" == full || "$2" =~ ^[0-9]+$ ) ]] || fail "$1 needs a nonnegative integer or full"
      option="$1"
      case "$option" in
        --n-train) option=--train-limit ;;
        --n-eval) option=--heldout-limit ;;
      esac
      case "$option" in
        --train-limit) train_limit="$2" ;;
        --heldout-limit) heldout_limit="$2" ;;
        --eval-limit) eval_limit="$2" ;;
      esac
      shift 2 ;;
    --sources|--jsonl|--domains-multiple|--dataset-dir)
      fail "$1 needs local-commands.sh" ;;
    --) shift; extra=("$@"); break ;;
    *) fail "unknown option: $1 (app options go after --)" ;;
  esac
done

if [[ -n "$preset" && "$command" != experiment && "$command" != baseline ]]; then
  fail "--preset applies only to experiment/baseline"
fi

for option in "${extra[@]}"; do
  case "${option%%=*}" in
    --config|--method|--max-steps|--eval-spec|--stage|--stages|--train-limit|--heldout-limit|--eval-limit|--n-train|--n-eval|--nproc)
      fail "$option is controlled by this helper; use its command/options" ;;
  esac
done

if [[ -n "$split_preset" ]]; then
  case "$command" in
    train|parse|experiment) ;;
    *) fail "--split-preset applies to train, parse or experiment" ;;
  esac
  split_budget=$(uv run python scripts/experiment_preset.py --track "$track" --domain "$domain" --preset "$split_preset" --format shell) || fail "invalid split preset"
  while IFS='=' read -r key value; do
    case "$key" in
      kind) [[ "$value" == budget ]] || fail "split presets require a budget" ;;
      train_limit) [[ -n "$train_limit" ]] || train_limit="$value" ;;
      heldout_limit) [[ -n "$heldout_limit" ]] || heldout_limit="$value" ;;
    esac
  done <<< "$split_budget"
fi

if [[ -n "$eval_limit" ]] && [[ "$command" != experiment && "$command" != baseline ]]; then
  fail "--eval-limit applies only to experiment/baseline"
fi
if [[ -n "$eval_tasks" ]] && [[ "$command" != experiment && "$command" != baseline ]]; then
  fail "--eval-tasks applies only to experiment/baseline"
fi
if [[ -n "$train_limit$heldout_limit" ]] && [[ "$command" == models || "$command" == domains || "$command" == compose ]]; then
  fail "dataset limits apply to parse/train/experiment/baseline"
fi
if [[ -n "$lr$lora_r$lora_alpha$max_length$epochs$seed$batch_size$grad_accum" ]] && [[ "$command" == models || "$command" == domains ]]; then
  fail "recipe knobs apply to compose/parse/train/experiment/baseline"
fi

[[ "$track" =~ ^[a-zA-Z0-9._-]+$ && -f "tracks/$track/track.yaml" ]] || fail "unknown track: $track"
[[ -z "$steps" || "$steps" =~ ^[0-9]+$ ]] || fail "--steps must be a nonnegative integer"
[[ -z "$lora_r" || "$lora_r" =~ ^[0-9]+$ ]] || fail "--lora-r must be a nonnegative integer"
[[ -z "$lora_alpha" || "$lora_alpha" =~ ^[0-9]+$ ]] || fail "--lora-alpha must be a nonnegative integer"
[[ -z "$max_length" || "$max_length" == auto || "$max_length" =~ ^[1-9][0-9]*$ ]] || fail "--max-length must be a positive integer or auto"
[[ -z "$seed" || "$seed" =~ ^[0-9]+$ ]] || fail "--seed must be a nonnegative integer"
[[ -z "$batch_size" || "$batch_size" =~ ^[1-9][0-9]*$ ]] || fail "--batch-size must be a positive integer"
[[ -z "$grad_accum" || "$grad_accum" =~ ^[1-9][0-9]*$ ]] || fail "--grad-accum must be a positive integer"
[[ "$gpus" =~ ^[1-9][0-9]*$ ]] || fail "--gpus must be a positive integer"
if [[ -n "$lr" ]] && ! [[ "$lr" =~ ^[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$ ]]; then
  fail "--lr must be a number"
fi
if [[ -n "$epochs" ]] && ! [[ "$epochs" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
  fail "--epochs must be a nonnegative number"
fi
case "$method" in
  offline) method=grpo/offline ;;
esac
case "$method" in
  sft|dpo|kto|grpo/offline|teacher-distill) ;;
  *) fail "unsupported method: $method (expected sft, dpo, kto, grpo/offline, or teacher-distill)" ;;
esac
case "$adapter" in
  lora|qlora|full) ;;
  *) fail "unsupported --adapter: $adapter (expected lora, qlora, or full)" ;;
esac
case "$data" in
  catalog|synth) ;;
  traces)
    [[ "$method" == sft || "$method" == teacher-distill ]] ||
      fail "--data traces trains on the domain's trace_sources; it needs sft or teacher-distill" ;;
  *) fail "unsupported --data: $data (expected catalog, synth or traces)" ;;
esac
if [[ "$method" == teacher-distill ]]; then
  [[ -n "$teacher" ]] || fail "teacher-distill requires --teacher <id> (use models --track $track / teachers in models.yaml)"
else
  [[ -z "$teacher" ]] || fail "--teacher is only valid with --method teacher-distill"
fi
case "$synth_used" in
  none) ;;
  only|train|train-eval)
    [[ "$data" == catalog && ( "$method" == sft || "$method" == teacher-distill ) ]] ||
      fail "--synth-data-used $synth_used adds synth rows to the catalog mix; it needs --data catalog with sft or teacher-distill"
    [[ "$command" != models && "$command" != domains ]] || fail "--synth-data-used applies to compose/parse/train/experiment/baseline"
    if [[ "$synth_used" == only ]]; then
      data=synth
      synth_used=none
    fi ;;
  *) fail "unsupported --synth-data-used: $synth_used (expected none, only, train, or train-eval)" ;;
esac
case "$traces_used" in
  none) ;;
  domain)
    [[ "$data" == catalog && ( "$method" == sft || "$method" == teacher-distill ) ]] ||
      fail "--traces-used domain adds agent traces to the catalog mix; it needs --data catalog with sft or teacher-distill"
    [[ "$command" != models && "$command" != domains ]] || fail "--traces-used applies to compose/parse/train/experiment/baseline" ;;
  *) fail "unsupported --traces-used: $traces_used (expected none or domain)" ;;
esac
export POSTTRAIN_TRACK="$track"
export POSTTRAIN_STUDENT="$student"
export HALO_HF_PUSH="$hf_push"
export POSTTRAIN_GPUS="$gpus"
compose=(uv run python scripts/compose_config.py --track "$track")
if (( dry )); then
  printf 'cd %q\nexport POSTTRAIN_TRACK=%q HALO_HF_PUSH=%q POSTTRAIN_STUDENT=%q POSTTRAIN_GPUS=%q\n' \
    "$HERE" "$track" "$hf_push" "$student" "$gpus"
fi
case "$command" in
  models|domains)
    [[ ${#extra[@]} -eq 0 ]] || fail "$command does not take app options"
    kind=students
    [[ "$command" != domains ]] || kind=domains
    run "${compose[@]}" list "$kind"
    exit 0 ;;
esac

[[ -n "$student" || "$track" != mistral ]] || student=ministral3-8b-instruct
[[ -n "$student" ]] || fail "select --student for track $track (use models --track $track)"
[[ -n "$domain" ]] || fail "--domain is required (use domains)"
for value in "$student" "$domain" ${teacher:+"$teacher"}; do
  [[ "$value" =~ ^[a-zA-Z0-9._-]+$ ]] || fail "invalid student/domain/teacher identifier: $value"
done

preset_kind=""
declare -a stage_methods=()
declare -a stage_data=()
declare -a stage_steps=()
declare -a stage_adapters=()
if [[ -n "$preset" ]]; then
  [[ "$command" == experiment || "$command" == baseline ]] || fail "--preset applies only to experiment/baseline"
  # One call: experiment_preset --format shell emits key=value lines the helper can source.
  preset_shell=$(uv run python scripts/experiment_preset.py --track "$track" --domain "$domain" --preset "$preset" --format shell) || fail "could not resolve preset $preset for $track/$domain"
  preset_kind=""
  preset_adapter=""
  preset_steps=""
  preset_train_limit=""
  preset_heldout_limit=""
  preset_eval_spec=""
  stage_count=0
  while IFS= read -r line; do
    [[ -n "$line" ]] || continue
    key=${line%%=*}
    value=${line#*=}
    case "$key" in
      kind) preset_kind="$value" ;;
      adapter) preset_adapter="$value" ;;
      steps) preset_steps="$value" ;;
      train_limit) preset_train_limit="$value" ;;
      heldout_limit) preset_heldout_limit="$value" ;;
      eval_spec) preset_eval_spec="$value" ;;
      stage_count) stage_count="$value" ;;
      stage_*_method) stage_methods+=("$value") ;;
      stage_*_data) stage_data+=("$value") ;;
      stage_*_steps) stage_steps+=("$value") ;;
      stage_*_adapter) stage_adapters+=("$value") ;;
    esac
  done <<< "$preset_shell"
  [[ -n "$preset_kind" ]] || fail "preset $preset produced no kind"
  [[ -n "$eval_spec" ]] || eval_spec="$preset_eval_spec"
  [[ -n "$train_limit" ]] || train_limit="$preset_train_limit"
  [[ -n "$heldout_limit" ]] || heldout_limit="$preset_heldout_limit"
  if [[ "$preset_kind" == budget ]]; then
    [[ "$method" == sft && "$data" == catalog ]] || fail "budget presets require --method sft --data catalog"
    [[ -n "$steps" ]] || steps="$preset_steps"
    printf 'Preset %s (%s/%s): steps=%s train-limit=%s heldout-limit=%s eval-spec=%s; suite owns per-task caps.\n' \
      "$preset" "$track" "$domain" "$steps" "$train_limit" "$heldout_limit" "$eval_spec"
  elif [[ "$preset_kind" == stack ]]; then
    [[ -z "$steps" ]] || fail "stack presets own per-stage steps; omit --steps"
    [[ "$synth_used" == none ]] || fail "stack presets own their data; omit --synth-data-used"
    [[ "$traces_used" == none ]] || fail "stack presets own their data; omit --traces-used"
    if [[ "$method" != sft || "$data" != catalog ]]; then
      fail "stack presets own methods and data; omit --method / --data"
    fi
    [[ "$stage_count" -eq 2 && ${#stage_methods[@]} -eq 2 ]] || fail "stack preset must declare two stages"
    if (( adapter_set )); then
      for ((i = 0; i < ${#stage_adapters[@]}; i++)); do
        if [[ "${stage_adapters[$i]}" == "$preset_adapter" ]]; then
          stage_adapters[$i]="$adapter"
        fi
      done
    fi
    printf 'Preset %s (%s/%s stack): %s -> %s; train-limit=%s heldout-limit=%s eval-spec=%s\n' \
      "$preset" "$track" "$domain" "${stage_methods[0]}" "${stage_methods[1]}" \
      "$train_limit" "$heldout_limit" "$eval_spec"
  else
    fail "unknown preset kind: $preset_kind"
  fi
fi

if [[ -n "$epochs" ]]; then
  if [[ -n "$steps" && "$steps" != 0 ]]; then
    fail "--epochs requires --steps 0 when a step budget is set"
  fi
  steps=0
fi
[[ -n "$steps" || "$preset_kind" == stack ]] || steps=10
[[ -z "$train_limit" ]] || size_args+=(--train-limit "$train_limit")
[[ -z "$heldout_limit" ]] || size_args+=(--heldout-limit "$heldout_limit")
[[ -z "$eval_limit" ]] || eval_args+=(--eval-limit "$eval_limit")
[[ -z "$eval_tasks" ]] || eval_args+=(--eval-tasks "$eval_tasks")
[[ -z "$tag" ]] || eval_args+=(--tag "$tag")
[[ "$preset_kind" != budget ]] || eval_args+=(--budget-preset "$preset")
if [[ "$command" == experiment || "$command" == baseline ]]; then
  if [[ -z "$eval_spec" ]]; then
    if [[ -f "tracks/$track/evals/$domain.yaml" ]]; then
      eval_spec="tracks/$track/evals/$domain.yaml"
    elif [[ "$domain" == math ]]; then
      eval_spec="tracks/mistral/evals/math-smoke.yaml"
    else
      fail "--eval-spec is required for domain $domain"
    fi
  elif [[ "$eval_spec" != /* && -f "$CALLER_DIR/$eval_spec" ]]; then
    eval_spec="$CALLER_DIR/$eval_spec"
  fi
  [[ -f "$eval_spec" ]] || fail "evaluation spec not found: $eval_spec"
  run env "PYTHONPATH=$HERE/..${PYTHONPATH:+:$PYTHONPATH}" uv run python -c '
import sys
from posttrain.experiments import load_eval_spec
spec = load_eval_spec(sys.argv[1])
if spec["domain"] != sys.argv[2]:
    raise SystemExit("evaluation domain must match --domain: " + spec["domain"])
tasks = [part.strip() for part in sys.argv[3].split(",") if part.strip()] if sys.argv[3] else spec["tasks"]
if not tasks:
    raise SystemExit("evaluation has no tasks")
print("evaluation tasks: " + ", ".join(tasks))
' "$eval_spec" "$domain" "$eval_tasks"
elif [[ -n "$eval_spec$eval_tasks" ]]; then
  fail "--eval-spec / --eval-tasks apply only to experiment/baseline"
fi
if [[ "$command" == compose && ${#extra[@]} -gt 0 ]]; then
  fail "compose does not take app options"
fi

export POSTTRAIN_MOUNT_CONFIGS=""
modal=(uv run modal run)
if (( detached )) && [[ "$command" != parse ]]; then
  modal+=(--detach)
fi

if [[ "$preset_kind" == stack ]]; then
  stages_json="["
  for ((i = 0; i < ${#stage_methods[@]}; i++)); do
    prepare_method_data "${stage_methods[$i]}" "${stage_data[$i]}"
    compose_one "${stage_methods[$i]}" "${stage_data[$i]}" "${stage_adapters[$i]}"
    stage_config="$(config_stem "${stage_methods[$i]}" "${stage_adapters[$i]}")"
    patch_composed "$stage_config" >/dev/null
    POSTTRAIN_MOUNT_CONFIGS+="$stage_config:"
    (( i > 0 )) && stages_json+=","
    stages_json+=$(printf '{"config":"%s","method":"%s","max_steps":%s}' \
      "$stage_config" "${stage_methods[$i]}" "${stage_steps[$i]}")
  done
  stages_json+="]"
  stage=all
  [[ "$command" != baseline ]] || stage=baseline
  modal=(uv run --group hub "${modal[@]:2}")
  run "${modal[@]}" modal/experiment_app.py::run --eval-spec "$eval_spec" \
    --stages "$stages_json" --stage "$stage" --nproc "$gpus" "${size_args[@]}" "${eval_args[@]}" "${extra[@]}"
  exit 0
fi

prepare_method_data "$method" "$data"
compose_one "$method" "$data" "$adapter"
config="$(config_stem "$method" "$adapter")"
patch_slug="$(patch_composed "$config")"
variant="$(resolve_variant "$patch_slug")"
[[ "$command" != compose ]] || exit 0

POSTTRAIN_MOUNT_CONFIGS="$config"
case "$command" in
  parse)
    run "${modal[@]}" modal/halo_app.py::parse_config --method "$method" --config "$config" \
      "${size_args[@]}" "${extra[@]}" ;;
  train)
    run "${modal[@]}" modal/halo_app.py::launch --method "$method" --config "$config" \
      --max-steps "$steps" --nproc "$gpus" ${variant:+--variant "$variant"} "${size_args[@]}" "${extra[@]}" ;;
  experiment|baseline)
    stage=all
    [[ "$command" != baseline ]] || stage=baseline
    # The card builder needs jinja2 and huggingface_hub, which live in the hub group.
    modal=(uv run --group hub "${modal[@]:2}")
    run "${modal[@]}" modal/experiment_app.py::run --config "$config" --eval-spec "$eval_spec" \
      --method "$method" --max-steps "$steps" --stage "$stage" --nproc "$gpus" "${size_args[@]}" "${eval_args[@]}" "${extra[@]}" ;;
esac
