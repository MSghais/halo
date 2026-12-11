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

Commands:
  models        list students for the selected track
  domains       list catalog domains and Halo readiness
  compose       generate the selected recipe locally
  parse         generate and parse the recipe in Modal (CPU)
  train         generate a recipe and train with Halo on Modal GPU
  experiment    baseline -> Halo training -> trained evaluation -> comparison
  baseline      run only the experiment's baseline stage
  help          show this help

Options:
  --track NAME       mistral (default, or POSTTRAIN_TRACK) / qwen
  --student ID       model registry ID; --model is an alias
                     default: ministral3-8b-instruct for mistral
                     other tracks require an explicit student
  --domain NAME      required for compose/parse/train/experiment/baseline
  --method NAME      sft (default), dpo, grpo/offline (alias: offline), teacher-distill
  --adapter NAME     lora (default), qlora, or full
  --teacher ID       required for teacher-distill (models.yaml teachers)
  --data SOURCE      catalog (default) or synth; synth uses datasets/out/synth/<domain>/train.jsonl
                     for sft / teacher-distill
  --preset NAME      smoke, pilot, full (budget) for insurance, banking, admin, fr_regulated;
                     sft-dpo (stack) for insurance
  --steps N          training steps (default 10, or preset); 0 uses the recipe budget
  --train-limit N|full    training rows (alias: --n-train; default: recipe dataset)
  --heldout-limit N|full  held-out loss rows (alias: --n-eval; default: recipe split)
  --eval-limit N|full     examples per benchmark task (default: eval spec; 0 = full)
  --eval-spec PATH   evaluation YAML, relative to your current directory or posttrain/
                     math defaults to tracks/mistral/evals/math-smoke.yaml
  --foreground      keep Modal attached (default: --detach)
  --no-prepare      do not auto-convert/publish a domain that is not halo_ready
  --no-hf-push      skip pushing the trained model to Hugging Face (HALO_HF_PUSH=0)
  --dry-run         print commands only; no files, downloads or Modal calls

Examples:
  bash posttrain/modal-commands.sh models --track qwen
  bash posttrain/modal-commands.sh domains
  bash posttrain/modal-commands.sh train --domain math --steps 100
  bash posttrain/modal-commands.sh train --domain math --adapter full --steps 10
  bash posttrain/modal-commands.sh parse --domain math --method dpo
  bash posttrain/modal-commands.sh train --domain math --method dpo --steps 10
  bash posttrain/modal-commands.sh train --domain math --method grpo/offline --steps 10
  bash posttrain/modal-commands.sh experiment --domain math --method teacher-distill \
    --student ministral3-3b-base --teacher ministral3-8b-base --data synth --steps 20
  bash posttrain/modal-commands.sh experiment --domain insurance --preset smoke
  bash posttrain/modal-commands.sh experiment --domain insurance --preset sft-dpo
  bash posttrain/modal-commands.sh experiment --domain insurance --preset full --train-limit 1000
  bash posttrain/modal-commands.sh experiment --domain math --steps 100
  bash posttrain/modal-commands.sh experiment --domain math --steps 100 \
    --train-limit 1000 --heldout-limit 100 --eval-limit 50
  bash posttrain/modal-commands.sh experiment --domain math --steps 0 \
    --train-limit full --heldout-limit full --eval-limit full
  bash posttrain/modal-commands.sh experiment --track qwen --student qwen3.5-9b --domain math --dry-run
  bash posttrain/modal-commands.sh experiment --domain general --eval-spec /path/to/general.yaml
  bash posttrain/modal-commands.sh experiment --domain math -- --rerun-baseline --report-to-none

The track selects the GPU/image. These are Halo runs; no local GPU is needed.
Trackio logging follows the apps' defaults. Trained checkpoints are pushed to Hugging Face
by default (HALO_HF_PUSH=1); pass --no-hf-push to skip. For SFT / teacher-distill with
--data catalog, a domain that is not halo_ready is converted with datasets/prepare.py first.
DPO, grpo/offline, and --data synth skip prepare and require the matching file under
datasets/out/synth/<domain>/. Put HF_TOKEN in posttrain/.env to publish Hub datasets;
without it, prepare writes local JSONL that Modal mounts. The Modal `huggingface` secret
is only inside Modal — it does not feed prepare. --no-prepare keeps the hard failure.
A stack preset (for example insurance sft-dpo) owns methods, data and per-stage steps;
--method / --data / --steps are refused with it. Extra options after -- go to the app
(e.g. --resume ID); keep original inputs on resume.
The math smoke eval uses 50 examples and one seed, not final competition evidence.
Install the workshop dependencies with `uv sync` in posttrain/ and authenticate with Modal.
EOF
}

fail() { echo "$*" >&2; exit 2; }
run() {
  if (( dry )); then
    printf '%q ' "$@"
    printf '\n'
  else
    "$@"
  fi
}

config_stem() {
  local method_slug="${1//\//-}" adapter="$2"
  if [[ "$1" == teacher-distill ]]; then
    printf 'generated/%s__%s__%s__%s__%s.yaml' "$student" "$domain" "$method_slug" "$teacher" "$adapter"
  else
    printf 'generated/%s__%s__%s__%s.yaml' "$student" "$domain" "$method_slug" "$adapter"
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
    grpo/offline)
      require_synth_export \
        "datasets/out/synth/${domain}/grpo_offline.jsonl" \
        "run: python -m posttrain.synth.export --domain $domain"
      ;;
    *)
      if [[ "$data" == synth ]]; then
        require_synth_export \
          "datasets/out/synth/${domain}/train.jsonl" \
          "run synth generate for domain $domain"
      else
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
  local compose_args=(compose --method "$method" --student "$student" --domain "$domain" --data "$data" --adapter "$adapter")
  if [[ -n "$teacher" ]]; then
    compose_args+=(--teacher "$teacher")
  fi
  run "${compose[@]}" "${compose_args[@]}"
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
steps=""
preset=""
train_limit=""
heldout_limit=""
eval_limit=""
eval_spec=""
dry=0
detached=1
no_prepare=0
hf_push=1
size_args=()
eval_args=()
extra=()
while (( $# )); do
  case "$1" in
    --track|--student|--model|--domain|--method|--adapter|--teacher|--data|--steps|--eval-spec|--preset)
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || fail "$1 needs a value"
      case "$1" in
        --track) track="$2" ;;
        --student|--model) student="$2" ;;
        --domain) domain="$2" ;;
        --method) method="$2" ;;
        --adapter) adapter="$2"; adapter_set=1 ;;
        --teacher) teacher="$2" ;;
        --data) data="$2" ;;
        --steps) steps="$2" ;;
        --preset) preset="$2" ;;
        --eval-spec) eval_spec="$2" ;;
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
    --) shift; extra=("$@"); break ;;
    *) fail "unknown option: $1 (app options go after --)" ;;
  esac
done

if [[ -n "$preset" && "$command" != experiment && "$command" != baseline ]]; then
  fail "--preset applies only to experiment/baseline"
fi

for option in "${extra[@]}"; do
  case "${option%%=*}" in
    --config|--method|--max-steps|--eval-spec|--stage|--stages|--train-limit|--heldout-limit|--eval-limit|--n-train|--n-eval)
      fail "$option is controlled by this helper; use its command/options" ;;
  esac
done

if [[ -n "$eval_limit" ]] && [[ "$command" != experiment && "$command" != baseline ]]; then
  fail "--eval-limit applies only to experiment/baseline"
fi
if [[ -n "$train_limit$heldout_limit" ]] && [[ "$command" == models || "$command" == domains || "$command" == compose ]]; then
  fail "dataset limits apply to parse/train/experiment/baseline"
fi

[[ "$track" =~ ^[a-zA-Z0-9._-]+$ && -f "tracks/$track/track.yaml" ]] || fail "unknown track: $track"
[[ -z "$steps" || "$steps" =~ ^[0-9]+$ ]] || fail "--steps must be a nonnegative integer"
case "$method" in
  offline) method=grpo/offline ;;
esac
case "$method" in
  sft|dpo|grpo/offline|teacher-distill) ;;
  *) fail "unsupported method: $method (expected sft, dpo, grpo/offline, or teacher-distill)" ;;
esac
case "$adapter" in
  lora|qlora|full) ;;
  *) fail "unsupported --adapter: $adapter (expected lora, qlora, or full)" ;;
esac
case "$data" in
  catalog|synth) ;;
  *) fail "unsupported --data: $data (expected catalog or synth)" ;;
esac
if [[ "$method" == teacher-distill ]]; then
  [[ -n "$teacher" ]] || fail "teacher-distill requires --teacher <id> (use models --track $track / teachers in models.yaml)"
else
  [[ -z "$teacher" ]] || fail "--teacher is only valid with --method teacher-distill"
fi
if [[ "$data" == synth && ( "$method" == dpo || "$method" == grpo/offline ) ]]; then
  fail "--data synth is only for sft / teacher-distill; $method already uses its synth export"
fi
export POSTTRAIN_TRACK="$track"
export HALO_HF_PUSH="$hf_push"
compose=(uv run python scripts/compose_config.py --track "$track")
if (( dry )); then
  printf 'cd %q\nexport POSTTRAIN_TRACK=%q HALO_HF_PUSH=%q\n' "$HERE" "$track" "$hf_push"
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
  preset_eval_limit=""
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
      eval_limit) preset_eval_limit="$value" ;;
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
  [[ -n "$eval_limit" ]] || eval_limit="$preset_eval_limit"
  if [[ "$preset_kind" == budget ]]; then
    [[ "$method" == sft && "$data" == catalog ]] || fail "budget presets require --method sft --data catalog"
    [[ -n "$steps" ]] || steps="$preset_steps"
    printf 'Preset %s (%s/%s): steps=%s train-limit=%s heldout-limit=%s eval-limit=%s; limits cap available rows.\n' \
      "$preset" "$track" "$domain" "$steps" "$train_limit" "$heldout_limit" "$eval_limit"
  elif [[ "$preset_kind" == stack ]]; then
    [[ -z "$steps" ]] || fail "stack presets own per-stage steps; omit --steps"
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
    printf 'Preset %s (%s/%s stack): %s -> %s; train-limit=%s heldout-limit=%s eval-limit=%s\n' \
      "$preset" "$track" "$domain" "${stage_methods[0]}" "${stage_methods[1]}" \
      "$train_limit" "$heldout_limit" "$eval_limit"
  else
    fail "unknown preset kind: $preset_kind"
  fi
fi

[[ -n "$steps" || "$preset_kind" == stack ]] || steps=10
[[ -z "$train_limit" ]] || size_args+=(--train-limit "$train_limit")
[[ -z "$heldout_limit" ]] || size_args+=(--heldout-limit "$heldout_limit")
[[ -z "$eval_limit" ]] || eval_args+=(--eval-limit "$eval_limit")
if [[ "$command" == experiment || "$command" == baseline ]]; then
  if [[ -z "$eval_spec" ]]; then
    [[ "$domain" == math ]] || fail "--eval-spec is required for domain $domain"
    eval_spec="tracks/mistral/evals/math-smoke.yaml"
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
print("evaluation tasks: " + ", ".join(spec["tasks"]))
' "$eval_spec" "$domain"
elif [[ -n "$eval_spec" ]]; then
  fail "--eval-spec applies only to experiment/baseline"
fi
if [[ "$command" == compose && ${#extra[@]} -gt 0 ]]; then
  fail "compose does not take app options"
fi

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
    (( i > 0 )) && stages_json+=","
    stages_json+=$(printf '{"config":"%s","method":"%s","max_steps":%s}' \
      "$stage_config" "${stage_methods[$i]}" "${stage_steps[$i]}")
  done
  stages_json+="]"
  stage=all
  [[ "$command" != baseline ]] || stage=baseline
  modal=(uv run --group hub "${modal[@]:2}")
  run "${modal[@]}" modal/experiment_app.py::run --eval-spec "$eval_spec" \
    --stages "$stages_json" --stage "$stage" "${size_args[@]}" "${eval_args[@]}" "${extra[@]}"
  exit 0
fi

prepare_method_data "$method" "$data"
compose_one "$method" "$data" "$adapter"
[[ "$command" != compose ]] || exit 0
config="$(config_stem "$method" "$adapter")"

case "$command" in
  parse) run "${modal[@]}" modal/halo_app.py::parse_config --method "$method" --config "$config" "${size_args[@]}" "${extra[@]}" ;;
  train) run "${modal[@]}" modal/halo_app.py::launch --method "$method" --config "$config" --max-steps "$steps" "${size_args[@]}" "${extra[@]}" ;;
  experiment|baseline)
    stage=all
    [[ "$command" != baseline ]] || stage=baseline
    # The card builder needs jinja2 and huggingface_hub, which live in the hub group.
    modal=(uv run --group hub "${modal[@]:2}")
    run "${modal[@]}" modal/experiment_app.py::run --config "$config" --eval-spec "$eval_spec" \
      --method "$method" --max-steps "$steps" --stage "$stage" "${size_args[@]}" "${eval_args[@]}" "${extra[@]}" ;;
esac
