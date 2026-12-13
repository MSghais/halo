#!/usr/bin/env bash
# Pull a Modal Trackio SQLite DB so you can inspect it locally.
#
# Default: Halo experiment / train logging (modal-commands.sh experiment|train)
#   volume halo-competition-runs  →  trackio/ft-mistral.db  →  project ft-mistral
#
# Usage:
#   bash posttrain/scripts/pull_trackio_modal.sh
#   bash posttrain/scripts/pull_trackio_modal.sh --show
#   bash posttrain/scripts/pull_trackio_modal.sh --project ft-hf --graphs
#   bash posttrain/scripts/pull_trackio_modal.sh --track ft-gemma
#   bash posttrain/scripts/pull_trackio_modal.sh --small-train          # hf-cache small-train
#   bash posttrain/scripts/pull_trackio_modal.sh --small-train --project halo-small-train-modal
#   bash posttrain/scripts/pull_trackio_modal.sh --list
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
# Halo experiments (modal-commands.sh) — not small-train.
KIND="halo"
VOLUME="halo-competition-runs"
PROJECT="ft-mistral"
DEST="${TRACKIO_PULL_DIR:-$HERE/trackio-halo}"
SHOW=0
GRAPHS=0
LIST=0
MODE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --small-train)
      KIND="small-train"
      VOLUME="hf-cache"
      PROJECT="halo-small-train"
      DEST="${TRACKIO_PULL_DIR:-$HERE/trackio-modal}"
      shift
      ;;
    --halo)
      KIND="halo"
      VOLUME="halo-competition-runs"
      PROJECT="ft-mistral"
      DEST="${TRACKIO_PULL_DIR:-$HERE/trackio-halo}"
      shift
      ;;
    --track|--project)
      PROJECT="${2:?}"
      shift 2
      ;;
    --dest) DEST="${2:?}"; shift 2 ;;
    --backfill|--preview) MODE="$1"; shift ;;
    --show) SHOW=1; shift ;;
    --graphs) GRAPHS=1; shift ;;
    --list) LIST=1; shift ;;
    -h|--help)
      sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "unknown arg: $1 (try --help)" >&2
      exit 1
      ;;
  esac
done

if ! command -v modal >/dev/null 2>&1; then
  echo "modal CLI not found; install/login first" >&2
  exit 1
fi

list_dbs() {
  local volume="$1"
  modal volume ls "$volume" trackio 2>/dev/null | awk -F/ '/\.db$/ {print $NF}' | sort -u
}

if [[ "$LIST" -eq 1 ]]; then
  echo "Halo experiments (halo-competition-runs/trackio):"
  list_dbs halo-competition-runs | sed 's/^/  /' || echo "  (none)"
  echo "small-train (hf-cache/trackio):"
  list_dbs hf-cache | sed 's/^/  /' || echo "  (none)"
  exit 0
fi

if [[ "$KIND" == small-train && -n "$MODE" ]]; then
  echo "Benchmark replay only applies to Halo projects" >&2
  exit 1
fi
"$HERE/.venv/bin/python" "$HERE/scripts/sync_trackio.py" --volume "$VOLUME" --project "$PROJECT" --dest "$DEST" ${MODE:+"$MODE"}
if [[ "$MODE" == --preview ]]; then exit 0; fi

if [[ "$GRAPHS" == 1 ]]; then
  "$HERE/.venv/bin/python" "$HERE/scripts/trackio_graphs.py" "$DEST/$PROJECT.db"
  export TRACKIO_DIR="$DEST"
  exec "$HERE/.venv/bin/trackio" show --project "$PROJECT" --host 127.0.0.1 --frontend "$DEST/$PROJECT-graphs"
fi

echo "ok. open with:"
echo "  TRACKIO_DIR=$DEST $HERE/.venv/bin/trackio show --project $PROJECT --host 127.0.0.1"

if [[ "$SHOW" -eq 1 ]]; then
  export TRACKIO_DIR="$DEST"
  if [[ -x "$HERE/.venv/bin/trackio" ]]; then
    exec "$HERE/.venv/bin/trackio" show --project "$PROJECT" --host 127.0.0.1
  fi
  echo "posttrain/.venv/bin/trackio missing; uv sync --group local in posttrain/" >&2
  exit 1
fi
