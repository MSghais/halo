#!/usr/bin/env bash
# Create track branches and merge them with work.
# Shared code stays on work. competition/submission.yaml and competition/SUBMISSION.md
# stay with the branch that owns that track's submission.
#
#   bash posttrain/scripts/track_branches.sh status
#   bash posttrain/scripts/track_branches.sh new ft-gemma
#   bash posttrain/scripts/track_branches.sh sync ft-gemma
#   bash posttrain/scripts/track_branches.sh land ft-gemma
#
# Merges and commits the merge. Does not pull, rebase, or push.
set -euo pipefail

WORK=work
IDENTITY=(
  competition/submission.yaml
  competition/SUBMISSION.md
)

die() { echo "error: $*" >&2; exit 1; }

root="$(git rev-parse --show-toplevel 2>/dev/null)" || die "run this inside the halo checkout"
cd "$root"

usage() {
  cat <<'EOF'
Usage: bash posttrain/scripts/track_branches.sh <command> [branch]

  status              Local ft-* branches against work: ahead, behind, identity.
  new <branch>        Create the branch from the current local work tip.
  sync <branch>       Merge work into the branch.
  land <branch>       Merge the branch into work.

A short name gemma means the branch ft-gemma. Pass ft-hf in full for Qwen
(a short name qwen would create ft-qwen).

sync keeps this branch's competition/submission.yaml and competition/SUBMISSION.md
when both sides changed them. When only work changed them, sync takes work's copies.
land always keeps work's copies.

The script commits the merge. It does not pull, rebase, or push.
After sync:  git push origin ft-gemma
After land:  git push origin work
Hand-in, when you decide it:  git push public ft-gemma
EOF
}

require_clean() {
  local dirty
  dirty="$(git status --porcelain)"
  [[ -z "$dirty" ]] || die "working tree is not clean. Commit or stash, then run this again."
}

branch_name() {
  local raw="$1"
  [[ -n "$raw" ]] || die "pass a branch, for example ft-gemma"
  if [[ "$raw" != ft-* ]]; then
    raw="ft-$raw"
  fi
  [[ "$raw" =~ ^ft-[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || die "branch must look like ft-gemma (got $raw)"
  [[ "$raw" != "$WORK" ]] || die "refusing $raw"
  printf '%s\n' "$raw"
}

require_local_branch() {
  git show-ref --verify --quiet "refs/heads/$1" || die "local branch $1 does not exist"
}

blob() {
  git rev-parse "$1:$2" 2>/dev/null || echo missing
}

# True when this file should be restored from the branch we are on.
# mode "always": land into work. mode "both": sync, and only when the two
# sides both changed the file or the merge conflicted on it.
keep_ours() {
  local file="$1" base="$2" incoming="$3" mode="$4"
  local ours theirs base_blob
  if [[ "$mode" == always ]]; then
    return 0
  fi
  if git ls-files -u -- "$file" | grep -q .; then
    return 0
  fi
  ours="$(blob HEAD "$file")"
  theirs="$(blob "$incoming" "$file")"
  base_blob="$(blob "$base" "$file")"
  [[ "$ours" != "$base_blob" && "$theirs" != "$base_blob" && "$ours" != "$theirs" ]]
}

merge_keeping_identity() {
  local incoming="$1" mode="$2"
  local base merge_rc merge_head file others current
  require_local_branch "$incoming"
  if git merge-base --is-ancestor "$incoming" HEAD; then
    echo "$(git branch --show-current) already contains $incoming ($(git rev-parse --short "$incoming"))."
    return 0
  fi
  base="$(git merge-base HEAD "$incoming")"
  merge_rc=0
  git merge --no-ff --no-commit --no-edit "$incoming" || merge_rc=$?
  merge_head="$(git rev-parse --git-path MERGE_HEAD)"
  [[ -f "$merge_head" ]] || die "merge of $incoming failed (exit $merge_rc) and did not start"

  for file in "${IDENTITY[@]}"; do
    if keep_ours "$file" "$base" "$incoming" "$mode"; then
      git checkout ORIG_HEAD -- "$file"
      git add -- "$file"
    fi
  done

  others="$(git diff --name-only --diff-filter=U || true)"
  current="$(git branch --show-current)"
  if [[ -n "$others" ]]; then
    echo "Merge stopped on $current. Competition files stay this branch's copies."
    echo "Resolve these paths, git add them, then git commit:"
    printf '%s\n' "$others"
    exit 1
  fi

  if git diff --cached --quiet && git diff --quiet; then
    git merge --abort
    echo "No shared changes to commit on $current. Competition files left as they were."
    return 0
  fi

  git commit --no-edit
  echo "Merged $incoming into $current ($(git rev-parse --short HEAD))."
}

cmd_status() {
  local current counts behind ahead ident branch tip
  current="$(git branch --show-current || true)"
  echo "workshop: $WORK ($(git rev-parse --short "$WORK" 2>/dev/null || echo missing))"
  echo "checked out: ${current:-detached}"
  if [[ -n "$(git status --porcelain)" ]]; then
    echo "working tree: dirty"
  fi
  echo
  echo "ahead = commits on the branch that work lacks. behind = commits on work the branch lacks."
  printf '%-16s %-8s %-8s %-10s %s\n' BRANCH AHEAD BEHIND IDENTITY TIP
  while IFS= read -r branch; do
    [[ -n "$branch" ]] || continue
    counts="$(git rev-list --left-right --count "$WORK...$branch")"
    behind="${counts%% *}"
    ahead="${counts##* }"
    if git diff --quiet "$WORK" "$branch" -- "${IDENTITY[@]}"; then
      ident="same"
    else
      ident="differs"
    fi
    tip="$(git rev-parse --short "$branch")"
    printf '%-16s %-8s %-8s %-10s %s\n' "$branch" "$ahead" "$behind" "$ident" "$tip"
  done < <(git for-each-ref --format='%(refname:short)' 'refs/heads/ft-*' | sort)
}

cmd_new() {
  local name
  name="$(branch_name "${1:-}")"
  require_clean
  require_local_branch "$WORK"
  if git show-ref --verify --quiet "refs/heads/$name"; then
    die "$name already exists"
  fi
  git switch "$WORK"
  git switch -c "$name"
  echo "Created $name from $WORK at $(git rev-parse --short HEAD)."
  echo "Edit competition/submission.yaml and competition/SUBMISSION.md, commit, then:"
  echo "  git push -u origin $name"
}

cmd_sync() {
  local name
  name="$(branch_name "${1:-}")"
  require_clean
  require_local_branch "$WORK"
  require_local_branch "$name"
  git switch "$name"
  merge_keeping_identity "$WORK" both
  echo "Push when you want the App to record it: git push origin $name"
}

cmd_land() {
  local name
  name="$(branch_name "${1:-}")"
  require_clean
  require_local_branch "$WORK"
  require_local_branch "$name"
  git switch "$WORK"
  merge_keeping_identity "$name" always
  echo "Push when you want the App to record it: git push origin $WORK"
  echo "Then sync the other track branches."
}

command="${1:-help}"
shift || true
case "$command" in
  help|-h|--help) usage ;;
  status) cmd_status ;;
  new) cmd_new "${1:-}" ;;
  sync) cmd_sync "${1:-}" ;;
  land) cmd_land "${1:-}" ;;
  *) die "unknown command: $command (try help)" ;;
esac
