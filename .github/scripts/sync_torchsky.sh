#!/usr/bin/env bash
# Merge torchsky main into the sync branch of torchsky-lab (see LAB.md).
#
# Run by .github/workflows/sync-torchsky.yml from a checkout of lab main, with
# torchsky main fetched to refs/remotes/torchsky/$UPSTREAM_BRANCH. It pushes
# only $SYNC_BRANCH, never main, and never discards commits of that branch
# that are not already in lab main or torchsky main.
#
# Outputs (to $GITHUB_OUTPUT): upstream, main, conflicts, open_pr, run_ci.
set -euo pipefail

remote=${SYNC_REMOTE:-origin}
branch=${SYNC_BRANCH:-sync/torchsky}
upstream_ref="refs/remotes/torchsky/${UPSTREAM_BRANCH:-main}"
out=${GITHUB_OUTPUT:-/dev/null}
summary=${GITHUB_STEP_SUMMARY:-/dev/null}
git_as_bot=(git -c user.name="github-actions[bot]"
  -c user.email="41898283+github-actions[bot]@users.noreply.github.com")

ancestor() { git merge-base --is-ancestor "$1" "$2"; }

finish() {
  {
    echo "upstream=$up"
    echo "main=$main"
    echo "conflicts=$1"
    echo "open_pr=$2"
    echo "run_ci=$3"
  } >> "$out"
}

up=$(git rev-parse "$upstream_ref")
main=$(git rev-parse HEAD)

if ancestor "$up" "$main"; then
  echo "Lab main contains torchsky main ${up:0:10}: nothing to sync." | tee -a "$summary"
  finish "" false false
  exit 0
fi

old=""
if git ls-remote --exit-code --heads "$remote" "$branch" > /dev/null; then
  git fetch --no-tags "$remote" "+refs/heads/$branch:refs/remotes/$remote/$branch"
  old=$(git rev-parse "refs/remotes/$remote/$branch")
fi

if [ -n "$old" ] && ancestor "$up" "$old"; then
  echo "$branch already holds torchsky main ${up:0:10}; its pull request is pending." | tee -a "$summary"
  finish "" true false
  exit 0
fi

if [ -n "$old" ] && ! ancestor "$old" "$main" && ! ancestor "$old" "$up"; then
  # The branch holds a merge not yet in main, or a resolution pushed by hand:
  # build on it.
  git checkout -q --detach "$old"
  if ! "${git_as_bot[@]}" merge --no-ff --no-edit \
      -m "Merge sfabbro/torchsky main (${up:0:10}) into torchsky-lab" "$up"; then
    files=$(git diff --name-only --diff-filter=U | tr '\n' ' ')
    git merge --abort
    echo "::error::torchsky main ${up:0:10} conflicts with $branch, which holds commits of its own ($files). Merge it into $branch by hand."
    exit 1
  fi
  git push "$remote" "HEAD:refs/heads/$branch"
  echo "Merged torchsky main ${up:0:10} into $branch." | tee -a "$summary"
  finish "" true true
  exit 0
fi

# No branch, or one whose commits are all in lab main or torchsky main:
# start again from lab main.
lease=()
if [ -n "$old" ]; then
  lease=(--force-with-lease="refs/heads/$branch:$old")
fi
conflicts=""
if "${git_as_bot[@]}" merge --no-ff --no-edit \
    -m "Merge sfabbro/torchsky main (${up:0:10}) into torchsky-lab" "$up"; then
  echo "Merged torchsky main ${up:0:10} into lab main on $branch." | tee -a "$summary"
else
  conflicts=$(git diff --name-only --diff-filter=U | tr '\n' ' ')
  conflicts=${conflicts% }
  git merge --abort
  git checkout -q --detach "$up"
  echo "torchsky main ${up:0:10} conflicts with lab main in: $conflicts. $branch holds torchsky main as it is." | tee -a "$summary"
fi
git push "${lease[@]}" "$remote" "HEAD:refs/heads/$branch"
if [ -n "$conflicts" ]; then
  finish "$conflicts" true false
else
  finish "" true true
fi
