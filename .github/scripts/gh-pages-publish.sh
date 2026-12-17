#!/usr/bin/env bash
# Apply a change to the gh-pages branch and push it, retrying on push races.
#
# Usage: gh-pages-publish.sh <worktree-dir> <commit-message> <command> [args...]
#
# Each attempt resets <worktree-dir> to a fresh origin/gh-pages, runs <command>
# inside it, commits every resulting change and pushes. If the push is rejected
# (another workflow pushed to gh-pages first), the whole attempt is redone on top
# of the new tip, so the change is re-applied rather than rebased.
#
# <command> exit codes:
#   0   apply the changes it made
#   78  skip: nothing is published and the script exits 0
#   any other value aborts the script with that code
#
# Environment:
#   GH_PAGES_PUSH_ATTEMPTS  number of attempts before giving up (default 5)
set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "usage: $0 <worktree-dir> <commit-message> <command> [args...]" >&2
  exit 2
fi

dir=$1
message=$2
shift 2
attempts=${GH_PAGES_PUSH_ATTEMPTS:-5}

for ((attempt = 1; attempt <= attempts; attempt++)); do
  git fetch --quiet origin gh-pages
  if [ -d "${dir}" ]; then
    git -C "${dir}" checkout --quiet --detach origin/gh-pages
    git -C "${dir}" reset --quiet --hard origin/gh-pages
    git -C "${dir}" clean --quiet -fdx
  else
    git worktree add --quiet --detach "${dir}" origin/gh-pages
  fi

  status=0
  (cd "${dir}" && "$@") || status=$?
  if [ "${status}" -eq 78 ]; then
    echo "Skipped: nothing published to gh-pages"
    exit 0
  fi
  if [ "${status}" -ne 0 ]; then
    exit "${status}"
  fi

  git -C "${dir}" add -A
  if git -C "${dir}" diff --cached --quiet; then
    echo "No gh-pages changes to publish"
    exit 0
  fi
  git -C "${dir}" \
    -c user.name="github-actions[bot]" \
    -c user.email="41898282+github-actions[bot]@users.noreply.github.com" \
    commit --quiet -m "${message}"

  if git -C "${dir}" push origin HEAD:gh-pages; then
    exit 0
  fi
  echo "Push to gh-pages rejected (attempt ${attempt}/${attempts}); retrying" >&2
  sleep $((attempt * 5))
done

echo "Giving up after ${attempts} attempts to push to gh-pages" >&2
exit 1
