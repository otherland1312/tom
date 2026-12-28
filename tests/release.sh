#!/bin/bash
# Checks, commit and push. With a new number in pyproject.toml it also sets the tag, and GitHub makes the release.
# Usage: tests/release.sh "What is new, in one line"
# Before a new version: the number in pyproject.toml, "uv lock", and its text at the top of CHANGELOG.md.
set -euo pipefail
cd "$(dirname "$0")/.."; tag=v$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml); words=.git/info/private-words      # one pattern a line, stays local
[ -n "${1:-}" ] || { sed -n 2,4p "$0"; exit 1; }
[ "$(git branch --show-current)" = main ] || { echo "not on main"; exit 1; }
[ -s "$words" ] || { echo "$words is missing"; exit 1; }
git fetch -q origin main --tags; git merge-base --is-ancestor origin/main HEAD || { echo "GitHub has newer changes: git pull first"; exit 1; }
tests/check.sh
git add -A
all=$(paste -sd'|' "$words")
# the address of the repository and of its pages may have the name of the account
if git grep --cached -nIiE "$all" | sed -E 's#(github\.com|github/v/release|raw\.githubusercontent\.com)/[a-z0-9]+/tom##g; s#https://[a-z0-9]+\.github\.io/tom/##g' | cut -c1-300 | grep -iE "$all"; then echo "PRIVATE WORDS, nothing was sent"; exit 1; fi
git diff --cached --quiet || git commit -qm "$1"
git push -q origin main
if ! git rev-parse -q --verify "refs/tags/$tag" > /dev/null; then git tag -a "$tag" -m "$1"; git push -q origin "$tag"; echo "$tag: GitHub tests it and makes the release"; fi
git log -1 --format='%h %an %s'; git status -sb | head -3
