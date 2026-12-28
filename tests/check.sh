#!/bin/bash
# All checks, without a GPU, a model or a download: a few seconds. Usage: tests/check.sh
cd "$(dirname "$0")/.." || exit 1; bad=0; log=$(mktemp); trap 'rm -f "$log"' EXIT
say() { if "${@:2}" > "$log" 2>&1; then echo "ok    $1"; else echo "WRONG $1"; cat "$log"; bad=1; fi; }
scripts() { for f in tests/*.sh; do bash -n "$f" || return 1; done; }
version() {      # the same number in pyproject.toml, uv.lock and at the top of the list of changes
  v=$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml)
  grep -m1 '^## ' CHANGELOG.md | grep -q "^## $v, " || { echo "CHANGELOG.md does not start with $v"; return 1; }
  grep -A1 '^name = "tom"' uv.lock | grep -q "\"$v\"" || { echo "uv.lock is old: run uv lock"; return 1; }
}
say "Python: names and syntax" uvx -q ruff@0.17.8 check .
say "shell scripts" scripts
say "version and list of changes" version
say "scoring, data, links and published numbers" python3 -m unittest discover -s tests -v
exit $bad
