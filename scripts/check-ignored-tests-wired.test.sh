#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Self-check for check-ignored-tests-wired.sh: a workflow that names only a
# prefix of a test must not count as wiring the longer name.

set -euo pipefail

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
printf 'run: cargo test a::b::scale_probe --exact\n' > "$tmp/wf.yml"
script="$(dirname "$0")/check-ignored-tests-wired.sh"

if WORKFLOWS_OVERRIDE="$tmp/wf.yml" \
  IGNORED_TEST_LISTING=$'a::b::scale_probe_100k: test\n' bash "$script" 2>/dev/null; then
  echo "FAIL: a prefix of a test name counted as wired" >&2
  exit 1
fi
WORKFLOWS_OVERRIDE="$tmp/wf.yml" \
  IGNORED_TEST_LISTING=$'a::b::scale_probe: test\n' bash "$script" >/dev/null
echo "ok: whole names only"
