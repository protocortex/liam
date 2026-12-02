#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Fail when an `#[ignore]`d test is not named in a workflow that runs it.
#
# Usage: check-ignored-tests-wired.sh
#
# An ignored test only runs when something asks for it, so a new one that no
# workflow names would pass every check and never run. This lists every ignored
# test in the workspace and requires its full name in model-tests.yml,
# log-soak.yml or release.yml. Run it from the repository root, after the
# workspace is built, so the listing does not compile anything new.

set -euo pipefail

if [ -n "${WORKFLOWS_OVERRIDE:-}" ]; then
  read -r -a WORKFLOWS <<< "$WORKFLOWS_OVERRIDE"
else
  WORKFLOWS=(
    .github/workflows/model-tests.yml
    .github/workflows/log-soak.yml
    .github/workflows/release.yml
  )
fi

# IGNORED_TEST_LISTING and WORKFLOWS_OVERRIDE let the self-check run without cargo.
listing="${IGNORED_TEST_LISTING:-$(cargo test --workspace -- --ignored --list)}"
names="$(printf '%s\n' "$listing" | sed -n 's/^\(.*\): test$/\1/p' | sort -u)"

if [ -z "$names" ]; then
  echo "no ignored tests were listed; the listing itself is broken" >&2
  exit 1
fi

# Whole names only: a workflow token is a run of word characters and `::`, so
# `scale_probe` does not satisfy `scale_probe_100k`.
wired="$(grep -ohE '[A-Za-z0-9_]+(::[A-Za-z0-9_]+)*' "${WORKFLOWS[@]}" | sort -u)"

missing=0
while IFS= read -r name; do
  if ! printf '%s\n' "$wired" | grep -Fxq -- "$name"; then
    echo "ignored test not run by any workflow: $name" >&2
    missing=1
  fi
done <<< "$names"

if [ "$missing" -ne 0 ]; then
  echo "Add each name to .github/workflows/model-tests.yml and raise its expected count." >&2
  exit 1
fi
echo "all $(printf '%s\n' "$names" | wc -l | tr -d ' ') ignored tests are wired into a workflow"
