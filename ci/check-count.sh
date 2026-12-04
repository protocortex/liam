#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Fails unless a cargo test log reports exactly the expected number of passed
# tests. `cargo test` exits 0 when a filter matches fewer tests than named, so
# the count is the only proof every named test ran.
#
# usage: check-count.sh PLATFORM KEY LOG [EXPECTED]
# The expected count is read from [expected_passed.PLATFORM] in
# ci/eval-ceilings.toml. EXPECTED overrides it so a self-test can inject a
# wrong value.
set -euo pipefail

platform="$1"
key="$2"
log="$3"
ceilings="${CEILINGS_FILE:-ci/eval-ceilings.toml}"

expected="${4:-$(awk -v section="[expected_passed.$platform]" -v key="$key" '
  /^\[/ { in_section = ($0 == section); next }
  in_section && $1 == key && $2 == "=" { print $3; exit }
' "$ceilings")}"
if [ -z "$expected" ]; then
  echo "no expected count for $platform.$key in $ceilings" >&2
  exit 2
fi

actual="$(sed -n 's/.* \([0-9][0-9]*\) passed.*/\1/p' "$log" | tail -n 1)"
if [ "$actual" != "$expected" ]; then
  echo "$platform.$key: expected $expected passed, got ${actual:-none}" >&2
  exit 1
fi
echo "$platform.$key: $actual passed, as expected"
