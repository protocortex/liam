#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Fails when a measured value in a cargo test log is above its stored ceiling.
# A test prints `eval-measure NAME VALUE`; the last such line for NAME is read.
#
# usage: check-ceiling.sh PLATFORM NAME LOG [CEILING]
# The ceiling is read from [ceilings.PLATFORM] in ci/eval-ceilings.toml.
# CEILING overrides it so a self-test can inject a ceiling below the measured
# value. A missing measurement or ceiling fails too, so a test that never ran
# cannot pass.
set -euo pipefail

platform="$1"
name="$2"
log="$3"
ceilings="${CEILINGS_FILE:-ci/eval-ceilings.toml}"

ceiling="${4:-$(awk -v section="[ceilings.$platform]" -v key="$name" '
  /^\[/ { in_section = ($0 == section); next }
  in_section && $1 == key && $2 == "=" { print $3; exit }
' "$ceilings")}"
if [ -z "$ceiling" ]; then
  echo "no ceiling for $platform.$name in $ceilings" >&2
  exit 2
fi

# The line may follow the test name that cargo prints, so match from the marker.
measured="$(sed -n "s/.*eval-measure $name \([0-9.][0-9.]*\).*/\1/p" "$log" | tail -n 1)"
if [ -z "$measured" ]; then
  echo "$platform.$name: no eval-measure line in $log" >&2
  exit 2
fi

if awk -v m="$measured" -v c="$ceiling" 'BEGIN { exit !(m > c) }'; then
  echo "$platform.$name: measured $measured s is above the ceiling $ceiling s" >&2
  exit 1
fi
echo "$platform.$name: measured $measured s, ceiling $ceiling s"
