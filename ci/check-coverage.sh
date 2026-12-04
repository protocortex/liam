#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Fails when the line coverage on the TOTAL row of a `cargo llvm-cov
# --summary-only` report is below a floor. The report shows the percentage to
# two decimals, and that shown value is the one compared.
#
# usage: check-coverage.sh FLOOR REPORT
# A report with no TOTAL row fails too, so a run that never measured cannot pass.
set -euo pipefail

floor="$1"
report="$2"

# The TOTAL row's columns are regions (3), functions (3), lines (3), then
# branches. The line cover is the tenth field.
measured="$(awk '$1 == "TOTAL" { sub(/%$/, "", $10); print $10 }' "$report" | tail -n 1)"
if [ -z "$measured" ]; then
  echo "no TOTAL row with a line coverage in $report" >&2
  exit 2
fi

if awk -v m="$measured" -v f="$floor" 'BEGIN { exit !(m < f) }'; then
  echo "line coverage $measured% is below the floor $floor%" >&2
  exit 1
fi
echo "line coverage $measured%, floor $floor%"
