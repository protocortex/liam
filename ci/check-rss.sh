#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Fails when an rss_eval line in a cargo test log is above its stored ceiling,
# and when the log holds no such line. Always prints what it measured, which is
# how a new ceiling is taken: the highest of three runs plus 10 percent.
#
# usage: check-rss.sh PLATFORM SIZE LOG [IDLE_CEILING PEAK_CEILING]
# Ceilings are read from [rss_idle_bytes.PLATFORM] and
# [rss_peak_bytes.PLATFORM] (key size_SIZE) in ci/eval-ceilings.toml. The two
# optional arguments override them so a self-test can inject a low value.
set -euo pipefail

platform="$1"
size="$2"
log="$3"
ceilings="${CEILINGS_FILE:-ci/eval-ceilings.toml}"

ceiling() {
  awk -v section="[$1.$platform]" -v key="size_$size" '
    /^\[/ { in_section = ($0 == section); next }
    in_section && $1 == key && $2 == "=" { print $3; exit }
  ' "$ceilings"
}

idle_ceiling="${4:-$(ceiling rss_idle_bytes)}"
peak_ceiling="${5:-$(ceiling rss_peak_bytes)}"
if [ -z "$idle_ceiling" ] || [ -z "$peak_ceiling" ]; then
  echo "no RSS ceiling for $platform size_$size in $ceilings" >&2
  exit 2
fi

lines="$(grep "^rss_eval size=$size " "$log" || true)"
if [ -z "$lines" ]; then
  echo "$platform size_$size: the log holds no rss_eval line" >&2
  exit 1
fi

status=0
while IFS= read -r line; do
  idle="$(printf '%s\n' "$line" | sed -n 's/.* idle_bytes=\([0-9]*\).*/\1/p')"
  peak="$(printf '%s\n' "$line" | sed -n 's/.* peak_bytes=\([0-9]*\).*/\1/p')"
  echo "$platform size_$size: idle $idle (ceiling $idle_ceiling), peak $peak (ceiling $peak_ceiling)"
  if [ "$idle" -gt "$idle_ceiling" ] || [ "$peak" -gt "$peak_ceiling" ]; then
    echo "$platform size_$size: RSS is above its ceiling" >&2
    status=1
  fi
done <<< "$lines"
exit "$status"
