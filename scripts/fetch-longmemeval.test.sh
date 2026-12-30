#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Self-check for fetch-longmemeval.sh. It uses `file://` sources only, so it
# needs no network.

set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
script="$here/fetch-longmemeval.sh"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/lft.XXXXXX")"
failures=0
trap 'rm -rf "$tmp"' EXIT

# The SHA-256 of the three bytes "abc".
abc_sha=ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad
wrong_sha=0000000000000000000000000000000000000000000000000000000000000000
dataset=longmemeval_s_cleaned.json

fail() {
  echo "FAIL: $*" >&2
  failures=$((failures + 1))
}

# Prints the exit code of the script run against `source` and `sha`, with the
# target folder `$1`.
fetch() {
  local target=$1 source=$2 sha=$3 code=0
  LIAM_LONGMEMEVAL_URL="file://$source" LIAM_LONGMEMEVAL_SHA256="$sha" \
    "$script" "$target" >"$tmp/out.log" 2>&1 || code=$?
  echo "$code"
}

# A new source file and an empty target folder, as `source` and `target`.
fresh() {
  rm -rf "$tmp/case"
  mkdir -p "$tmp/case/target"
  source="$tmp/case/source.json"
  target="$tmp/case/target"
  printf abc >"$source"
}

fresh
code="$(fetch "$target" "$source" "$abc_sha")"
if [ "$code" != 0 ]; then
  fail "a good source should install, exit code was $code"
elif [ "$(cat "$target/$dataset")" != abc ]; then
  fail "the installed file does not hold the source content"
elif [ "$(ls -A "$target")" != "$dataset" ]; then
  fail "the target folder holds more than the dataset: $(ls -A "$target")"
fi

fresh
code="$(fetch "$target" "$source" "$wrong_sha")"
if [ "$code" != 1 ]; then
  fail "a wrong hash should exit 1, exit code was $code"
elif [ -n "$(ls -A "$target")" ]; then
  fail "a wrong hash left files behind: $(ls -A "$target")"
fi

fresh
fetch "$target" "$source" "$abc_sha" >/dev/null
rm "$source"
code="$(fetch "$target" "$source" "$abc_sha")"
if [ "$code" != 0 ]; then
  fail "a present valid file should not need the source, exit code was $code"
elif [ "$(cat "$target/$dataset")" != abc ]; then
  fail "the second run changed the file"
fi

fresh
printf corrupt >"$target/$dataset"
code="$(fetch "$target" "$source" "$abc_sha")"
if [ "$code" != 0 ]; then
  fail "a corrupt file should be fetched again, exit code was $code"
elif [ "$(cat "$target/$dataset")" != abc ]; then
  fail "the corrupt file was not replaced"
fi

fresh
rm "$source"
code="$(fetch "$target" "$source" "$abc_sha")"
if [ "$code" != 1 ]; then
  fail "a missing source should exit 1, exit code was $code"
elif [ -n "$(ls -A "$target")" ]; then
  fail "a failed download left files behind: $(ls -A "$target")"
fi

fresh
code=0
"$script" >/dev/null 2>&1 || code=$?
if [ "$code" != 2 ]; then
  fail "no target folder should exit 2, exit code was $code"
fi

# The content is data: a source that is an executable script must not run.
fresh
printf '#!/bin/sh\ntouch "%s"\n' "$tmp/ran" >"$source"
chmod +x "$source"
sha="$(shasum -a 256 "$source" 2>/dev/null || sha256sum "$source")"
fetch "$target" "$source" "${sha%% *}" >/dev/null
if [ -e "$tmp/ran" ]; then
  fail "the fetched content was executed"
fi

if [ "$failures" -ne 0 ]; then
  echo "$failures check(s) failed" >&2
  exit 1
fi
echo "fetch-longmemeval self-check passed"
