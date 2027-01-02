#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Download the LongMemEval dataset into a folder and check its hash.
#
# Usage: fetch-longmemeval.sh <target-folder>
#
# The file is longmemeval_s_cleaned.json from the xiaowu0162/longmemeval-cleaned
# dataset on Hugging Face, pinned to one revision (MIT license, 277 MB). It
# lands in the folder only when its SHA-256 matches. A file already there with
# the right hash is kept and nothing is fetched. The content is only hashed,
# never run. LIAM_LONGMEMEVAL_URL and LIAM_LONGMEMEVAL_SHA256 replace the URL
# and the hash, so that the self-check can use a `file://` source.
#
# Exit codes: 0 the file is in place, 1 the download failed or its hash is
# wrong, 2 bad usage.

set -euo pipefail

readonly DEFAULT_URL="https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json"
readonly DEFAULT_SHA256="d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
readonly FILE_NAME="longmemeval_s_cleaned.json"
readonly RETRIES=3

url="${LIAM_LONGMEMEVAL_URL:-$DEFAULT_URL}"
expected="${LIAM_LONGMEMEVAL_SHA256:-$DEFAULT_SHA256}"

if [ "$#" -ne 1 ] || [ -z "$1" ]; then
  echo "usage: $0 <target-folder>" >&2
  exit 2
fi
target_dir="$1"
target="$target_dir/$FILE_NAME"

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d ' ' -f 1
  else
    shasum -a 256 "$1" | cut -d ' ' -f 1
  fi
}

if [ -f "$target" ] && [ "$(sha256_of "$target")" = "$expected" ]; then
  echo "$target is already present with the expected hash"
  exit 0
fi

mkdir -p "$target_dir"
# In the target folder so that the final move stays on one filesystem.
partial="$(mktemp "$target_dir/.$FILE_NAME.XXXXXX")"
trap 'rm -f "$partial"' EXIT

echo "fetching $url"
if ! curl --fail --silent --show-error --location \
  --proto '=https,file' --proto-redir '=https' \
  --retry "$RETRIES" --output "$partial" "$url"; then
  echo "could not download $url" >&2
  exit 1
fi

actual="$(sha256_of "$partial")"
if [ "$actual" != "$expected" ]; then
  echo "the downloaded file has sha256 $actual, expected $expected" >&2
  exit 1
fi

chmod 644 "$partial"
mv "$partial" "$target"
echo "installed $target"
