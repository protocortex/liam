#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Download the published netinstall archive again and check it the way a user
# and the Homebrew tap read it. Run after the release job, on any OS with curl,
# tar and sha256sum or shasum.
#
# Usage: verify-release.sh <vX.Y.Z>
#
# It fails unless all of these hold:
#   - SHA256SUMS has exactly one line for the archive, with a 64 digit checksum
#   - the downloaded archive matches that checksum
#   - the per-archive .sha256 file names the same checksum
#   - SHA256SUMS has exactly one line for install.sh, and the published
#     install.sh matches it
#   - the archive holds the files install.sh expects
#
# No build attestation is checked, because the release workflow does not
# produce one.
#
# DOWNLOAD_BASE reads the files from another place, such as a file:// folder in
# a local test.
set -euo pipefail

tag="${1:-}"
if [[ ! "$tag" =~ ^v[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.]+)?$ ]]; then
  echo "usage: verify-release.sh <vX.Y.Z>" >&2
  exit 2
fi
asset="liam-${tag}-aarch64-apple-darwin-netinstall.tar.gz"
base="${DOWNLOAD_BASE:-https://github.com/protocortex/liam/releases/download/${tag}}"

fail() { echo "::error::$*" >&2; exit 1; }
sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }

dir="$(mktemp -d)"
trap 'rm -rf "$dir"' EXIT
for f in "$asset" SHA256SUMS "${asset}.sha256" install.sh; do
  curl -fsSL --retry 3 --retry-delay 5 -o "${dir}/${f}" "${base}/${f}" || fail "could not download ${f} of ${tag}"
done

lines="$(awk -v f="$asset" '{ n = $2; sub(/^\*/, "", n) } n == f { print $1 }' "${dir}/SHA256SUMS")"
[[ "$(wc -l <<<"$lines")" -eq 1 && "$lines" =~ ^[0-9a-f]{64}$ ]] \
  || fail "SHA256SUMS of ${tag} needs exactly one 64 digit line for ${asset}"

script_lines="$(awk '{ n = $2; sub(/^\*/, "", n) } n == "install.sh" { print $1 }' "${dir}/SHA256SUMS")"
[[ "$(wc -l <<<"$script_lines")" -eq 1 && "$script_lines" =~ ^[0-9a-f]{64}$ ]] \
  || fail "SHA256SUMS of ${tag} needs exactly one 64 digit line for install.sh"
script_actual="$(sha256 "${dir}/install.sh")"
[[ "$script_actual" = "$script_lines" ]] || fail "install.sh hashes to ${script_actual}, but SHA256SUMS says ${script_lines}"

actual="$(sha256 "${dir}/${asset}")"
[[ "$actual" = "$lines" ]] || fail "${asset} hashes to ${actual}, but SHA256SUMS says ${lines}"

other="$(cut -d' ' -f1 <"${dir}/${asset}.sha256")"
[[ "$other" = "$lines" ]] || fail "${asset}.sha256 says ${other}, but SHA256SUMS says ${lines}"

listing="$(tar -tzf "${dir}/${asset}")"
entries=(./liamd ./liam ./install.sh)
# Releases cut before the docs shipped have no docs folder to check.
PRE_DOCS_TAGS=" v0.1.0 v0.1.1 "
if [[ "$PRE_DOCS_TAGS" != *" ${tag} "* ]]; then
  entries+=(./docs/README.md ./docs/getting-started/install.md
    ./docs/reference/configuration.md ./docs/concepts/event-log.md ./docs/development/workspace.md)
fi
for entry in "${entries[@]}"; do
  grep -Fxq "$entry" <<<"$listing" || fail "${asset} is missing ${entry}"
done
echo "${asset}: checksum ${actual} matches SHA256SUMS and ${asset}.sha256, install.sh matches SHA256SUMS, and the archive is complete."
