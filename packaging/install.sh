#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
#
# Installs LIAM from an unpacked netinstall tarball.
#
#   tar -xzf liam-vX.Y.Z-aarch64-apple-darwin-netinstall.tar.gz -C liam
#   cd liam && ./install.sh
#
# The binaries are copied first, then `liam setup` does the rest: it creates
# ~/.liam, the config and the master key, fetches the embedding model, installs
# and starts the launchd job, and records the install receipt. Setup fetches the
# model before it installs the job, because a daemon whose weights are missing
# does not fail visibly: launchd retries it, and a client that connects just
# waits. Failing during an install the user is watching is the only version of
# that failure anyone can act on.
#
# Options:
#   --prefix DIR    where the binaries go (default ~/.local/bin)
#   --skip-models   install everything but do not download weights
set -eu

PREFIX="${HOME}/.local/bin"
SKIP_MODELS=0

while [ $# -gt 0 ]; do
    case "$1" in
        --prefix)
            # Rejecting a leading dash matters more than the arity check: with
            # only the count tested, `--prefix --skip-models` consumes both
            # tokens, sets PREFIX to "--skip-models", and then downloads the
            # weights the user just asked to skip.
            case "${2-}" in
                ''|-*) echo "install.sh: --prefix needs a directory" >&2; exit 2 ;;
            esac
            PREFIX="$2"
            shift 2
            ;;
        --skip-models) SKIP_MODELS=1; shift ;;
        -h|--help)
            # Prints the header block above: skip the shebang and the SPDX
            # line, strip the comment marker, stop at the first line of real
            # code. A hardcoded line range would silently start printing `set
            # -eu` the first time someone added a sentence up there.
            awk 'NR>2 && /^#/ { sub(/^# ?/, ""); print; next } NR>2 { exit }' "$0"
            exit 0
            ;;
        *)
            echo "install.sh: unknown option $1" >&2
            exit 2
            ;;
    esac
done

# A relative prefix has to become absolute HERE, before it reaches the install
# receipt and the launchd job. `liam setup` records the binary folder it is
# given, and a relative one would resolve against whatever directory later runs
# start in, so `--prefix bin` would be remembered as a folder that does not
# exist from anywhere else.
case "$PREFIX" in
    /*) ;;
    *)  PREFIX="$(pwd)/${PREFIX}" ;;
esac

SRC="$(cd "$(dirname "$0")" && pwd)"

# v1 ships one target. Refusing here beats letting the user discover it from
# a "bad CPU type in executable" three steps later.
#
# LIAM_PLATFORM_OVERRIDE (for example "Darwin/arm64") replaces the detected
# platform. It exists so tests can exercise this script on other hosts.
PLATFORM="${LIAM_PLATFORM_OVERRIDE:-$(uname -s)/$(uname -m)}"
case "$PLATFORM" in
    Darwin/arm64) ;;
    *)
        echo "install.sh: this build is macOS on Apple Silicon only, found ${PLATFORM}" >&2
        exit 1
        ;;
esac

for binary in liamd liam; do
    [ -f "${SRC}/${binary}" ] || {
        echo "install.sh: ${binary} is missing from ${SRC}; is this the unpacked tarball?" >&2
        exit 1
    }
done

mkdir -p "$PREFIX"

# Printed resolved rather than as typed, so a relative --prefix shows where it
# actually landed.
echo "installing liamd and liam into ${PREFIX}"
for binary in liamd liam; do
    install -m 0755 "${SRC}/${binary}" "${PREFIX}/${binary}"
    # A tarball downloaded through a browser carries com.apple.quarantine, and
    # Archive Utility propagates it to what it extracts, so an unsigned binary
    # gets killed on first run with a dialog that says nothing useful. curl
    # sets no such attribute, so this is a no-op for most people; `|| true`
    # because `xattr -d` fails when the attribute was never there.
    xattr -d com.apple.quarantine "${PREFIX}/${binary}" 2>/dev/null || true
done

# Setup keeps an existing config and key, and is safe to run on top of an
# earlier install.
if [ "$SKIP_MODELS" -eq 1 ]; then
    echo "skipping the model download"
    "${PREFIX}/liam" setup --receipt script --bin-dir "$PREFIX" --no-model
else
    echo "setting up; the first run downloads the embedding model and loads it to verify it"
    "${PREFIX}/liam" setup --receipt script --bin-dir "$PREFIX"
fi

echo
echo "done. The daemon starts on demand, on the first client connection."
echo
echo "Point an MCP client at it with:  ${PREFIX}/liamd proxy"
