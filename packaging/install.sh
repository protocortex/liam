#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
#
# Installs LIAM on macOS (Apple Silicon) from a GitHub release:
#
#   curl -fsSL https://github.com/protocortex/liam/releases/latest/download/install.sh | sh
#
# The whole script lives in main(), called on the last line, so a download cut
# short runs nothing. It downloads the release tarball and SHA256SUMS, checks
# the tarball against its line in SHA256SUMS, copies liam and liamd into the
# install directory, then runs `liam setup`, which creates ~/.liam, the config
# and the master key, installs and starts the launchd job, and records the
# install receipt. The embedding model is fetched only with --with-model.
#
# Options:
#   --prefix DIR    where the binaries go (default ~/.local/bin)
#   --with-model    download the embedding model and use it for recall
#   --skip-models   never download weights, even for a config that uses them
#   -h, --help      show this text
#
# Environment:
#   LIAM_VERSION      release to install, with or without the leading v
#                     (default: the latest release)
#   LIAM_INSTALL_DIR  where the binaries go; --prefix overrides it
#   LIAM_BASE_URL     where releases are fetched from (default
#                     https://github.com)
set -eu

REPO_PATH="protocortex/liam/releases"
# v0.1.x has no `liam setup`, which this script runs.
MIN_VERSION="0.2.0"
TMP=""
CURL_SECURITY=""

usage() {
    cat <<'EOF'
Usage: install.sh [--prefix DIR] [--with-model | --skip-models]

Installs LIAM (macOS, Apple Silicon) from a GitHub release.

Options:
  --prefix DIR    where the binaries go (default ~/.local/bin)
  --with-model    download the embedding model and use it for recall
  --skip-models   never download weights, even for a config that uses them
  -h, --help      show this text

Environment:
  LIAM_VERSION      release to install, with or without the leading v
                    (default: the latest release)
  LIAM_INSTALL_DIR  where the binaries go; --prefix overrides it
  LIAM_BASE_URL     where releases are fetched from (default https://github.com)
EOF
}

die() {
    echo "install.sh: $*" >&2
    exit 1
}

cleanup() {
    if [ -n "$TMP" ]; then
        rm -rf "$TMP"
    fi
}

check_platform() {
    system="$(uname -s)"
    machine="$(uname -m)"
    if [ "$system" != "Darwin" ] || [ "$machine" != "arm64" ]; then
        die "this build is macOS on Apple Silicon only, found ${system}/${machine}"
    fi
}

# A Homebrew install owns its files; overwriting them from here would leave
# brew's records pointing at binaries it no longer controls.
refuse_homebrew_install() {
    if command -v brew >/dev/null 2>&1 && brew list liam >/dev/null 2>&1; then
        {
            echo "install.sh: Homebrew manages this liam install, so this script will not touch it."
            echo "  to update it:     brew upgrade liam"
            echo "  to switch to this script:  brew uninstall liam, then run this script again"
        } >&2
        exit 1
    fi
}

# Fails when the requested version, with or without the v, is below MIN_VERSION.
require_supported_version() {
    requested="${1#v}"
    lowest="$(printf '%s\n%s\n' "$MIN_VERSION" "$requested" | sort -t. -k1,1n -k2,2n -k3,3n | head -n 1)"
    if [ "$lowest" != "$MIN_VERSION" ]; then
        die "LIAM_VERSION ${requested} is older than ${MIN_VERSION}, the first release with liam setup; install ${MIN_VERSION} or newer"
    fi
}

# Runs curl, limited to https when the base URL is https. A local http base
# URL, as the tests use, is left alone.
fetch() {
    # shellcheck disable=SC2086
    curl -q $CURL_SECURITY "$@"
}

# Prints the tag (with the v) from the redirect GitHub answers
# /releases/latest with. The redirect avoids the API's rate limit and needs no
# JSON parser.
# curl -q skips ~/.curlrc, where a `location` setting would follow the redirect.
latest_tag() {
    fetch -fsSI "${BASE_URL}/${REPO_PATH}/latest" >"${TMP}/headers" ||
        die "could not look up the latest release at ${BASE_URL}"
    location="$(awk 'tolower($1) == "location:" { print $2 }' "${TMP}/headers" | tr -d '\r')"
    case "$location" in
        */tag/v[0-9]*) echo "${location##*/}" ;;
        *) die "the latest release lookup did not name a version (got '${location}')" ;;
    esac
}

# Checks the tarball against its own line of SHA256SUMS; other assets' lines
# are not ours to fail on.
verify_checksum() {
    asset="$1"
    awk -v a="$asset" '$2 == a || $2 == "*" a { print }' SHA256SUMS >expected.sum
    [ -s expected.sum ] || die "SHA256SUMS has no checksum for ${asset}"
    shasum -a 256 -c expected.sum >/dev/null 2>&1 ||
        die "checksum mismatch for ${asset}; nothing was installed"
}

install_binaries() {
    unpacked="$1"
    dir="$2"
    for binary in liam liamd; do
        [ -f "${unpacked}/${binary}" ] || die "${binary} is missing from the release tarball"
    done
    mkdir -p "$dir"
    for binary in liamd liam; do
        install -m 0755 "${unpacked}/${binary}" "${dir}/${binary}"
    done
}

warn_if_off_path() {
    case ":${PATH}:" in
        *":$1:"*) ;;
        *)
            {
                echo
                echo "install.sh: $1 is not on your PATH. Add it with:"
                echo "  export PATH=\"$1:\$PATH\""
            } >&2
            ;;
    esac
}

main() {
    install_dir="${LIAM_INSTALL_DIR:-${HOME}/.local/bin}"
    skip_models=0
    with_model=0

    while [ $# -gt 0 ]; do
        case "$1" in
            --prefix)
                # A leading dash is rejected, not only a missing value: with
                # just the count tested, `--prefix --skip-models` would consume
                # both tokens and download the weights the user asked to skip.
                case "${2-}" in
                    '' | -*)
                        echo "install.sh: --prefix needs a directory" >&2
                        exit 2
                        ;;
                esac
                install_dir="$2"
                shift 2
                ;;
            --skip-models)
                skip_models=1
                shift
                ;;
            --with-model)
                with_model=1
                shift
                ;;
            -h | --help)
                usage
                exit 0
                ;;
            *)
                echo "install.sh: unknown option $1" >&2
                exit 2
                ;;
        esac
    done

    if [ "$skip_models" -eq 1 ] && [ "$with_model" -eq 1 ]; then
        echo "install.sh: --with-model and --skip-models cannot be used together" >&2
        exit 2
    fi

    # Setup records the binary folder it is given; a relative one would resolve
    # against whatever directory later runs start in.
    case "$install_dir" in
        /*) ;;
        *) install_dir="$(pwd)/${install_dir}" ;;
    esac

    BASE_URL="${LIAM_BASE_URL:-https://github.com}"
    case "$BASE_URL" in
        https://*) CURL_SECURITY="--proto =https --proto-redir =https" ;;
    esac

    check_platform
    refuse_homebrew_install

    TMP="$(mktemp -d)"
    trap cleanup EXIT
    trap 'exit 1' INT TERM HUP

    if [ -n "${LIAM_VERSION:-}" ]; then
        require_supported_version "$LIAM_VERSION"
        tag="v${LIAM_VERSION#v}"
    else
        tag="$(latest_tag)"
    fi
    asset="liam-${tag}-aarch64-apple-darwin-netinstall.tar.gz"
    download_url="${BASE_URL}/${REPO_PATH}/download/${tag}"

    echo "installing liam ${tag} into ${install_dir}"
    cd "$TMP"
    fetch -fsSL -o "$asset" "${download_url}/${asset}" ||
        die "could not download ${asset} from ${download_url}"
    fetch -fsSL -o SHA256SUMS "${download_url}/SHA256SUMS" ||
        die "could not download SHA256SUMS from ${download_url}"
    verify_checksum "$asset"

    mkdir unpacked
    tar -xzf "$asset" -C unpacked || die "could not unpack ${asset}"
    install_binaries "${TMP}/unpacked" "$install_dir"

    # Setup keeps an existing config and key, and is safe to run on top of an
    # earlier install.
    if [ "$skip_models" -eq 1 ]; then
        echo "skipping the model download"
        "${install_dir}/liam" setup --receipt script --bin-dir "$install_dir" --no-model
    elif [ "$with_model" -eq 1 ]; then
        echo "setting up; this downloads the embedding model and loads it to verify it"
        "${install_dir}/liam" setup --receipt script --bin-dir "$install_dir" --with-model
    else
        "${install_dir}/liam" setup --receipt script --bin-dir "$install_dir"
    fi

    warn_if_off_path "$install_dir"
    echo
    echo "done. The daemon starts on demand, on the first client connection."
    echo
    echo "Point an MCP client at it with:  ${install_dir}/liamd proxy"
}

main "$@"
