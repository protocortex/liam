#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# One command that measures the retrieval baseline and writes a TOML results file.
#
# Usage: scripts/baseline.sh [--quick] [--daemon-only] [--profile <name>] [--out <file>]
#
#   --quick        run only the deterministic gate test; skip every model step
#   --daemon-only  run only the liamd cold start and idle memory step
#   --profile <p>  daemon profile to measure: default, or adaptive (loads the
#                  model on use and unloads it when idle; sampled after the unload)
#   --out <file>   where to write the results (default target/baseline-results.toml)
#
# Environment:
#   LIAM_BIN               a liamd binary to use instead of building target/release/liamd
#   BASELINE_IDLE_SECONDS  how long to sample an idle liamd (default 60)
#   BASELINE_HOME          an existing directory to use as liamd's HOME; it is never deleted
#
# Everything runs in temporary directories. The real ~/.liam is never read or
# written, and the model is cached in a temporary directory, never ~/.liam/models.
# Run it from the repository root.

set -euo pipefail

DEFAULT_OUT="target/baseline-results.toml"
IDLE_SECONDS_DEFAULT=60
WAIT_SECONDS=120
# The adaptive profile unloads the model after this many idle seconds.
ADAPTIVE_IDLE_UNLOAD_SECS=5
# The daemon log line that reports the idle model is dropped and its memory
# handed back. It must match the text the daemon logs.
UNLOAD_LOG_LINE="the idle embedder is unloaded"
# The recall that loads the model before the idle unload is timed.
ADAPTIVE_RECALL_QUERY="baseline"
# How long the recall session stays open for the daemon to answer.
ADAPTIVE_RECALL_SECONDS=5
# macOS limits a Unix socket path to 104 bytes.
SOCKET_PATH_MAX=104

die() {
  echo "baseline.sh: $*" >&2
  exit 1
}

usage_error() {
  echo "baseline.sh: $*" >&2
  echo "usage: scripts/baseline.sh [--quick] [--daemon-only] [--profile <name>] [--out <file>]" >&2
  exit 2
}

# The value after `BASELINE key=` anywhere in $2, or nothing.
baseline_value() {
  printf '%s\n' "$2" | sed -n "s/.*BASELINE $1=\([0-9.]*\).*/\1/p" | head -n 1
}

# Turns the gate test's BASELINE lines into a [deterministic] table.
gate_toml() {
  local text=$1 key value
  echo "[deterministic]"
  for key in recall_at_10 ndcg_at_10 page_count page_size; do
    value="$(baseline_value "$key" "$text")"
    [ -n "$value" ] || die "missing BASELINE line: $key"
    echo "$key = $value"
  done
}

# The first match of sed expression $2 in text $1, or fail naming $3.
report_field() {
  local value
  value="$(printf '%s\n' "$1" | sed -n "$2" | head -n 1)"
  [ -n "$value" ] || die "missing report field: $3"
  echo "$value"
}

# Turns the real-embedder report into a [real] table.
real_toml() {
  local text=$1 overall embedder
  overall="$(report_field "$text" \
    's/^overall: recall@10 \([0-9.]*\), nDCG@10 \([0-9.]*\), MRR \([0-9.]*\).*/\1 \2 \3/p' \
    'overall line')"
  embedder="$(report_field "$text" \
    's/^embedder: .* mean latency \([0-9.]*\) ms, throughput \([0-9.]*\) items\/s.*/\1 \2/p' \
    'embedder line')"
  echo "[real]"
  echo "recall_at_10 = ${overall%% *}"
  overall="${overall#* }"
  echo "ndcg_at_10 = ${overall%% *}"
  echo "mrr = ${overall#* }"
  echo "embed_mean_latency_ms = ${embedder%% *}"
  echo "embed_throughput_per_sec = ${embedder#* }"
}

# Turns the recall bench report into a [recall_bench] table.
bench_toml() {
  local text=$1 stage times
  echo "[recall_bench]"
  echo "ndcg_at_10 = $(report_field "$text" 's/^nDCG@10 \([0-9.]*\).*/\1/p' 'nDCG@10 line')"
  for stage in embed store_search total; do
    times="$(report_field "$text" \
      "s/^  $stage  *p50  *\([0-9.]*\) ms  p95  *\([0-9.]*\) ms.*/\1 \2/p" "$stage row")"
    echo "${stage}_p50_ms = ${times%% *}"
    echo "${stage}_p95_ms = ${times#* }"
  done
}

# Prints a table named $2 from "rss_kb cpu loaded" sample lines on stdin.
samples_toml() {
  awk -v cold_ms="$1" -v table="$2" '
    NF == 3 {
      n++
      if ($1 > max) max = $1
      last = $1
      cpu += $2
      loaded += $3
    }
    END {
      if (n == 0) { exit 1 }
      print "[" table "]"
      print "cold_start_ms = " cold_ms
      print "idle_samples = " n
      print "idle_samples_model_loaded = " loaded
      print "idle_rss_kb_max = " max
      print "idle_rss_kb_last = " last
      printf "idle_cpu_percent_mean = %.2f\n", cpu / n
    }'
}

escape_toml() {
  printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'
}

cpu_model() {
  if [ "$(uname -s)" = Darwin ]; then
    sysctl -n machdep.cpu.brand_string
  else
    sed -n 's/^model name[[:space:]]*:[[:space:]]*//p' /proc/cpuinfo | head -n 1
  fi
}

memory_bytes() {
  if [ "$(uname -s)" = Darwin ]; then
    sysctl -n hw.memsize
  else
    awk '/^MemTotal:/ { print $2 * 1024 }' /proc/meminfo
  fi
}

# The [meta] table: when, where and on what the numbers were taken.
meta_toml() {
  echo "[meta]"
  echo "git_commit = \"$(git rev-parse HEAD 2>/dev/null || echo unknown)\""
  echo "rustc = \"$(escape_toml "$(rustc --version)")\""
  echo "uname = \"$(escape_toml "$(uname -srm)")\""
  echo "cpu = \"$(escape_toml "$(cpu_model)")\""
  echo "memory_bytes = $(memory_bytes)"
}

# The three test steps print their output on stdout for the parsers and copy
# it to stderr so the run stays visible. A failing test fails the step.
run_gate() {
  cargo test -p liam-daemon --lib baseline::tests::committed_baseline_is_within_tolerance \
    -- --nocapture 2>&1 | tee /dev/stderr
}

run_real_tier() {
  LIAM_EVAL_CACHE_DIR="$cache" cargo test --release -p liam-daemon --lib \
    -- --ignored --nocapture \
    retrieval_eval::real_embedder_run::real_embedder_tier_scores_every_category_including_vector_semantic \
    2>&1 | tee /dev/stderr
}

run_recall_bench() {
  LIAM_RECALL_BENCH_CACHE_DIR="$cache" cargo test --release -p liam-daemon --bin liamd \
    -- --ignored --nocapture recall_bench::tests::real_models_report_recall_latency_and_ndcg \
    2>&1 | tee /dev/stderr
}

# Sleeps in the background and waits, so a trapped signal ends the wait at once.
nap() {
  sleep "$1" &
  wait $!
}

# Milliseconds since the epoch, to the resolution `perl` gives.
now_ms() {
  perl -MTime::HiRes=time -e 'printf "%d\n", time() * 1000'
}

# A connection that opens and closes at once, so the daemon sees a client.
socket_accepts() {
  nc -w 1 -U "$1" </dev/null >/dev/null 2>&1
}

cache=""
work=""
daemon_pid=""
daemon_home=""
daemon_sock=""
daemon_started=0
home_created=0
cleanup_done=0

# Stops liamd, removes its socket and any directory this script made.
cleanup() {
  [ "$cleanup_done" = 0 ] || return 0
  cleanup_done=1
  if [ -n "$daemon_pid" ] && kill -0 "$daemon_pid" 2>/dev/null; then
    kill -TERM "$daemon_pid" 2>/dev/null || true
    local tries=0
    while kill -0 "$daemon_pid" 2>/dev/null && [ "$tries" -lt 100 ]; do
      tries=$((tries + 1))
      nap 0.1
    done
    kill -KILL "$daemon_pid" 2>/dev/null || true
  fi
  if [ "$daemon_started" = 1 ] && [ -e "$daemon_sock" ]; then
    echo "baseline.sh: removing the socket liamd left behind: $daemon_sock" >&2
    rm -f "$daemon_sock"
  fi
  if [ "$home_created" = 1 ] && [ -n "$daemon_home" ]; then
    rm -rf "$daemon_home"
  fi
  if [ -n "$work" ]; then
    rm -rf "$work"
  fi
}

on_signal() {
  exit "$1"
}

write_daemon_config() {
  local home=$1 cache_dir=$2 profile=$3 profile_lines=""
  if [ "$profile" = adaptive ]; then
    profile_lines=$'\n'"profile = \"adaptive\""$'\n'"idle_unload_secs = $ADAPTIVE_IDLE_UNLOAD_SECS"
  fi
  mkdir -p "$home/data"
  head -c 32 /dev/urandom > "$home/master.key"
  chmod 600 "$home/master.key"
  cat > "$home/liam.toml" <<EOF
database_path = "$home/data/liam.db"
log_file = "$home/liamd.log"
socket_path = "$daemon_sock"

[embedder]
provider = "local"
cache_dir = "$cache_dir"${profile_lines}

[encryption]
master_key = "file"
key_file = "$home/master.key"
EOF
}

# Waits until the daemon has the model: at once when the files were cached,
# else when the background fetch reports done. Prints 1 when it is loaded.
model_loaded() {
  local log=$1
  if ! grep -q "the arctic model is downloading" "$log" 2>/dev/null; then
    echo 1
  elif grep -q "the embedder is loaded" "$log" 2>/dev/null; then
    echo 1
  else
    echo 0
  fi
}

# The MCP lines of one recall: open a session, then call the recall tool.
recall_messages() {
  printf '%s\n' \
    '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"baseline","version":"0"}}}' \
    '{"jsonrpc":"2.0","method":"notifications/initialized"}' \
    "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"recall\",\"arguments\":{\"query\":\"$1\"}}}"
}

# Sends one recall through `liamd proxy` so the adaptive daemon loads its
# model, then waits for the daemon to log the unload that follows the idle period.
wait_for_unload() {
  local bin=$1 log=$2 tries=0
  { recall_messages "$ADAPTIVE_RECALL_QUERY"; nap "$ADAPTIVE_RECALL_SECONDS"; } |
    HOME="$daemon_home" "$bin" --config "$daemon_home/liam.toml" proxy \
      >/dev/null 2>&1 || die "the adaptive recall failed"
  until grep -q "$UNLOAD_LOG_LINE" "$log" 2>/dev/null; do
    tries=$((tries + 1))
    [ "$tries" -le "$WAIT_SECONDS" ] || die "liamd did not unload within ${WAIT_SECONDS}s"
    nap 1
  done
}

# Starts liamd under a temporary HOME, times its cold start and samples its
# idle RSS and CPU once a second. Prints the [daemon] table, or
# [daemon_adaptive] sampled after the idle unload for the adaptive profile.
run_daemon_step() {
  local bin=$1 cache_dir=$2 idle_seconds=$3 profile=$4
  local table=daemon started now tries=0 loaded second cold_ms

  if [ -n "${BASELINE_HOME:-}" ]; then
    daemon_home="$BASELINE_HOME"
  else
    daemon_home="$(mktemp -d /tmp/lb.XXXX)"
    home_created=1
  fi
  daemon_sock="$daemon_home/liamd.sock"
  [ "${#daemon_sock}" -lt "$SOCKET_PATH_MAX" ] ||
    die "the socket path is too long for a Unix socket: $daemon_sock"
  [ ! -e "$daemon_sock" ] || die "the socket path already exists, refusing to start: $daemon_sock"

  write_daemon_config "$daemon_home" "$cache_dir" "$profile"
  started="$(now_ms)"
  daemon_started=1
  HOME="$daemon_home" "$bin" --config "$daemon_home/liam.toml" serve \
    >"$daemon_home/stdout.log" 2>&1 &
  daemon_pid=$!

  until socket_accepts "$daemon_sock"; do
    kill -0 "$daemon_pid" 2>/dev/null || die "liamd exited before its socket accepted"
    tries=$((tries + 1))
    [ "$tries" -le $((WAIT_SECONDS * 10)) ] || die "liamd did not accept within ${WAIT_SECONDS}s"
    nap 0.1
  done
  now="$(now_ms)"
  cold_ms=$((now - started))

  tries=0
  while [ "$(model_loaded "$daemon_home/liamd.log")" = 0 ]; do
    tries=$((tries + 1))
    [ "$tries" -le "$WAIT_SECONDS" ] || die "the embedder was not loaded within ${WAIT_SECONDS}s"
    nap 1
  done

  if [ "$profile" = adaptive ]; then
    table=daemon_adaptive
    wait_for_unload "$bin" "$daemon_home/liamd.log"
  fi

  for ((second = 0; second < idle_seconds; second++)); do
    loaded="$(model_loaded "$daemon_home/liamd.log")"
    echo "$(ps -o rss=,%cpu= -p "$daemon_pid" | awk '{ print $1, $2 }') $loaded" \
      >> "$daemon_home/samples.txt"
    nap 1
  done
  samples_toml "$cold_ms" "$table" < "$daemon_home/samples.txt"
}

main() {
  local quick=0 daemon_only=0 out="$DEFAULT_OUT" profile=default
  while [ "$#" -gt 0 ]; do
    case "$1" in
      --quick) quick=1 ;;
      --daemon-only) daemon_only=1 ;;
      --out)
        [ "$#" -ge 2 ] || usage_error "--out needs a file"
        out=$2
        shift
        ;;
      --profile)
        [ "$#" -ge 2 ] || usage_error "--profile needs a name"
        profile=$2
        shift
        ;;
      *) usage_error "unknown argument: $1" ;;
    esac
    shift
  done
  case "$profile" in
    default | adaptive) ;;
    *) usage_error "unknown profile: $profile" ;;
  esac
  [ "$quick" = 0 ] || [ "$daemon_only" = 0 ] ||
    usage_error "--quick and --daemon-only cannot be used together"

  trap cleanup EXIT
  trap 'on_signal 130' INT
  trap 'on_signal 143' TERM

  local idle="${BASELINE_IDLE_SECONDS:-$IDLE_SECONDS_DEFAULT}"
  local results bin report gate_status=0

  results="$(meta_toml)"
  work="$(mktemp -d /tmp/lbw.XXXX)"
  cache="$work/models"
  mkdir -p "$cache"

  if [ "$daemon_only" = 0 ]; then
    # A drifting gate still prints its BASELINE lines, which an update needs.
    report="$(run_gate)" || gate_status=$?
    results+=$'\n\n'"$(gate_toml "$report")"
    if [ "$quick" = 0 ]; then
      report="$(run_real_tier)"
      results+=$'\n\n'"$(real_toml "$report")"
      report="$(run_recall_bench)"
      results+=$'\n\n'"$(bench_toml "$report")"
    fi
  fi

  if [ "$quick" = 0 ]; then
    bin="${LIAM_BIN:-}"
    if [ -z "$bin" ]; then
      cargo build --release -p liam-daemon --bin liamd >&2
      bin="${CARGO_TARGET_DIR:-target}/release/liamd"
    fi
    # Not a command substitution: the step sets the globals cleanup reads.
    run_daemon_step "$bin" "$cache" "$idle" "$profile" > "$work/daemon.toml"
    results+=$'\n\n'"$(cat "$work/daemon.toml")"
  fi

  mkdir -p "$(dirname "$out")"
  printf '%s\n' "$results" > "$out"
  echo "baseline.sh: wrote $out" >&2
  if [ "$gate_status" != 0 ]; then
    die "the gate test failed: the numbers in $out differ from bench/baseline.toml"
  fi
}

# Sourcing the file (the self-check does) defines the functions and stops here.
if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  main "$@"
fi
