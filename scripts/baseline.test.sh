#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Self-check for baseline.sh. It needs no cargo, no model and no network: the
# parser runs on canned text, and the daemon step runs against a stub `liamd`.
# Every wait is bounded, so a hang fails the test instead of the job.

# The parser tests source baseline.sh from a computed path.
# shellcheck disable=SC1090
set -euo pipefail
set -m

here="$(cd "$(dirname "$0")" && pwd)"
script="$here/baseline.sh"
tmp="$(mktemp -d /tmp/lbt.XXXX)"
failures=0
pids=()

cleanup() {
  local pid
  for pid in ${pids[@]+"${pids[@]}"}; do
    kill -KILL "$pid" 2>/dev/null || true
  done
  rm -rf "$tmp"
}
trap cleanup EXIT

fail() {
  echo "FAIL: $*" >&2
  failures=$((failures + 1))
}

# Runs the command and prints its exit code.
exit_code() {
  local code=0
  "$@" >/dev/null 2>&1 || code=$?
  echo "$code"
}

# Waits up to 10 seconds for the process to end. Returns 1 on timeout.
wait_exit() {
  local pid=$1 tries=0
  while kill -0 "$pid" 2>/dev/null; do
    tries=$((tries + 1))
    if [ "$tries" -gt 100 ]; then
      return 1
    fi
    sleep 0.1
  done
}

# Waits up to 10 seconds for a socket file to appear. Returns 1 on timeout.
wait_socket() {
  local path=$1 tries=0
  while [ ! -S "$path" ]; do
    tries=$((tries + 1))
    if [ "$tries" -gt 100 ]; then
      return 1
    fi
    sleep 0.1
  done
}

cat > "$tmp/liamd-stub" <<'STUB'
#!/usr/bin/env bash
sock="$(sed -n 's/^socket_path = "\(.*\)"$/\1/p' "$2")"
echo "$$" > "$STUB_PID_FILE"
exec python3 -I -c '
import socket, sys, time
server = socket.socket(socket.AF_UNIX)
server.bind(sys.argv[1])
server.listen(8)
while True:
    time.sleep(1)
' "$sock"
STUB
chmod +x "$tmp/liamd-stub"

# Starts the script's daemon step against the stub. Sets `run_pid` and `home`.
start_daemon_step() {
  local idle=$1
  home="$(mktemp -d /tmp/lb.XXXX)"
  rm -f "$tmp/stub.pid"
  LIAM_BIN="$tmp/liamd-stub" STUB_PID_FILE="$tmp/stub.pid" \
    BASELINE_HOME="$home" BASELINE_IDLE_SECONDS="$idle" \
    "$script" --daemon-only --out "$tmp/out.toml" >"$tmp/run.log" 2>&1 &
  run_pid=$!
  pids+=("$run_pid")
}

assert_clean() {
  local label=$1 stub_pid
  stub_pid="$(cat "$tmp/stub.pid" 2>/dev/null || true)"
  if [ -n "$stub_pid" ] && kill -0 "$stub_pid" 2>/dev/null; then
    fail "$label: the stub liamd is still running"
    kill -KILL "$stub_pid" 2>/dev/null || true
  fi
  if [ -e "$home/liamd.sock" ]; then
    fail "$label: the socket file is still there"
  fi
  rm -rf "$home"
}

test_unknown_flag_exits_2() {
  [ "$(exit_code "$script" --bogus)" = 2 ] || fail "an unknown flag must exit 2"
}

test_out_without_value_exits_2() {
  [ "$(exit_code "$script" --out)" = 2 ] || fail "--out without a value must exit 2"
}

test_quick_with_daemon_only_exits_2() {
  [ "$(exit_code "$script" --quick --daemon-only)" = 2 ] ||
    fail "--quick with --daemon-only must exit 2"
}

test_profile_without_value_exits_2() {
  [ "$(exit_code "$script" --profile)" = 2 ] || fail "--profile without a value must exit 2"
}

test_unknown_profile_exits_2_with_a_message() {
  local code=0 error
  error="$("$script" --profile bogus 2>&1 >/dev/null)" || code=$?
  [ "$code" = 2 ] || fail "an unknown profile must exit 2, got $code"
  [[ "$error" == *"unknown profile: bogus"* ]] ||
    fail "the unknown profile message must name the profile: $error"
}

# A cargo stub that passes the gate, so a --quick run reaches the end.
test_adaptive_profile_is_accepted() {
  local bin="$tmp/okbin" code=0
  mkdir -p "$bin"
  cat > "$bin/cargo" <<'CARGO'
#!/usr/bin/env bash
printf 'BASELINE recall_at_10=0.9000\nBASELINE ndcg_at_10=0.8000\n'
printf 'BASELINE page_count=130\nBASELINE page_size=4096\n'
CARGO
  chmod +x "$bin/cargo"
  PATH="$bin:$PATH" "$script" --quick --profile adaptive --out "$tmp/adaptive.toml" \
    >/dev/null 2>&1 || code=$?
  [ "$code" = 0 ] || fail "--profile adaptive must be accepted, got exit $code"
}

# A cargo stub that fails after printing the gate's BASELINE lines.
test_failing_gate_still_writes_the_output() {
  local bin="$tmp/failbin" code=0
  mkdir -p "$bin"
  cat > "$bin/cargo" <<'CARGO'
#!/usr/bin/env bash
printf 'BASELINE recall_at_10=0.9000\nBASELINE ndcg_at_10=0.8000\n'
printf 'BASELINE page_count=130\nBASELINE page_size=4096\n'
exit 101
CARGO
  chmod +x "$bin/cargo"
  rm -f "$tmp/gate.toml"
  PATH="$bin:$PATH" "$script" --quick --out "$tmp/gate.toml" >/dev/null 2>&1 || code=$?
  [ "$code" != 0 ] || fail "a failing gate must exit non-zero"
  grep -q '^page_count = 130$' "$tmp/gate.toml" 2>/dev/null ||
    fail "a failing gate must still write its BASELINE values to --out"
}

test_gate_parser_writes_toml() {
  local canned actual expected
  canned=$'running 1 test\ntest baseline::tests::gate ... BASELINE recall_at_10=0.9714\n'
  canned+=$'BASELINE ndcg_at_10=0.8192\nBASELINE page_count=122\nBASELINE page_size=4096\n'
  expected=$'[deterministic]\nrecall_at_10 = 0.9714\nndcg_at_10 = 0.8192\npage_count = 122\npage_size = 4096'
  actual="$(source "$script"; gate_toml "$canned")"
  [ "$actual" = "$expected" ] || fail "gate parser output differs: $actual"
}

test_adaptive_config_keeps_its_keys_under_the_embedder_table() {
  local config="$tmp/adaptive.toml" embedder
  (
    source "$script"
    # shellcheck disable=SC2034 # read by write_daemon_config
    daemon_sock="$tmp/s.sock"
    write_daemon_config "$tmp/home" "$tmp/cache" adaptive
    cp "$tmp/home/liam.toml" "$config"
  )
  embedder="$(sed -n '/^\[embedder\]/,/^\[encryption\]/p' "$config")"
  [[ "$embedder" == *'profile = "adaptive"'* ]] ||
    fail "the adaptive profile must sit under [embedder]: $embedder"
  [[ "$embedder" == *'idle_unload_secs = '* ]] ||
    fail "idle_unload_secs must sit under [embedder]: $embedder"
  [ "$(grep -c 'profile = ' "$config")" = 1 ] || fail "profile must be written once"
}

test_the_unload_line_is_the_one_the_daemon_logs() {
  local line
  line="$(source "$script"; echo "$UNLOAD_LOG_LINE")"
  grep -qF "\"$line\"" "$here/../crates/daemon/src/models/on_demand.rs" ||
    fail "the daemon never logs the unload line: $line"
}

test_the_recall_is_an_mcp_tool_call() {
  local lines
  lines="$(source "$script"; recall_messages baseline)"
  [[ "$lines" == *'"method":"initialize"'* ]] || fail "the recall must open a session: $lines"
  [[ "$lines" == *'"method":"tools/call"'* && "$lines" == *'"name":"recall"'* ]] ||
    fail "the recall must call the recall tool: $lines"
}

test_missing_baseline_line_names_the_key() {
  local canned error
  canned=$'BASELINE recall_at_10=0.9714\nBASELINE ndcg_at_10=0.8192\nBASELINE page_size=4096\n'
  if error="$(source "$script"; gate_toml "$canned" 2>&1)"; then
    fail "a missing BASELINE line must fail"
  elif [[ "$error" != *page_count* ]]; then
    fail "the failure must name page_count: $error"
  fi
}

test_real_report_parser_writes_toml() {
  local canned actual expected
  canned=$'overall: recall@10 0.912, nDCG@10 0.834, MRR 0.801\n'
  canned+=$'embedder: 3 calls, 60 items, mean latency 41.5 ms, throughput 12.5 items/s\n'
  actual="$(source "$script"; real_toml "$canned")"
  for expected in 'recall_at_10 = 0.912' 'ndcg_at_10 = 0.834' 'mrr = 0.801' \
    'embed_mean_latency_ms = 41.5' 'embed_throughput_per_sec = 12.5'; do
    [[ "$actual" == *"$expected"* ]] || fail "real parser lacks '$expected': $actual"
  done
}

test_bench_report_parser_writes_toml() {
  local canned actual expected
  canned=$'recall bench: 50 runs per phase, store /tmp/x\nnDCG@10 0.9000\n'
  canned+=$'  embed          p50    12.000 ms  p95    20.000 ms  (50 samples)\n'
  canned+=$'  store_search   p50     1.500 ms  p95     3.250 ms  (50 samples)\n'
  canned+=$'  total          p50    14.000 ms  p95    24.000 ms  (50 samples)\n'
  actual="$(source "$script"; bench_toml "$canned")"
  for expected in 'ndcg_at_10 = 0.9000' 'store_search_p95_ms = 3.250' 'total_p95_ms = 24.000' \
    'embed_p50_ms = 12.000'; do
    [[ "$actual" == *"$expected"* ]] || fail "bench parser lacks '$expected': $actual"
  done
}

test_refuses_an_existing_socket() {
  local code
  home="$(mktemp -d /tmp/lb.XXXX)"
  : > "$home/liamd.sock"
  rm -f "$tmp/stub.pid"
  code="$(exit_code env LIAM_BIN="$tmp/liamd-stub" STUB_PID_FILE="$tmp/stub.pid" \
    BASELINE_HOME="$home" BASELINE_IDLE_SECONDS=1 "$script" --daemon-only --out "$tmp/out.toml")"
  [ "$code" != 0 ] || fail "an existing socket path must be refused"
  [ -e "$home/liamd.sock" ] || fail "the pre-existing socket file must be left alone"
  [ ! -e "$tmp/stub.pid" ] || fail "the daemon must not start when the socket path exists"
  rm -rf "$home"
}

test_normal_exit_leaves_nothing() {
  start_daemon_step 1
  if ! wait_exit "$run_pid"; then
    fail "normal exit: the script did not finish in 10 seconds"
    kill -KILL "$run_pid" 2>/dev/null || true
  elif ! wait "$run_pid"; then
    fail "normal exit: the script failed: $(cat "$tmp/run.log")"
  fi
  assert_clean "normal exit"
}

test_signal_leaves_nothing() {
  local signal=$1
  start_daemon_step 30
  if ! wait_socket "$home/liamd.sock"; then
    fail "$signal: the stub never opened its socket: $(cat "$tmp/run.log")"
  fi
  kill "-$signal" "$run_pid" 2>/dev/null || true
  if ! wait_exit "$run_pid"; then
    fail "$signal: the script did not exit in 10 seconds"
    kill -KILL "$run_pid" 2>/dev/null || true
  fi
  wait "$run_pid" 2>/dev/null || true
  assert_clean "$signal"
}

test_unknown_flag_exits_2
test_out_without_value_exits_2
test_quick_with_daemon_only_exits_2
test_profile_without_value_exits_2
test_unknown_profile_exits_2_with_a_message
test_adaptive_profile_is_accepted
test_failing_gate_still_writes_the_output
test_gate_parser_writes_toml
test_adaptive_config_keeps_its_keys_under_the_embedder_table
test_the_unload_line_is_the_one_the_daemon_logs
test_the_recall_is_an_mcp_tool_call
test_missing_baseline_line_names_the_key
test_real_report_parser_writes_toml
test_bench_report_parser_writes_toml
test_refuses_an_existing_socket
test_normal_exit_leaves_nothing
test_signal_leaves_nothing INT
test_signal_leaves_nothing TERM

if [ "$failures" -ne 0 ]; then
  echo "$failures check(s) failed" >&2
  exit 1
fi
echo "ok: baseline.sh"
