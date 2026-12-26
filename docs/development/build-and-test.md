# Build and test

[Back to the docs index](../README.md)

Rust stable, edition 2021.

```sh
cargo build --workspace
cargo test  --workspace          # libSQL backend, in-memory
```

The default build includes the in-process model stack (fastembed with the ONNX runtime) through the `onnx` feature. Build without it for a binary that links no model runtime. LIAM is model-free by default, so `provider = "none"` needs no model. `embedder.provider = "local"` then fails at start with an error that names the feature, and `provider = "none"` works:

```sh
cargo build  --workspace --no-default-features
cargo test   --workspace --no-default-features
cargo clippy --workspace --all-targets --no-default-features -- -D warnings
cargo tree -p liam-daemon --no-default-features -e normal,build --prefix none
```

CI runs both builds, and fails if that tree lists `fastembed`, `ort`, `ort-sys`
or `hf-hub`. Coverage is measured on the default build only. Every change must
pass both builds, so keep a `cfg` on the `onnx` feature inside
`crates/daemon/src/models/local_backend.rs` or on a test, and test the model
stack behind `#[cfg(feature = "onnx")]`. Tests use the mock embedder (`provider = "mock"`), so they
download no model. The tests that load real
models are `#[ignore]`d and run only when you ask for them.

## CI gates

CI has two gate jobs. Each one stands for a list of jobs, so a ruleset can require one fixed name.

- `pr-gate` covers `changes`, `lint`, `test` and `deny`. A skipped job counts as passed, so a docs-only change is green. A pull request or merge group waits only for `pr-gate` and the governance checks.
- `release-gate` covers every CI job, `coverage` and `macos` included, and accepts no skipped job. It is named `release-gate` only on a push to main. Anywhere else it is named `release-gate (preview)`, so a result from outside main never counts.

A failed CI run is rerun when it failed for a runner, setup or timeout reason, up to 3 attempts in total, the first run included. A failed build, lint or test step stays red. A run where a job hit its timeout or never got a runner ends as cancelled, so the sweep looks at cancelled runs too. `ci-retry.yml` does this. On main it also keeps one open issue while CI is red and closes it when CI is green again. A failure in a merge queue run opens no issue, and neither does a main commit that a newer push replaced in the queue.

A `v*` tag needs a green `release-gate` on the tagged commit on main, with no bypass. Tag a commit that has a run. A docs-only commit on main does not run CI, so it has no `release-gate` and cannot be tagged. A release commit changes `Cargo.toml`, so it always has a run.

The `arctic-macos-arm64` check runs only in `model-tests.yml`. It is not part of `release-gate`. This gap is accepted.

If a release is stuck and the gate cannot turn green, an admin disables the tag ruleset, creates the tag, and enables the ruleset again.

## Ignored tests

An `#[ignore]`d test is skipped by `cargo test` because it needs model weights,
a network download or a long time. Each one runs in a workflow,
and `scripts/check-ignored-tests-wired.sh` (a step of the `test` job in
`ci.yml`) fails when a name from `cargo test --workspace -- --ignored --list`
appears in none of `model-tests.yml`, `log-soak.yml` or `release.yml`. Add a new
ignored test to a job in `model-tests.yml` and raise that job's expected count.

| Group | Tests | Needs | Runs in |
| --- | --- | --- | --- |
| arctic embedder | `models::tests::arctic_ranks_the_relevant_document_first`, the multilingual baseline, the cross-language recall baseline, the two `real_embedder_run` tests, the recall bench real tier, the tool eval paraphrase and three `embedder_ranking_regression` cases (10) | arctic weights, 311 MB | `model-tests.yml` `arctic`, Linux and macOS |
| scale probe | `retrieval_eval::scale_probe::scale_probe` | nothing, about 3 minutes | `model-tests.yml` `scale-probe`, Linux |
| RSS | `rss_at_2k` and `rss_at_100k` | arctic weights | `model-tests.yml` steps "RSS at 2k" and "RSS at 100k" |
| rebuild time | `rebuild_time_1k`, `rebuild_time_10k` and `rebuild_time_100k` | time | `model-tests.yml` step "Rebuild time" |
| system keychain | `the_real_security_tool_stores_and_removes_an_item` | the macOS keychain | `model-tests.yml` step "System keychain test" |
| setup and uninstall | `setup_then_uninstall_and_purge_...` | the real launchd and keychain | `model-tests.yml` step "Setup and uninstall under the real launchd and keychain" |
| soak | the two `graph::tests::soak` tests | time | `log-soak.yml`, `release.yml` |

`model-tests.yml` runs nightly, on demand, and on a pull request that touches
model or eval code. Every group asks for an exact count, because `cargo test`
exits 0 when a filter matches nothing.

Run a group by hand with `-- --ignored` and the test names. Tests that read the
model directory from `$HOME/.liam/models` (the tool eval, the retrieval eval)
use a throwaway `HOME` when you do not want your own weights touched, with
`CARGO_HOME` and `RUSTUP_HOME` kept pointing at the real ones:

```sh
export CARGO_HOME="$HOME/.cargo" RUSTUP_HOME="$HOME/.rustup"
export HOME=/path/to/scratch-home
export LIAM_MODEL_CACHE="$HOME/.liam/models" LIAM_EVAL_CACHE_DIR="$HOME/.liam/models"
export LIAM_RECALL_BENCH_CACHE_DIR="$HOME/.liam/models"
cargo test --release -p liam-daemon --lib -- --ignored --nocapture \
  models::tests::arctic retrieval_eval::multilingual crosslingual_baseline real_embedder_run
cargo test --release -p liam-daemon --bin liamd -- --ignored --nocapture \
  recall_bench semantic_paraphrase embedder_ranking_regression
cargo test --release -p liam-daemon --lib -- --ignored --nocapture scale_probe
```

The recall schema fixture is not an ignored test. To change it on purpose, run
`recall_lists_the_schema_clients_already_rely_on` with `LIAM_UPDATE_FIXTURES=1`
and commit the file.

## Compatibility fixtures

Two committed fixtures freeze what a v0.2.0 install looks like, so a change
that breaks an existing user fails a test instead of reaching a release.

| Fixture | Holds | Checked by |
| --- | --- | --- |
| `crates/daemon/tests/fixtures/compat-v0.2.0/` | a store, its encrypted log and a published test key | `cargo test -p liam-daemon --test compat_store` |
| `crates/daemon/src/mcp/fixtures/compat-v0.2.0.jsonl` | a recorded MCP session: `initialize`, `tools/list` and one call to each of the 11 tools | `cargo test -p liam-daemon --bin liamd compat_replay` |

### What a failure means

A store failure means the current code no longer opens, reads or rebuilds a
store an older build wrote. A session failure means a client would now see a
different reply, tool list or argument name. Treat both as a regression and fix
the code first. Do not regenerate to make a red test green.

### When to regenerate

Regenerate only when the change is deliberate: a store migration for the store
fixture, or an intended change to a tool's reply or arguments for the session.
Name the change in the changelog under the same pull request.

### How to regenerate

Regeneration never writes into the committed directory, and the run always
fails so it cannot pass by accident. It writes to `target/compat-regen/` and
prints the copy command.

Both fixtures write into the same directory, so clear it before each one. The
store copy takes everything in it.

```sh
# store fixture
rm -rf target/compat-regen
LIAM_REGENERATE_FIXTURES=1 cargo test -p liam-daemon --test compat_store
cp -R target/compat-regen/. crates/daemon/tests/fixtures/compat-v0.2.0/

# MCP session
rm -rf target/compat-regen
LIAM_REGENERATE_FIXTURES=1 cargo test -p liam-daemon --bin liamd compat_replay
cp target/compat-regen/compat-v0.2.0.jsonl crates/daemon/src/mcp/fixtures/
```

Review the diff, then commit the copied files. The copy step is manual on
purpose. When `CI` is set, `LIAM_REGENERATE_FIXTURES=1` is refused, so a
workflow cannot rewrite a fixture.
