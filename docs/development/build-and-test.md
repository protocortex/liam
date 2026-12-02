# Build and test

[Back to the docs index](../README.md)

Rust stable, edition 2021.

```sh
cargo build --workspace
cargo test  --workspace          # libSQL backend, in-memory
```

Every build includes the in-process model stack (fastembed with the ONNX
runtime). Tests use the mock embedder (`provider = "mock"`), so they
download no model. The tests that load real
models are `#[ignore]`d and run only when you ask for them.

## Ignored tests

An `#[ignore]`d test is skipped by `cargo test` because it needs model weights,
a network download, a provider key or a long time. Each one runs in a workflow,
and `scripts/check-ignored-tests-wired.sh` (a step of the `test` job in
`ci.yml`) fails when a name from `cargo test --workspace -- --ignored --list`
appears in none of `model-tests.yml`, `log-soak.yml` or `release.yml`. Add a new
ignored test to a job in `model-tests.yml` and raise that job's expected count.

| Group | Tests | Needs | Runs in |
| --- | --- | --- | --- |
| arctic embedder | `models::tests::arctic_ranks_the_relevant_document_first`, the multilingual baseline, the cross-language recall baseline, the two `real_embedder_run` tests, the recall bench real tier, the tool eval paraphrase and three `embedder_ranking_regression` cases (10) | arctic weights, 311 MB | `model-tests.yml` `arctic`, Linux |
| scale probe | `retrieval_eval::scale_probe::scale_probe` | nothing, about 3 minutes | `model-tests.yml` `scale-probe`, Linux |
| pin checks | `fetch::tests::real_server_asset_matches_its_pin`, `real_model_asset_matches_its_pin` | network, 17 MB and 2.7 GB | `model-tests.yml` `fetch-pins`, Linux; the server check also in `release.yml` |
| extraction | `extraction::r10::real::the_real_model_meets_the_committed_gate` | `liam fetch-models` files, 2.7 GB | `model-tests.yml` `extraction`, macOS Apple Silicon |
| hosted live | `hosted::r10::r10_live` | provider key | `model-tests.yml` `r10-live`, skipped with a notice when the `LIAM_R10_ANTHROPIC_KEY` secret is empty |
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
cargo test --release -p liam-daemon --lib -- --ignored --nocapture real_server_asset real_model_asset
cargo test --release -p liam-daemon --bin liamd -- --ignored --nocapture the_real_model_meets
```

The live provider test also needs `LIAM_R10_PROVIDER`, `LIAM_R10_MODEL` and
`LIAM_R10_KEY_FILE` (a file readable by you only), then
`cargo test -p liam-daemon --bin liamd -- --ignored --nocapture r10_live`.

The recall schema fixture is not an ignored test. To change it on purpose, run
`recall_lists_the_schema_clients_already_rely_on` with `LIAM_UPDATE_FIXTURES=1`
and commit the file.
