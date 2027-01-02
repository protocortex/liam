# Benchmarks

[Back to the docs index](../README.md)

One command measures the retrieval baseline and writes the results to a TOML
file:

```sh
scripts/baseline.sh [--quick] [--daemon-only] [--out <file>]
```

Run it from the repository root. It works in temporary directories. It never
reads or writes `~/.liam`, and it caches the model in a temporary directory
instead of `~/.liam/models`.

| Flag | Meaning |
|---|---|
| `--quick` | Run only the deterministic gate test. No model loads and nothing is fetched. |
| `--daemon-only` | Run only the `liamd` cold start and idle memory step. |
| `--out <file>` | Where to write the results. The default is `target/baseline-results.toml`. |

An unknown flag, `--out` without a file, or `--quick` with `--daemon-only` exits
with status 2.

The script needs `cargo`, `python3`, `nc`, `perl` and the standard `sed`, `awk`
and `ps`. The self-check, `scripts/baseline.test.sh`, needs `python3` too.

Three variables tune a run. `LIAM_BIN` names a `liamd` binary to use instead of
building `target/release/liamd`. `BASELINE_IDLE_SECONDS` sets how long the idle
step samples (default 60). `BASELINE_HOME` names an existing directory to use as
`liamd`'s `HOME`; the script never deletes it.

A full run builds in release mode and downloads the arctic model (about 330 MB) into the temporary cache, because it measures the opt-in embedder. Expect several minutes.

## What it measures

| Table | Metric | How it is measured |
|---|---|---|
| `[deterministic]` | `recall_at_10`, `ndcg_at_10` | The text-only golden-set run on a file-backed store: the mean over every scored non-vector question (micro average). |
| `[deterministic]` | `page_count`, `page_size` | `PRAGMA page_count` and `PRAGMA page_size` on that store after a TRUNCATE checkpoint. |
| `[real]` | `recall_at_10`, `ndcg_at_10`, `mrr` | The `overall` line of the real-embedder golden-set run, with every category including `VectorSemantic`. |
| `[real]` | `embed_mean_latency_ms`, `embed_throughput_per_sec` | The `embedder:` line of the same run. |
| `[recall_bench]` | `ndcg_at_10` | The recall bench with the real embedder, on an idle server. |
| `[recall_bench]` | `embed`, `store_search`, `total` p50 and p95, in milliseconds | The recall bench per-stage latency (`recall_bench` in `crates/daemon/src/recall_bench.rs`). Search P95 is `store_search_p95_ms`. |
| `[daemon]` | `cold_start_ms` | Time from launching a release `liamd` in socket mode until its socket accepts a connection, with the model already cached. |
| `[daemon]` | `idle_rss_kb_max`, `idle_rss_kb_last`, `idle_cpu_percent_mean` | `ps -o rss=,%cpu=` once a second for the idle window, after the model is loaded. |
| `[daemon]` | `idle_samples`, `idle_samples_model_loaded` | How many samples were taken and how many saw the model loaded. |
| `[meta]` | commit, `rustc`, `uname -srm`, CPU, memory | Where the numbers came from. |

The script reads only the `BASELINE key=value` lines the gate test prints and
the documented report lines of the other steps. If one is missing, it stops and
names it.

The `liamd` step uses a temporary `HOME` made with `mktemp -d /tmp/lb.XXXX`,
which keeps the socket path under the 104-byte macOS limit. It uses the file key
source with a throwaway key. The script refuses to start if the socket path
already exists. On exit, INT or TERM it stops `liamd` and removes the socket.

## The gate

The `[deterministic]` numbers are gated. The test
`baseline::tests::committed_baseline_is_within_tolerance` runs in the normal
`cargo test --workspace` on Linux and on macOS and compares them with
`bench/baseline.toml`:

- `recall_at_10` and `ndcg_at_10` must match at 4 decimal places.
- `page_size` must match exactly.
- `page_count` must be within 2 pages of the value for the current OS
  (`[deterministic.page_count]` has a `linux` and a `macos` key). On any other
  OS the page count check is skipped with a printed note.

The tier is deterministic, so any drift is a real change. A failure names the OS,
the metric and the live value.

## Updating the baseline for an intended change

When a change should move these numbers, such as a schema change that alters the
page count:

1. Run `scripts/baseline.sh --quick` and read the new values in the output file.
   When the gate fails, the script still writes the file from the values the
   test printed, then exits non-zero so the drift stays visible.
2. Edit `[deterministic]` in `bench/baseline.toml`. Update the `page_count` for
   every OS you can measure, and take the other OS from its CI failure message.
3. Commit the toml in the same PR as the change, and say in the PR why the
   numbers moved.

## LongMemEval

The LongMemEval retrieval benchmark is separate from `scripts/baseline.sh`. Its commands, variables, skipped questions and results are in [Evaluating retrieval](evaluating-retrieval.md#longmemeval).

## The reference table

`[reference]` in `bench/baseline.toml` holds one full run: the real-embedder
metrics, the recall bench latencies and the daemon cold start and idle memory,
with the hardware they were measured on. It is for comparison by people. No test
reads its numbers, and nothing gates on them, because latency and memory vary
by machine. The test only checks that the file parses. To refresh it, run the
full command and copy the `[real]`, `[recall_bench]` and `[daemon]` values and
the hardware into `[reference]`.

## The memory peak guard

`crates/daemon/tests/memory_peak.rs` guards the heap peak of starting and of
consolidating a model-free store. It builds a store of 10,000 generated facts
under `embedder.provider = "none"` (the same facts on every run), then measures
two peaks with a counting allocator: opening the store, and one `liam
consolidate` run. Each peak is the most bytes the Rust heap held above where the
phase began. The figure does not move with the machine, so it does not flake in
CI. SQLite allocates outside the Rust heap, so it is not counted.

The test is `#[ignore]`d because seeding takes over a minute. Run it from the
repository root:

```sh
cargo test --release -p liam-daemon --test memory_peak -- --ignored --nocapture
```

It prints one `MEMORY_PEAK name=bytes` line per peak and fails when a peak is
more than 25 percent above its value in `bench/memory-peak.toml`. CI runs it in
the `memory-peak` job of `model-tests.yml`. A change that lowers a peak must
lower the value in `bench/memory-peak.toml` in the same pull request.
