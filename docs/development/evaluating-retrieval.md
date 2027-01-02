# Evaluating retrieval

[Back to the docs index](../README.md)

```sh
liam eval retrieval [--dims <N>] [--json]
```

It scores the embedder on a fixed golden set and measures its speed. The model is opt-in for the daemon, but this command always uses it. The first run fetches it into `embedder.cache_dir`.

| Flag | Meaning |
|---|---|
| `--dims <N>` | Run at this output width instead of `embedding_dims`. The model can run narrower than its own width of 768, not wider. |
| `--vectors-out <PATH>` | `liam eval embedder` only: write the fact then question vectors to this JSON file, overwriting it, so two runs can be compared. `liam eval retrieval` refuses it. |
| `--json` | Print the report as JSON instead of text. Latencies are in milliseconds. |
| `--config <PATH>` | The config to read, as for the other `liam` commands (`LIAM_CONFIG` also works). |

The run uses the in-process `local` embedder whatever `embedder.provider` says,
at `embedding_dims` unless `--dims` says otherwise.

The golden set is 80 hand-written questions, ten in each of eight categories
(`Lexical`, `VectorSemantic`, `GraphExpansion`, `KindFilter`, `ScopeFilter`,
`Decay`, `Confidence`, `AsOf`), over a synthetic corpus about one fictional
company. LIAM has no real usage logs yet, so the set stands in for them. It is
small, and most categories are decided by full-text search, so only
`VectorSemantic` separates embedders. Treat differences of a few thousandths as
noise.

The text report has a header line (model, dimensions, facts, questions), a
per-category table (precision and recall at 4 and 8, recall@10, nDCG@10, MRR),
an `overall` line, and an `embedder:` line with the call count, item count, mean
latency and throughput in items per second. The JSON report carries the same
figures plus a row per question. The ranking metrics are deterministic: two
runs of the same model give the same values. Only the timings vary with the
machine. A measured comparison of the embedders that were selectable before
arctic became the only one is in
[`docs/specs/2026-10-23-m-l2-d42-embedder-evaluation.md`](../specs/2026-10-23-m-l2-d42-embedder-evaluation.md).

To measure the baseline in one command, including search latency, cold start
and idle memory, see [Benchmarks](benchmarks.md).

## LongMemEval

LongMemEval is a public benchmark of questions over long chat histories. LIAM uses its `longmemeval_s_cleaned` file (MIT licence, 277,383,467 bytes). Every question gets its own empty store with one node per non-empty chat turn, and nDCG@10 is measured over the turns the dataset marks as holding the answer. Each question is scored on two corpora: all turns, and user turns only.

The dataset is not in git. `scripts/fetch-longmemeval.sh <folder>` downloads it from a pinned Hugging Face revision and checks its sha256 before it moves the file into place. A wrong hash exits 1 and leaves no file. A file that is already there and valid is not fetched again.

Two `#[ignore]`d tests run the benchmark. Each fails with a clear message when `LIAM_LONGMEMEVAL_PATH` is unset.

```sh
scripts/fetch-longmemeval.sh /tmp/longmemeval
export LIAM_LONGMEMEVAL_PATH=/tmp/longmemeval/longmemeval_s_cleaned.json
cargo test --release -p liam-daemon --lib -- --ignored --exact --nocapture \
  retrieval_eval::longmemeval::real_run::keyword_run
cargo test --release -p liam-daemon --lib -- --ignored --exact --nocapture \
  retrieval_eval::longmemeval::real_run::vector_run
```

| Variable | Meaning |
|---|---|
| `LIAM_LONGMEMEVAL_PATH` | The dataset file. Required. |
| `LIAM_LONGMEMEVAL_QUESTIONS` | Sample size. The keyword run scores every question by default. The vector run samples 60, because it embeds about 490 turns per question. |
| `LIAM_LONGMEMEVAL_SEED` | Seed of the sample (default 1). |
| `LIAM_LONGMEMEVAL_BASELINE` | An earlier results file. The run prints the paired change against it with a 95% bootstrap interval. |
| `LIAM_LONGMEMEVAL_OUT` | Where to write the per-question results file. The default is under `target/`. |
| `LIAM_EVAL_CACHE_DIR` | Where the vector run finds the embedder weights. |

The benchmark skips 30 of the 500 questions: the ones built to have no answer in the history (ids ending in `_abs`) and any question with no turn marked as the answer. The other 470 are scored. 419 of them have a user turn that holds the answer, and only those count on the user-turns corpus.

The benchmark fuses a pool of 20 candidates, the pool `recall` uses for a `k` of 10. A default `recall` asks for 8 results and fuses 16, so its pool is smaller. Every turn is stored with the same timestamp, so age never decides the order. This benchmark cannot judge features that depend on age.

Results, measured on an Apple M1 Pro with 16 GB on macOS, up to 2027-01-02:

| Mode | Questions | nDCG@10, all turns | nDCG@10, user turns | Run time |
|---|---|---|---|---|
| Keyword | 470 | 0.6514 | 0.7078 (419 questions) | 35.9 s |
| Vector, seed 1 | 60 | 0.6914 | 0.7322 (52 questions) | 10,911 s (3 h 02 min) |
| Vector, seed 2 | 60 | 0.7104 | 0.7820 (51 questions) | 9,525 s (2 h 39 min) |

Repeating the keyword run changes nothing: two runs give the same scores.

A sample of 60 questions is a wide measure. A 95% bootstrap interval of the seed 2 mean is 0.6247 to 0.7885 on all turns (width 0.164) and 0.7014 to 0.8569 on user turns (width 0.155). The two seeds differ by 0.019 on all turns and 0.050 on user turns. A bar of +0.03 nDCG@10 is well inside that width, so a vector comparison needs `LIAM_LONGMEMEVAL_BASELINE`, which pairs the questions, or more questions. The keyword run over all 470 questions is the precise measure.

The CI jobs are `longmemeval-keyword` (schedule and `workflow_dispatch`) and `longmemeval-vector` (`workflow_dispatch` only) in `.github/workflows/model-tests.yml`. Neither runs on a pull request and neither is a required check.

## Multilingual embedder check

`crates/daemon/src/retrieval_eval/multilingual/` holds an embedder-only check in
eight languages: English, Portuguese, Spanish, Chinese, French, German, Japanese
and Arabic. Each language has 30 queries over 287 facts, and `pairs.json` names
the relevant facts for each query. English is the source. The other seven are
machine translated, so a gap between languages is a signal, not a measure of
translation quality. For each language the check embeds every fact as a
document, embeds each query as a query, ranks all facts by cosine similarity,
and reports the mean nDCG@10 over the 30 queries.

English, Portuguese and Spanish gate, because they are the languages the
project targets. Each may fall at most 0.05 below its baseline, and their mean
at most 0.02. The other five are printed with their change from the baseline
and never fail the check.

The baseline is `baseline-arctic-embed-m-v2-384.json` in the same folder. It
records the embedder id and width it was measured with. The check refuses to
run against a different embedder or width, and says to re-measure.

The test is `#[ignore]`d because it loads the real model, about 311 MB on the
first run:

```sh
cargo test --release -p liam-daemon --lib -- --ignored --nocapture \
  multilingual::tests::the_embedder_meets_the_multilingual_baseline
```

Set `LIAM_EVAL_CACHE_DIR` to keep the model files out of `embedder.cache_dir`.
To re-measure the baseline, for example after changing `embedding_dims`, run
the test and copy the printed `ndcg@10` column, with the new embedder id and
`dims`, into the baseline file.
