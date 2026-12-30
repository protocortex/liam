# Configuration

[Back to the docs index](../README.md)

The daemon reads `~/.liam/liam.toml`, which `liam setup` creates. Override the path with
`--config PATH` or `LIAM_CONFIG=/path/to/file`. A missing file or key falls back to the default; an
unknown key fails loudly.

| Key | Default | Meaning |
|---|---|---|
| `database_path` | `~/.liam/data/liam.db` | The libSQL file. |
| `log_filter` | `info` | tracing filter. `RUST_LOG` overrides it. |
| `log_max_bytes` | `10485760` | The log file rotates before a write that would pass this size (10 MB). Must be at least `1`. |
| `log_keep_files` | `5` | Log files kept, the live one included. The oldest is deleted on rotation. Must be at least `1`. |
| `log_file` | `~/.liam/logs/liamd.log` | The daemon's log file. A relative path is taken from the database's directory, and `~` is expanded. An empty string logs to stderr. |
| `embedding_dims` | `384` | Vector width. Fixed when the DB is created; changing it needs `liam rebuild` (see [The embedder fingerprint](../concepts/embedder-fingerprint.md)). |
| `recall_timeout_secs` | `10` | Seconds `recall` may spend retrieving (embedding and store query). Past it `recall` replies `retrieval took longer than N s`. A value of `0` is read as `1`. Under the `adaptive` profile it must be above 3, the seconds the first recall waits for the model to load, or the load stops and names both keys. |
| `ask_timeout_secs` | `30` | Seconds one batch of entity-page builds may spend embedding the mentions and the page, which the `remember` call waits for. The key keeps the name it had when `ask` used it, so an existing `liam.toml` still loads. |
| `gc.expire_episodes` | `true` | Set `false` to keep every `episode` node. |
| `gc.episode_retention_days` | `30` | Age out `episode` nodes once both their `valid_from` and the time they were written are older than this. Must be between `1` and `36500` (100 years): a value outside that range is refused at load, because `0` or less would delete every episode. For the longest retention set `36500`. |
| `gc.interval_hours` | `6` | Sweep interval in hours, from `1` to `8760`. `0` and larger values are refused at load. |
| `gc.reclaim` | `true` | Run incremental vacuum after a sweep. |
| `gc.run_on_start` | `false` | Sweep once at boot. |
| `gc.max_resynth_per_tick` | `5` | Ceiling on entity pages rebuilt per maintenance tick. |
| `embedder.provider` | `none` | `none` loads no model and is the default, so LIAM is model-free. `local` is the opt-in to the in-process arctic ONNX model. `mock` is for tests and dev. Any other value stops the load. The shipped `liam.toml` and the built-in default both set `none`. Part of the embedder fingerprint: a fresh store under `none` records `none`, and switching it to `local` later is allowed, because it holds no vectors. `liam setup --with-model` and `install.sh --with-model` write `local` into a new config. A binary built without the `onnx` cargo feature refuses `local` at start. |
| `embedder.profile` | unset | `model-free`, `hybrid` or `adaptive`. Left out, the profile follows from `provider`. With no `provider` line, it sets the provider: `none` for `model-free`, `local` for the others. With both, they must agree: `model-free` needs `none`, and `hybrid` or `adaptive` take `local` or `mock`. Under `hybrid` the model loads at start and stays loaded. A conflict stops the load and names both keys. Under `adaptive` the model loads on the first recall or write and unloads after `embedder.idle_unload_secs` without one. The first recall waits up to 3 seconds for the load, then answers by keyword and says so. A write made while no model is loaded is stored at once and gets its vector when the load finishes. Consolidation never loads the model: semantic dedup and promotion run only while a request has the model loaded, and skip otherwise without moving their cursor. Entity pages use stored vectors when every mention has one, else words. |
| `embedder.idle_unload_secs` | `300` | Under the `adaptive` profile, the seconds without a request after which the model unloads and its memory goes back to the system. The next recall or write loads it again. Must be at least 1 under `adaptive`; the other profiles ignore it. |
| `embedder.model` | `Snowflake/snowflake-arctic-embed-m-v2.0` | The embedding model, and the only one. It loads only when `provider` is `local`: Snowflake arctic-embed-m-v2.0 as an int8 ONNX file (311 MB, Apache-2.0) on the CPU, with CLS pooling, the `query: ` prefix on queries and 512 input tokens. It is pinned to one revision and the download checks its size and sha256. Its native width is 768 and `embedding_dims` (384 by default) cuts it and normalises again. Leave the key out. Any other value stops the daemon at start with a message that names it, see [ADR 0016](../adr/0016-arctic-is-the-only-embedder.md). A store built with another model is refused at start until `liam rebuild`. Part of the embedder fingerprint. |
| `embedder.cache_dir` | `~/.liam/models` | Files for the embedder, each model under its own `models--Org--Name` subdirectory. |
| `socket_path` | `~/.liam/liamd.sock` | Where `serve` listens and `proxy` connects. |
| `max_connections` | `16` | Concurrent socket sessions. A client over the cap gets an error that names `max_connections` and is closed. `0` is treated as `1`. |
| `read_pool_size` | `2` | Read connections. Ignored for an in-memory database. |
| `log.dir` | `<database stem>.log` beside the database | The event log directory. `~` is expanded, and a relative path is taken from the database's directory. Must not be empty. An existing directory must be empty or already a log. |
| `log.wal_segment_max_bytes` | `8388608` | The open WAL segment is closed by the first write after it reaches this size, then compacted to Parquet. Must be at least 1. |
| `log.wal_rotate_interval_secs` | `300` | The open WAL segment is closed by the first write after it reaches this age, then compacted to Parquet. Must be at least 1. |
| `log.bloom_fpr` | `0.01` | False positive rate of the dedup filter. At least `1e-9` and below `1`. |
| `consolidation.probe_recall_margin` | `0.02` | A probe whose recall drops by at least this much fails the run, which is then rolled back. Above `0` and at most `1`. |
| `consolidation.dedup_similarity_threshold` | `0.95` | Cosine similarity at or above which two nodes are linked as near-duplicates. Above `0` and at most `1`. |
| `consolidation.probe_count` | `20` | Most probes drawn from the store to gate a run. From `1` to `1000`. |
| `consolidation.snapshot_dir` | `<database stem>.snapshots` beside the database | Where runs keep their snapshots. `~` is expanded, and a relative path is taken from the database's directory. Must not be empty. |
| `ranking.feedback_weight` | `0.1` | How far a lineage's net counted verdicts move a recalled hit's score, as a share of one top rank, so a hit with correct verdicts rises and one with wrong verdicts falls. Between `0` and `1`. `0` turns it off and skips the read of the verdicts. |
| `ranking.log_examples` | `true` | Whether each recall is logged as an example. `false` logs nothing new, and old rows still age out. |
| `ranking.log_retention_days` | `90` | Days a logged example is kept. At least `1`. |
| `ranking.log_max_rows` | `50000` | Most logged examples kept. At least `32`, the largest recall. |
| `encryption.master_key` | unset | Where the master key lives: `keychain` (the macOS login keychain) or `file`. Unset means `keychain` on macOS and `file` elsewhere. The log is always encrypted, and there is no setting that turns it off. A plaintext log is not opened: run `liamd encrypt-log`. |
| `encryption.key_file` | unset | The master key file for `master_key = "file"`. Unset uses `~/.liam/liam.key` where `file` is the default. `~` is expanded. Only its owner may read it. Not allowed with `keychain`. |
| `deletion.deadline_days` | `30` | Days a delete job has before it is reported as overdue. At least `1`. |
| `deletion.secure_delete` | `true` | Zero the database pages a delete frees. |
| `admin.producers` | empty | Producers that may call the `delete` and `consolidate` tools. Empty refuses everyone. |
| `archive.after_days` | `90` | Archive a closed partition once its newest event is this many days old. At least `1`. |
| `archive.dir` | `archive` | Where archived partitions go. Created on the first run. A relative path is taken from the database directory. |
| `archive.zstd_level` | `3` | The zstd level of an archived copy, from `1` to `22`. |
| `metrics.enabled` | `true` | Keep metrics and raise alerts. `false` exposes no readings. |
| `metrics.sink` | `memory` | `memory`, or `log` to also log each active alert at error level. |
| `metrics.min_samples` | `5` | Samples a metric needs before a relative rule can alert. At least `1`. |
| `metrics.delta_pct` | `20.0` | Percent a recall, latency, `ece` or Bloom rate may move between runs before an alert. |
| `metrics.rollback_ceiling` | `1.0` | Rollbacks at which an alert is raised. |
| `metrics.extraction_backlog_ceiling` | `10000.0` | Events past an extraction cursor at which an alert is raised. |
| `producers.unknown_id` | `unknown` | Producer recorded for a client not in the table below. |
| `producers.clients` | empty | Maps a client's declared MCP name to a producer id. Matching ignores case. |

`[producers.clients]` is a plain table, and the ids are what land in the
`producer` column:

```toml
[producers.clients]
claude-code = "claude"
ai-notetaker = "notetaker"
```

The reranker was removed. A `[reranker]` section from an older `liam.toml` is ignored, and the daemon logs one warning at start. You can delete it.

The local generation model was removed, and with it the whole `[llm]` section. An old `[llm]` section, whatever keys it holds, is ignored, and the daemon logs one warning at start. You can delete it. The old model, in the folder `models--Qwen--Qwen2.5-1.5B-Instruct-GGUF` of `~/.liam/models`, stays there. LIAM no longer reads it, and you may delete it. `ask_timeout_secs` stays, because entity pages still use it.

These keys were removed with the hosted and local models, and a `liam.toml` that still sets one fails to load with an error that names every such key: the `[hosted]` section, `extraction.provider`, `extraction.llm_enabled`, `extraction.llama_server_path`, `extraction.model_gguf` and `summary.provider`. Delete them. Extraction runs the rules only.

These tuning keys of the old model extractor were removed too, but an old line for one is ignored, and the daemon logs one warning at start that names each: `extraction.extra_args`, `extraction.host`, `extraction.port`, `extraction.ctx_tokens`, `extraction.request_timeout_secs`, `extraction.start_timeout_secs`, `extraction.run_deadline_secs`, `extraction.ram_budget_mb`, `extraction.batch_events`, `extraction.max_batch_failures`, `extraction.llm_trust_factor`, `extraction.end_cues`, `extraction.min_confidence` and `metrics.model_calls_per_hour`. You can delete them.

`embedder.device` was removed, because the embedder always runs on the CPU. An old `device` line under `[embedder]` is ignored, and the daemon logs one warning at start. You can delete it.

`ask_sufficiency_check` was removed with the `ask` tool. An old `ask_sufficiency_check` line is ignored, and the daemon logs one warning at start. You can delete it.

`gc.full_synthesis_mention_threshold` and `gc.full_synthesis_max_new_tokens` were removed, because entity pages are no longer written by a model. An old line for either under `[gc]` is ignored, and the daemon logs one warning at start for each. You can delete them.

`liamd` logs to the file named by `log_file`, which rotates by `log_max_bytes` and keeps `log_keep_files` files. With `log_file = ""` it logs to stderr. Stdout carries the MCP JSON-RPC stream, so it stays clean.

The store runs in WAL mode, so libSQL keeps `liam.db-wal` and `liam.db-shm` next
to the database. Anything that copies or backs up the store by path needs all
three: the `.db` file alone can be missing recently committed data.

Tiering (`tiering.enabled`) and extraction (`extraction.enabled`) are off by default. Tiering lowers
multilingual recall: with half the memories demoted, the mean multilingual
nDCG@10 falls to about 0.75 from a baseline of 0.95. See [Tiering](../concepts/tiering.md)
for every `tiering.*` key.
