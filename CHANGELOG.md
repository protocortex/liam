# Changelog

All notable changes to LIAM are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `recall` logs the memories it ranked, with the columns of its score, in a ranking log in the database. It holds numbers and the lineage key, no query or memory text, and the key can hold a subject, scope and producer name. `ranking.log_examples = false` turns it off. `liamd delete` removes a subject's rows. It also records weak hints from saves: a `replaced` signal when `remember` gives a shown memory a new version, and a `linked` signal when `remember` or `relate` links one, up to 240 an hour for each producer. The replies of `remember` and `relate` do not change. See [Ranking](docs/concepts/ranking.md).

## [0.2.2] - 2026-12-25

### Changed

- Updated 28 Rust dependencies, including fastembed 7. `hf-hub` stays at 0.5 because 1.0 has no sync client. The GitHub Actions the workflows use are also updated.
- `KeyRegistry` holds its master key without an `Arc`, and the keychain functions borrow it. This removes indirection and does not change behaviour or memory use.
- The maintenance steps and entity page building live in their own module, and the consolidation job no longer depends on the MCP server. Behaviour does not change.

## [0.2.1] - 2026-12-25

### Added

- `gc.expire_episodes = false` keeps every episode. See [Configuration](docs/reference/configuration.md).
- Release archives and `SHA256SUMS` carry signed build provenance. Check one with `gh attestation verify`. See [Upgrading](docs/operations/upgrading.md).

### Changed

- A scan of the event log holds one batch of a Parquet segment in memory at a time, not the whole segment.
- `liam upgrade` does not start while a delete job is open. Resume or cancel the job first.
- Recall expands at most 200 neighbours per seed, taking those on the newest edges, so a popular entity no longer loads every edge it has. A seed with 200 or fewer neighbours recalls as before.
- The key registry opens by reading its file in a stream and keys its ids by their 16 bytes, not by text. On a registry of 10,000 keys it holds 0.98 MB less (2.33 MB down to 1.34 MB) and uses 2.0 MB less extra memory while it opens (2.28 MB down to 0.28 MB). Registry files from 0.2.0 open as before.
- `remember` refuses a `kind`, `label`, `subject`, entity name or type, or edge kind over 500 characters. `relate` refuses a `type` over the same limit.
- The near-duplicate pass reads at most 500 nodes from the database instead of loading every change, and does not scan when no embedder is configured.
- Building the summary tree no longer allocates a fresh list of scores for every memory, which cut the memory a consolidation run allocates on a 10k store by about three quarters.
- The text of an entity page is sealed under a key of its own, in a version 8 record of the event log. An older build refuses a log that holds one. Every other record stays at version 7. See [Event log](docs/concepts/event-log.md#entity-pages).
- A recall makes 726 allocations on the calling thread instead of 1,781 on the golden store, so it uses less memory per call. Replies do not change.
- The dedup filter is sized from the number of stored hashes, so a small store holds about 12 KB for it, not about 120 KB.
- The embedder no longer builds fastembed's image codecs or a second (native) TLS stack, which drops 110 crates from the daemon's dependency tree and about 0.3 MB from the release `liamd` binary.
- The memory metric reads only the daemon's own process, not every process on the machine, so the sampler holds about 0.25 MB less and no longer peaks near 0.7 MB on each first sample. The metric no longer counts child processes such as `tar`.
- `liamd` runs 2 async worker threads and at most 6 blocking threads, which cuts its idle thread count from about 12 to about 4. Recall and write latency are unchanged within noise.
- The first start on a database from an earlier version rewrites it once, so that it can shrink, unless it is over 256 MiB. This needs free disk space. See [Disk and retention](docs/operations/disk-and-retention.md#retention).

### Fixed

- Archiving never replaces a file in `archive.dir`. When another file holds a partition's name, the partition is archived under a numbered name, so two logs can share the directory.
- `liam setup` looks for the event log where `database_path` and `log.dir` put it. With a custom path it no longer refuses a good key and advises `liam uninstall --purge`, or makes a new key over an existing log.
- `liam stats`, `rebuild`, `consolidate` and `key` no longer start a daemon you stopped.
- The database file now shrinks after a retention sweep and after a delete, as the docs say. Before, it never gave free space back.
- Running `liam setup` again restarts the daemon, so re-running `install.sh` no longer leaves the old one running.
- Consolidation and `liamd delete` remove only snapshot files in run folders that belong to their database, so other files in `consolidation.snapshot_dir` stay. Run folders that 0.2.0 or earlier left are removed only from the default snapshot directory. In another directory, `liamd delete` keeps and names them.
- `liamd delete` removes what the entity pages of other subjects quote about the deleted one, from the database, the log and the archive. The entity keeps its row and its other mentions, and the next maintenance run writes its page again from the memories that are left. Pages an earlier version wrote are covered too. See [Deleting a subject](docs/operations/deleting-a-subject.md).
- A finished delete no longer leaves the subject's name in the database, the delete job file or the daemon log. Names that an earlier version left in finished jobs are removed at the next start.
- `liamd` logs the id of an entity when it rebuilds its page, not the name.
- `liam uninstall` stops with an error, and removes nothing, when launchd cannot stop the job and it is still loaded. A purge keeps the setup lock until the folder is gone.
- `liamd delete` ends an unfinished consolidation run before it removes the run's snapshot, so no later rollback looks for it. It refuses while a rollback is half done.
- `liamd` in stdio mode stops cleanly on SIGTERM or SIGINT, a shutdown no longer waits out the drain for clients with no request running, and recovery of an interrupted upgrade reports on stderr instead of stdout.
- `liamd delete` removes the store copies that `liam upgrade` keeps in the `upgrade-snapshot*` and `upgrade-failed*` folders of `~/.liam`, if they are copies of the database it deletes from. It keeps and names a folder when it cannot tell.
- `liamd delete` takes the requests and responses that hold the subject's name out of a daemon log written at debug level.
- `liamd`, at start and on a delete, first finishes a rewrite of the event log that a crash cut short.
- An episode is deleted only once it was also written longer ago than the retention time. A backdated episode now gets the full time.
- The `remember` schema says that an `episode` expires.
- The archive manifest stores a path relative to the log directory's parent for an archive inside it, so a moved or restored data directory still reads it. Absolute paths in older manifests still read. An older build cannot read a relative path.
- `liamd encrypt-log` stops when a partition's WAL holds fewer events than its Parquet file, and keeps both files.
- Declaring an entity again no longer adds a copy of its `mentions` links. They move to the new version, and the event log gets no record per link. Links that an earlier version copied stay. See [Event log](docs/concepts/event-log.md#mentions-on-a-new-version).
- An unreachable archived partition error names the path that was looked at.
- A key registry that has lost its secret while the log holds sealed records is refused, with no new secret made. Restore it from your `liam key export` copy.
- A zero-filled tail in the key registry is discarded as a torn append, so `liamd` starts after a power loss that leaves one.
- An all-zero key registry, or a final record zeroed partway, is treated as a torn write when no key can be lost by it.
- `liamd encrypt-log` ignores a Parquet file that does not decode when the partition's WAL was read, and otherwise names the partition and file.
- An archive configured through `..` outside the data directory is stored as an absolute path.
- A torn line in `keys.destroyed` no longer merges with the next destroyed key id.
- `migration.state` is written atomically.
- Strict `recall` looks linked memories up by id. It no longer reads the whole `nodes` table once per seed.
- Rolling back a consolidation run keeps later client writes that built on what the run wrote: they apply to the version the run had replaced, and a link to a node only the run made is left out. A link is also left out, with a warning, when the restored version already has one of its kind with other attributes. One exception: a client's later version of a fact that the run created is still dropped.
- `liam upgrade` rolls back by itself when the new daemon does not become ready, and keeps the memories that daemon wrote. It saves a copy of the store to `~/.liam/upgrade-failed-<time>`, restores the old binaries and database, and the old daemon replays the newer records from the event log. If it does not start on that log, the old log goes back too and the report says that the newer memories are only in the saved copy. Homebrew and unmanaged installs keep the new version. See [Upgrading](docs/operations/upgrading.md#when-the-new-daemon-does-not-become-ready).
- A rollback that is cut off after the old event log went back no longer reports that the newer memories were replayed. It keeps the advice to keep the saved copy.
- When a rollback restores the old event log, delete jobs that ran since the snapshot are reopened, and the old daemon runs them again before it serves, so a deleted subject does not stay back. The report and `liam doctor` list the job ids with the command to run each by hand. Jobs older than a snapshot from 0.2.0, which holds no copy of them, run again too. A delete whose cancel the old log undoes is reported with the command to cancel it again. See [Upgrading](docs/operations/upgrading.md#when-the-new-daemon-does-not-become-ready).
- A failed upgrade exits with an error that starts with `UPGRADE FAILED`. `liam doctor` fails and `liamd` logs an error at start until it is resolved or `liam upgrade --clear-failure` clears it.
- An upgrade that was only interrupted never puts the old database back over writes of the new daemon. The next run finishes it. See [Upgrading](docs/operations/upgrading.md#when-an-upgrade-is-interrupted).
- `liamd` refuses to start while an upgrade's restore is half finished. When it starts first after an interrupted upgrade, it records that, so the snapshot is not put back over its writes.
- An interrupted restore is finished on Homebrew and unmanaged installs too.
- The snapshot of a restore that failed is no longer deleted or replaced, and each run says why a snapshot is kept. A later upgrade moves it to `~/.liam/upgrade-snapshot-kept-<time>`. The steps to go back by hand are in [Upgrading](docs/operations/upgrading.md#go-back-by-hand).
- An upgrade snapshot and a restored event log are written aside, synced to disk and renamed into place. A failure keeps the older snapshot, and the live log goes only once the copy has replaced it.
- Restoring an upgrade snapshot no longer opens the store. The daemon catches it up when it starts.
- `liam setup` and `liam upgrade` count a daemon whose session slots are all taken as ready.

### Security

- Expanded AES-GCM keys are wiped from memory when the cipher is dropped.
- A line break in stored text can no longer make it look like a separate memory in a reply. Kinds, labels and page headers print on one line, and every line of a text with more than one line is indented by two spaces.

## [0.2.0] - 2026-12-12

### Added

- Word summaries: `summary.word_min_similarity` (default `0.2`) and `summary.word_min_attach_similarity` (default `0.25`) set how close two items must be, by word similarity, to link or to join a cluster under the model-free profile. See [Summaries](docs/concepts/summaries.md).
- `embedder.provider = "none"` runs `liamd` with no embedding model. Recall uses full-text and graph signals. Writes, consolidation, rebuild and recovery all work without a model. See [Running LIAM](docs/getting-started/running.md#the-model-and-recall).
- `embedder.profile` picks `model-free`, `hybrid` or `adaptive`. Under `adaptive` the model loads on the first recall or write and unloads after `embedder.idle_unload_secs` (default `300`) without a request, and the freed memory goes back to the system. See [Configuration](docs/reference/configuration.md).
- `[ranking] feedback_weight` (default `0.1`) lets recorded verdicts move a recalled hit's score, with tiering off. `0` turns it off. See [Configuration](docs/reference/configuration.md).
- Entity pages, near-duplicate links and promotion run without an embedder. Entity pages use stored vectors when every mention has one, and words otherwise.
- `liam rebuild` under `provider = "none"` builds no embedder and keeps the stored vectors.
- `liamd` logs a warning at start, and `liam doctor` prints one, when the store holds arctic vectors but `provider` is `none`. Recall is keyword-only until you set `provider = "local"`.
- The `onnx` cargo feature, on by default, builds the in-process embedder behind `provider = "local"`. A build without it links no model runtime and refuses `provider = "local"` at start. See [Feature flags](docs/reference/feature-flags.md).
- `liam setup --with-model` and `install.sh --with-model` download the arctic model and set `provider = "local"` in a new config. See [Install](docs/getting-started/install.md#the-embedding-model).
- Four accepted architecture decision records: [ADR-0021](docs/adr/0021-model-free-by-default.md) (model-free by default), [ADR-0022](docs/adr/0022-installation-tenant-project-scope-and-producer-boundaries.md) (tenant, project, scope and producer boundaries), [ADR-0023](docs/adr/0023-source-revision-as-a-third-knowledge-dimension.md) (source revision as a third knowledge dimension) and [ADR-0024](docs/adr/0024-crate-layout-and-the-line-between-liam-the-sidecar-and-saas.md) (crate layout and the product line). ADR-0021 supersedes parts of ADR-0016, ADR-0019 and ADR-0020.
- `scripts/baseline.sh` measures the retrieval baseline in one command: the deterministic recall, nDCG and
  store size, the real-embedder metrics, search latency, and the `liamd` cold start and idle memory. The
  deterministic numbers are gated against `bench/baseline.toml` in the normal test run. See
  [Benchmarks](docs/development/benchmarks.md).
- `liam key export PATH` writes a recovery copy of the master key to a new file that only its owner can read.
  It refuses to replace a file and never makes a key. See [Backing up the key](docs/operations/backup.md).
- An embedder-only multilingual retrieval check in eight languages, with a gate on English, Portuguese
  and Spanish. It runs as an ignored test. See [Evaluating retrieval](docs/development/evaluating-retrieval.md#multilingual-embedder-check).
- `recall_timeout_secs` (default `10`) bounds how long `recall` spends retrieving. Past it `recall` replies
  with a timeout. Cancelling a request now stops retrieval with a `cancelled` reply.
- `recall` now reports when a reply used a fallback. Every reply carries a structured `degraded` list
  (`embed_failed`), and a degraded reply
  starts with a marker line that names each reason. A new `degraded_replies` metric counts them by tool and reason.
  See [Degraded replies](docs/reference/tools.md#degraded-replies).
- Summaries are written again and are on by default (`summary.enabled = true`). Each one is the sentence of its
  cluster nearest the cluster's centroid, so no model writes them and none is called. See [Summaries](docs/concepts/summaries.md).
- `liam setup` makes liam ready to use. It creates `~/.liam`, the config and the master key, downloads the arctic
  model (only with `--with-model` since the model-free default), installs and starts the launchd job, waits until the daemon answers, and adds the Claude Code plugin when
  `claude` is installed. It is safe to rerun and undoes what it created if a step fails. `liamd proxy` and the
  `liam` commands `stats`, `rebuild`, `consolidate` and `key` run a shorter setup automatically when liam is not set up. It creates the folder, config, key and launchd job only, fetches no model, installs no plugin, and runs only with the default config path. `liam setup` adds the model and the plugin, and manages `~/.liam/liam.toml` only.
  See [Install](docs/getting-started/install.md).
- `liam uninstall` removes the launchd job, the plugin, the binaries a script install put down and what liam
  generated under `~/.liam`. It keeps your data, `liam.toml` and the key, and asks whether to purge (default No, and
  No without a terminal). `liam uninstall --purge` deletes the data, the key and `~/.liam` with no question. On
  Homebrew, run `brew uninstall liam` afterwards to remove the binaries.
  See [Upgrading and uninstalling](docs/operations/upgrading.md#uninstalling).
- `liam upgrade` finds the latest release, asks, downloads it, checks it against `SHA256SUMS`, swaps the binaries,
  migrates the store and restarts the job. It rolls back the binaries and the store if a step fails. On a Homebrew
  install it leaves the binaries to `brew upgrade liam`. The checksum protects against a corrupt download, not
  against a compromised release.
- `liam key move --to file|keychain` moves the master key between the key file and the login keychain, points
  `liam.toml` at the new place and removes the old copy.
- A Claude Code plugin, installed with `/plugin marketplace add protocortex/liam` and then
  `/plugin install liam@protocortex`. It runs
  `liamd proxy` and carries server instructions that say when to call `recall` and `remember`.
- `install.sh` is published with each release, so
  `curl -fsSL https://github.com/protocortex/liam/releases/latest/download/install.sh | sh` installs liam. It
  downloads the release, checks it, places the binaries and runs `liam setup`. `--skip-models` passes `--no-model`
  to setup.
- One folder holds the state: `~/.liam` has `liam.toml`, `liamd.sock`, `liam.key` (file source only),
  `setup.lock`, `install.toml` and the folders `data/`, `models/` and `logs/`. With no `--config` and no
  `LIAM_CONFIG`, liam reads `~/.liam/liam.toml`.
- `liam doctor` and the setup check now pass only when the daemon answers an MCP `initialize` and `ping` over its
  socket. `daemon: ready` means that, not just that a process exists.
- `liamd` starts before the arctic model is downloaded. `recall` is keyword-only until the download ends, then
  `liamd` loads the model and embeds what it stored in the meantime. `liam doctor` warns while the model is
  missing.
- `liam doctor` checks the store, the key, the config and the daemon, and writes nothing to the store.
- Closed log partitions are archived by default, under `[archive]`.
- Extraction runs its rules pass with no model, so turning it on (`extraction.enabled = true`, off by default)
  needs nothing to download.
- `liamd` writes its own `liamd.log` beside the database at `info` level and rotates it. `log_max_bytes`
  (10 MiB) and `log_keep_files` (5) set the limits. launchd stderr goes to `liamd.boot.log`.
- `liam stats` prints the sizes of the database, its WAL, the event log and the archive. See [disk and retention](docs/operations/disk-and-retention.md).
- Two compatibility fixtures freeze the v0.2.0 surface: a committed store with its encrypted log, and a recorded
  MCP session that covers `tools/list` and all 11 tools. Tests open the store, rebuild it from the log and replay
  the session, so a change that breaks either fails a test. See [Compatibility fixtures](docs/development/build-and-test.md#compatibility-fixtures).

### Changed

- **Breaking:** LIAM is model-free by default. A new config sets `embedder.provider = "none"`, and so does a missing key or file. Arctic is opt-in through `provider = "local"` or a profile. `liam upgrade` writes `provider = "local"` into a config that names no provider when the store was built with arctic, so an upgrade keeps your embedder.
- `liam setup` and `install.sh` download the arctic model only with `--with-model`, or when the config already sets `provider = "local"`. `--no-model` and `--skip-models` never download it.
- Summaries now work without a model. Under the model-free profile the tree clusters by TF-IDF word similarity and each summary quotes the sentence nearest the word centroid, with no summary embedding stored. Under `hybrid` or `adaptive` with the model loaded, summaries use vectors. Switching profile rewrites each summary once.
- LIAM now stands for Layered Intelligence and Memory, the name the roadmap uses. Crate, binary and path
  names stay the same.
- The Keychain item is now read, written and removed through `/usr/bin/security`, so neither `liamd` nor `liam`
  triggers a password prompt, on first install or after an update. The `security-framework` calls are gone.
- **Breaking:** the event log is encrypted by default. The first start makes the master key (in the macOS
  login keychain, or in `~/.liam/liam.key` where there is no keychain) and never replaces it. There is no
  setting that turns encryption off, and an unset `[encryption]` section now means the platform default
  instead of a plaintext log. `liamd` refuses a log that already holds plaintext records and points to `liamd encrypt-log`, which
  seals it. A locked keychain stops the start at once
  with the fix named and no retry. `liamd encrypt-log` no longer needs `[encryption]`. Back the key up with
  `liam key export`. See [Backing up the key](docs/operations/backup.md).
- **Breaking:** the local generation model is removed, and with it llama.cpp from the daemon. LIAM now holds one
  model, the arctic embedder. The model was Qwen2.5 1.5B on llama.cpp, and its last jobs were local summaries and
  counting tokens for `clusters`. The daemon is smaller and builds without the vendored C++ code, with no Metal or
  GPU build path. What to do:
  - Delete the `[llm]` section from `liam.toml`. An old `[llm]` section is accepted and ignored, and the daemon
    logs one warning at start.
  - Summaries are no longer written by a model. See Added for the sentence writer that replaces it.
  - `liam devices` is removed, because nothing chooses a device any more: the embedder runs on the CPU. The
    `docs/reference/devices.md` page is gone with it.
  - `liam setup` downloads the arctic embedder, the only model.
  - `~/.liam/models` may hold the folder `models--Qwen--Qwen2.5-1.5B-Instruct-GGUF`, the old generation model.
    LIAM no longer reads it, and you may delete it. The same goes for the GGUF file of the old extraction model.
    Keep the embedder's own folder. LIAM deletes nothing itself.
  - `clusters` cuts its listing at 3,276 characters instead of a tenth of `llm.context_tokens` counted in model
    tokens. A very large listing can show a different number of clusters, and still never fewer than one.
  - Consolidation runs no longer record an LLM identity, so a run is no longer refused for a changed generation
    model. A saved run that still holds the old field loads.
  - Summaries the local model already wrote stay stored and the `summaries` tool still returns them. They are
    rewritten as extractive summaries, see Added.
  See [ADR 0019](docs/adr/0019-remove-the-local-generation-model.md).
- Entity pages are built from the stored sentences of an entity without a model, and `timeline` shows them as
  before. A page lists the entity's memories oldest first with their dates, drops near duplicates and keeps at
  most four lines, so it cannot state a fact no memory states. `recall` is unchanged: it still returns recorded
  memory only, because a written page is not indexed for text or vector search. A store that indexed model-written
  pages drops them from the text index once, when it opens. Pages the old model wrote are ignored (`timeline` shows no text for them) and rebuilt by the
  maintenance tick, a few per tick, which also closes any extra live page of the same entity. A scoped entity's
  page is built only from memories inside its scope. Two faults the pages exposed are fixed: a written page is
  now superseded when the entity is rebuilt, where it used to leave a second live row, and the consolidation
  probes no longer draw pages or summaries. What to do: delete `gc.full_synthesis_mention_threshold` and
  `gc.full_synthesis_max_new_tokens` from `liam.toml`. An old line for either is ignored and logs one warning at
  start. See [ADR 0018](docs/adr/0018-build-entity-pages-without-a-model-and-show-them-in-timeline.md).
- **Breaking:** the `ask` tool is removed. In strict mode `ask` ranked recorded memory like `recall` and added a
  written answer. In infer mode, its default, it also ranked entity pages and summaries beside recorded memory.
  Use `recall` for recorded memory: it returns recorded memory only, as it did before, and the calling agent
  writes its own answer. Entity pages are now read through `timeline` and summaries through `summaries`; no
  query ranks them any more. There was no `liam ask` command to remove. `ask_sufficiency_check` is removed too:
  an old line is ignored and logs one warning. `ask_timeout_secs` stays, now bounding one batch of entity-page
  builds.
  The `ask_latency_*` metrics and the `synthesis_unavailable` degraded reason are gone, and `recall` no
  longer lists `synthesis_unavailable` in its output schema, which it never produced. The recall bench no
  longer measures recall during an `ask`. See [ADR 0017](docs/adr/0017-remove-the-ask-tool.md).
- **Breaking:** the embedder is now Snowflake arctic-embed-m-v2.0, an int8 ONNX model on the CPU (311 MB, cut
  to 384 dimensions), and the only one. Any other `embedder.model`, for example `Qwen/Qwen3-Embedding-0.6B` or
  `BAAI/bge-m3`, stops `liamd` and `liam` at start with a message that names the value and says to delete the
  line. `liamd` refuses a store built with another embedder until `liam rebuild`, see Upgrading. Arctic matches or beats
  Qwen3 on English, Portuguese and Spanish and is weaker on Arabic and Chinese. Removed with the other embedders:
  the `embedder.device` key (an old `device` line is ignored and logs one warning), the `cuda` build feature and
  the candle dependency. See [ADR 0016](docs/adr/0016-arctic-is-the-only-embedder.md).
- `liamd` now tightens the files it owns inside `~/.liam` to owner-only (0600) when an older start left them
  wider: the sidecars named after the database, the log's WAL and Parquet files, `log.id`, `log.lock`, the key
  registry, and the snapshot files. It runs at start, and `liam rebuild`, `liam consolidate`, `liamd delete`
  and `liamd encrypt-log` do the same when they finish, so `liam.db` is no longer left at 0644 after a
  rebuild. The other files are only touched inside `~/.liam`. The database and its `-wal` and `-shm` files are
  narrowed at any path, because the user pointed the tool at them, for example with
  `liam rebuild --database /elsewhere/copy.db`, and that holds even when `HOME` is unset. Symbolic links and
  files with other names are left alone, and a hard link is narrowed like any other file the same user owns.
  `liam.toml` is never changed; it holds no secrets.
- `liam rebuild` uses `database_path` from the config when `--database` is not given. The flag still overrides it.
  Before it opens the store it prints the database it will rebuild and the embedder it will re-embed with.
- The `liam rebuild` report now says `embeddings: re-embedded N nodes and summaries with MODEL at D dimensions`
  instead of `N restored`. The warning about GC sweeps that are not in the log is now printed only when the
  database already holds rows that the rebuild will replace, and it says what to do about it.
- An MCP call that leaves out a required field now gets a message that names the field, for example
  "remember needs the field kind, the kind of memory. The common kinds are decision, fact, symbol, episode, but
  any label is stored", instead of the raw
  `failed to deserialize parameters` text. What the tools accept is unchanged.
- `liamd` now logs one info line before it downloads a model that is not in the cache, naming the model, the
  directory and, where known, the size, and pointing to `liam setup`. It checks for the files the model loads, in `HF_HOME` when that is set, so a download that was
  interrupted gets the notice again. Nothing is logged when the files are already there.
- A clean shutdown no longer waits up to 3 seconds and logs `compaction was still queued at exit`. Closed
  segments that were not compacted yet stay as WAL files, and the next start compacts them. A compaction that
  is already running still gets up to 3 seconds to finish.
- A socket path longer than the platform limit is refused before anything is created, with a message that gives
  its length and the limit and says to set `socket_path` to a shorter path.
- The warning about a relative `socket_path` now prints the path and the directory it resolves against instead
  of an empty `dir=`.
- The refusal for an embedder mismatch is now a few short sentences: what differs, the `liam rebuild` command,
  and what happens if you do nothing. It is still one log event.
- Errors from the store, the log and the models now keep their underlying error as a source. The
  store can report a busy or locked database apart from other engine failures, and the dedup step logs one
  warning when embedding fails.
- The toolchain is pinned to Rust 1.99.1 in `rust-toolchain.toml`, CI installs it from that file, and the
  workspace declares a minimum Rust version of 1.89.
- A store with data and no `<database>.embedder.json` now counts as holding the vectors of the default from before fingerprints,
  `Qwen/Qwen3-Embedding-0.6B` at 768 dimensions, instead of the configured embedder's. Under arctic at
  384 dimensions, `liamd` refuses it with a message that names `liam rebuild`.
- The embedder fingerprint records an ONNX model under its canonical id, so `embedder.model` spelled in another
  case no longer reads as a change of embedder.
- **Breaking:** the reranker is removed. `recall` returns candidates in store order, which is what
  the default setting already gave. A `[reranker]` section in `liam.toml` is ignored and the daemon logs one
  warning at start, so you can delete it; the `rerank_*` degraded reasons and the `stage_rerank_*` metrics are
  gone. On 10,000 passages the best reranker gained 0.05 nDCG@10 but took hundreds of milliseconds to seconds per
  recall and over 1 GB, and no model under 150 MB gained anything significant. A lighter daemon is worth more than that gain.
  See [ADR 0014](docs/adr/0014-remove-the-reranker.md).
- `recall` now sets `isError` when the call fails: the retrieval deadline passes, the store fails, or the
  query is invalid. A cancelled call still returns a normal reply. `recall` now logs a failed embed and
  report `embed_failed` instead of hiding it.
- An embed that gave up waiting for the model no longer queues behind it. A call waits for the model lock before it
  starts the work, so a client that disconnects while waiting leaves no thread behind. A cancel that arrives after
  the call took the lock still runs its embed to the end.
- `recall` now rejects an empty, whitespace-only or NUL-containing query and one over 4000 characters
  with a clear error. Only the first 64 distinct words reach the lexical arm; later words reach only the vector arm.
- `recall` now fetches a wider pool of candidates (twice `k`, at least 16, at most 32) before it cuts to `k`. A `k` over 32 now returns 32, and `k = 0` now returns 1 hit.
- One slow read no longer blocks other clients' reads: each read takes its own connection from the pool and waits for a
  free one when all are busy. A read that is dropped before it finishes now stops its SQLite statement and returns its
  connection to the pool. A cancelled read also stops at its next row. Single-connection stores (in-memory and `file:`
  paths) share one connection with the writer, so they now run one read at a time.
- The `local`, `llama`, `hosted` and `backend-libsql` build flags are removed. Every build now
  includes the arctic embedder, so `cargo install` and `cargo build` need no `--features`.
  The two `test-support` flags remain.

### Removed

- **Breaking:** the local generation model (Qwen2.5 1.5B on llama.cpp) and llama.cpp itself. See the entry in
  Changed and [ADR 0019](docs/adr/0019-remove-the-local-generation-model.md).
- **Breaking:** the `llama-server` extraction sidecar, its GGUF model and its config keys. `liam setup`
  downloads the arctic embedder only. Keys that chose a model stop the config load and name every such key. The
  old extraction tuning keys load with one warning. See [ADR 0020](docs/adr/0020-arctic-is-the-only-model.md).
- **Breaking:** the `ask` tool and the `synthesis_unavailable` degraded reason are removed. Use `recall`. See
  [ADR 0017](docs/adr/0017-remove-the-ask-tool.md).
- **Breaking:** the embedder enable flag. The embedder is always on.
- **Breaking:** the `[hosted]` section and the hosted Anthropic, OpenAI and Gemini providers. A file that still
  sets a hosted key fails to load and the error names every such key.
- `liam devices` and `docs/reference/devices.md`, because the embedder runs on the CPU.

### Fixed

- `recall` ranks cross-language matches better: each search arm now returns only the query's `k` ids before fusion (`recall` sets `k` to the candidate pool, 16 for a recall of 8), so memories deep in both the text and vector arms no longer push out a top vector hit. Cross-language hit@8 on held-out cases rose from 0.438 to 0.917.
- `liamd serve` now catches SIGTERM and SIGINT from the moment its socket exists. Before, a stop sent right after a
  client could connect could end the process without the orderly shutdown, leaving the socket file behind.
- Atomic multi-statement database writes, checkpoints, segment compaction and the stale sidecar sweep now run on
  blocking threads instead of the async runtime's workers, so a wait on a lock no longer stalls other requests or
  their deadline timers. Transactions and single statements stay on the runtime thread, so a cancelled request cannot
  leave the event log ahead of the graph.
- State directories are now created owner-only (0700) and the files `liamd` creates (WAL segments, lock files,
  state files) owner-only (0600), instead of taking the umask. `liamd` and `liam` also set the process umask to 077
  at start, so the database and its snapshots are never wider than their owner, even while the store opens. At start
  `liamd` tightens an existing `~/.liam`, the snapshot directory and the database files that are wider, never through
  a symbolic link or a `..` out of `~/.liam`, and only warns for a directory you pointed it at. The umask applies to the whole process, so a file `liam` writes to a
  path you choose (for example `--vectors-out`) is created owner-only, and child processes inherit it.
- `liamd` now logs one warning at start when `liam.toml` is not found, naming the path and saying that it runs with
  the built-in default config. Before, it ran with mock models and said nothing.
- The daemon now refuses a `gc.episode_retention_days` outside 1 to 36500 and a `gc.interval_hours` outside 1 to 8760
  at config load. Before, `0` days deleted every episode at the next sweep and `0` hours stopped maintenance. A
  maintenance task that ends abnormally is now logged at error level at shutdown.
- Batch embedding with the default embedder failed above 16 texts. The default embedder now embeds one text per
  call, so a text gets the same vector alone or in a batch.
- Consolidation's mention repair now does linear work per run. It used to walk each version chain once per new
  version, so 2,000 versions of one subject took about 60 seconds. They now take under 0.1 seconds, and 12,000 take
  about half a second.
- `liamd` now empties the SQLite write-ahead log at the end of every consolidation run, including a failed one, and at
  a clean stop, unless a reader still holds it. Each connection also sets `journal_size_limit`, so a checkpoint trims
  the file to 64 MiB. Before, the file kept the largest size it had reached until the daemon stopped. See
  [disk and retention](docs/operations/disk-and-retention.md).

### Upgrading

- There is no automatic migration from v0.1. v0.2 does not keep compatibility with v0.1 stores, configs or paths.
  To move on, export what you need from v0.1, then remove v0.1 by hand: run
  `launchctl bootout gui/$(id -u)/dev.protocortex.liamd`, delete
  `~/Library/LaunchAgents/dev.protocortex.liamd.plist`, delete the `liam` and `liamd` binaries (`brew uninstall liam`
  or the files in `~/.local/bin`) and delete `~/.liam`. Then install v0.2 and run `liam setup`. Later upgrades use
  `liam upgrade`. See [Upgrading and uninstalling](docs/operations/upgrading.md#moving-on-from-v01).
- A store built with another embedder or width is refused at start, because the embedder is now arctic at 384
  dimensions (`embedding_dims`). Run `liam rebuild --database PATH` with `liamd` stopped.
- The event schema is now version 7.
- If you build from source or write your own `liam.toml`, add `provider = "local"` under `[embedder]` to keep arctic. A config that names no provider is now model-free.
- Do not delete `<database>.embedder.json` to get past the refusal. The old vectors would stay
  mixed with the new ones.

### Added

- Two producers writing the same `subject` in one scope now each keep a live fact instead of
  the later write replacing the earlier one. Entity pages stay one shared page per subject and
  scope. A scope filter such as `work` also matches `work/...` descendants on read, and a
  `same_as` relation, set through `relate`, makes `recall` follow links between
  entities across scopes.
- An append-only event log (new `liam-log` crate) that the store rebuilds from: `liam rebuild`,
  snapshots and restore, per-key-group encryption, and archive of old partitions.
- Consolidation runs (`liam consolidate`) that extract bitemporal facts with a rules pass,
  link near-duplicate nodes, and roll back a failed run. `facts` reads them
  back by valid and transaction time.
- Summary trees, with `strict` and `infer` reading modes, labelled provenance on every item, and
  a `summaries` tool.
- Utility-based tiering, with a `feedback` tool and result handles, and a cold search arm for
  demoted memories.
- `liam eval retrieval` and a pinned embedder fingerprint.
- `remember` accepts an optional `episode` field, so a client can write several related facts,
  the entities they mention, and the edges between them in one call. Everything in the episode
  lands together, or none of it does. Leaving `episode` out keeps `remember` working exactly as
  it always has.

- `remember` now synthesizes an entity's compiled page from its mentions whenever an episode
  newly links a fresh entity, after the episode itself has already committed. A synthesis
  failure never fails the `remember` call; it's named in the response text instead. Re-mentioning
  an entity that already existed before the call, by handle rather than creating it fresh in the
  same episode, does not yet trigger resynthesis.

- `timeline` MCP tool: given an entity handle, returns its compiled page plus its live mentions,
  most recent first. Accepts an optional `limit` (default 50, max 200); a capped result ends with
  a "(more mentions exist)" trailer instead of claiming an exact total it cannot prove.

- `liamd delete`, which destroys everything held about a subject across the database, the log and
  the caches as a resumable job, and a `delete` tool that only counts what a delete would destroy.
  The `delete` and `consolidate` tools are limited to the producers named in `admin.producers`.
- A `metrics` tool, with alert rules judged after each run and set under `[metrics]`.
- A trust ceiling for the fallback producer, `tiering.unknown_trust_ceiling`, so a writer that
  names no producer cannot outrank a known one.
- Archive of old closed log partitions to `archive.dir`, under `[archive]`. A rebuild reads
  archived partitions. It is on by default, see Added.
### Changed

- License changed from AGPL-3.0-only to Apache-2.0. Applies going forward only; releases already
  published under AGPL-3.0-only keep those terms for anyone who already has them.

- Clustering's staleness check is now one database read instead of two, closing
  a window where a relationship recorded at the wrong moment could leave a
  stale grouping looking current. Recorded as ADR-0002 Amendment 6.

- The garbage collector and cluster maintenance now share the daemon's own store
  connection instead of opening a second one, and a cluster refresh runs after
  every sweep. Recorded as ADR-0002 Amendment 4.

- Deleting a memory now removes its relationships and cluster assignment
  automatically, enforced by the database rather than by each caller. Stores
  created before this are upgraded in place the next time the daemon starts, so
  no action is needed. The upgrade rebuilds two internal tables and runs once,
  so the first start after updating takes a little longer on a large store.

### Fixed

- `embedder.cache_dir` now relocates the embedder's weights. The model lands under its own
  `models--Org--Name` subdirectory of the configured path.

- Garbage collection no longer fails on any store that holds a relationship.
  It deleted memories before the links pointing at them, which the database
  rejects, so the whole sweep aborted. The daemon logged the failure and carried
  on, so old memories were never actually removed and the file kept growing. Any
  store that had ever recorded a memory with a `subject` was affected, because
  updating one leaves a link behind. If your store has been running a while,
  the first sweep after this will remove more than usual.

### Added

- `relate` MCP tool, so a client can record a relationship between two memories
  it already wrote or recalled. Before this, the only edge in the store was the
  `supersedes` link that version history writes, so the graph half of retrieval
  carried no real data and clustering had nothing to cluster. `relate` refuses
  `supersedes`, refuses a self-loop, and refuses an endpoint that is no longer
  live. Asserting the same relation twice is a no-op rather than a second edge.

- `clusters` MCP tool, listing the memory clusters community detection found,
  largest first, in the same `[kind handle] label` shape `recall` uses so a
  handle it prints feeds straight into `relate`. Output is bounded by a budget
  of 3,276 characters rather than a fixed count, and it shows at least one
  cluster. No cluster is ever named by its internal number: that number is reassigned
  on every recompute, so nothing durable would be left to compare it against.

### Changed

- `recall` now prints a handle for each hit, as `[kind handle] label`. An agent
  could read a memory but had no name to pass to anything, so nothing could be
  linked after the fact. The handle is the first 13 characters of the node id,
  and `relate` takes either it or the full id. 13 because a node id is a ULID
  and its first 10 characters are a timestamp, so shorter prefixes collide for
  everything written in the same moment rather than spreading out.
- Community detection ignores `supersedes` edges, so a chain of edits to one
  memory no longer reads as a topic. It also counts a pair of memories once even
  when a client states the relationship in both directions.

### Added

- `remember` accepts `attributes` (a JSON object), `valid_from` (a backdated instant), and
  `confidence`, so a client can write the same shape of fact the store has always been able to
  hold, not just kind, label, and content. `confidence` outside `0.0` to `1.0` and `attributes`
  that is not a JSON object are rejected rather than silently accepted. Recorded as ADR-0004.
- `recall` accepts `as_of`, an epoch-millisecond instant, so a client can query what was
  true at a past moment instead of only now. Recorded as ADR-0004.

### Changed

- `recall` now shows `confidence` and `attributes` on a hit when either was set to
  something other than the default, as trailing lines after the memory's content. A hit with
  neither set renders exactly as before. Recorded as ADR-0004.

## [0.1.1] - 2026-08-22 [pre-release]

First release with a published artifact. macOS on Apple Silicon only.

### Added

- `ask` MCP tool, which writes an answer from retrieved evidence instead of
  returning raw hits. A separate yes/no pre-pass decides whether the store holds
  enough to answer at all, so it refuses instead of inventing. Answers are bounded
  by one deadline and trimmed to the model's context budget.
- Local text generation through llama.cpp. GGUF architecture is read from the file,
  so qwen2, qwen3, gemma, llama, mistral and phi3 all load. Metal comes from the
  macOS target and needs no flag. CUDA is opt-in behind `--features cuda`.
- `liamd serve`, a Unix socket listener, so several local clients share one store.
  `liamd proxy` bridges a client's stdio to it. Reads run concurrently through a
  pool with an explicit write lock.
- launchd socket activation. The socket outlives the daemon, so the first client
  connection starts it and a crash costs one reconnect.
- Producer attribution. Each node records which client wrote it, mapped from the
  MCP handshake through `[producers.clients]`.
- `liam`, a command line tool separate from the daemon. `liam fetch-models`
  downloads and loads the models your config names, so the first daemon start is
  not also the first download. Loading is deliberate: a truncated file downloads
  fine and only fails when something reads it.
- `packaging/install.sh`, which installs both binaries, writes a config if you
  don't have one, fetches models, then registers the launchd agent. Safe to re-run.
- A grounding eval for `ask`, measuring how often a local model answers from the
  evidence it was given.

### Changed

- Release artifacts build with `local,llama` and ship a config with real providers.
  Earlier builds shipped mock defaults, which start cleanly and then return random
  vectors from `recall` and invented answers from `ask`.
- Release tarballs are named `liam-` rather than `liamd-`, since they carry two
  binaries and an installer.
- The database defaults to `~/.liam` instead of the working directory.
- Declared license corrected to AGPL-3.0-only.
- The daemon refuses to start when the config names a provider the binary lacks,
- The default `read_pool_size` is 2, not 4, and each database connection keeps at most 512 KiB of page cache, so `liamd` holds less memory.
  rather than falling back to a mock and logging to a stderr nobody reads.

### Fixed

- FTS5 queries no longer abort on raw punctuation. A question mark or apostrophe
  used to kill the whole hybrid query.
- Prompt injection defences for `ask` across the evidence and chat layers, plus a
  grounding gate on the output.
- The KV cache is cleared on every generation call. Qwen3 models don't reset
  themselves and were answering from stale keys.
- `kind` and `scope` filters apply to graph-expanded neighbours, which previously
  slipped past them.
- `embedder.cache_dir` and `llm.cache_dir` are tilde-expanded. Left raw, a real
  build downloaded gigabytes into a directory named `~`.
- launchd no longer starts the daemon at load time, and points it at a writable
  working directory. It used to start at `/`, which is read-only, so every spawn
  died on the store lock file.

### Known limitations

- `embedder.cache_dir` places the reranker only. The Qwen3 embedder weights always
  land in `~/.cache/huggingface/hub`, because fastembed's loader builds its hub
  client without a cache directory and hf-hub's default reads no environment
  variable. Neither `FASTEMBED_CACHE_DIR` nor `HF_HOME` moves them. This also blocks
  a bundle artifact with weights included, so fetch-on-install is the only route.
- Linux and Intel macOS aren't built or tested.

## [0.1.0] - 2026-07-31 [pre-release]

Baseline tag on the rename from protocortex to LIAM. No artifact was published for
this version, and it predates local generation, the socket transport, and a working
release workflow. It's kept as a historical marker.
