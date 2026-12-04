# Disk and retention

[Back to the docs index](../README.md)

Run `liam stats` to see how much disk a store uses. It prints four lines, each in bytes and each equal to the size of the files on disk:

- `db`: the database file and its shared-memory index (`-shm`).
- `wal`: the SQLite write-ahead log (`-wal`) beside the database.
- `log`: the event log segments (`.wal`) and compacted partitions (`.parquet`) in the log directory.
- `archive`: every file in the `[archive]` directory. It is zero until the first partition moves.

A missing file or directory counts as zero, so the command succeeds on a store that has not written anything yet. It reads file sizes only, so it works while a daemon runs.

`log` and `archive` count only the files directly in their directory. The `log_bytes` and `archive_bytes` metrics sum whole directories, including subdirectories and the partition manifest, so they can read higher.

## Growth

Plan for about 1 GB per 270,000 writes. No recorded benchmark backs this figure, so check it against `liam stats` on your own workload. At that rate, 2.7 million writes need roughly 10 GB before archiving.

## Retention

Retention deletes episode rows older than `gc.episode_retention_days`, which defaults to 30 days. Each sweep is recorded in the log before its rows are deleted, so a rebuild does not bring them back. See [garbage collection](garbage-collection.md).

Retention does not shrink `log`. The tombstones a sweep writes add to the log.

## Archive

Archiving is on by default. It moves closed log partitions out of the log directory into `[archive] dir`, which is `archive` beside the database unless you set another path. A partition moves once its newest event is `[archive] after_days` old, which defaults to 90 days. The directory is created on the first run. A sealed log stays sealed in the archive: the archived partition holds the same encrypted records. Each partition is rewritten with zstd, checked against the original, and listed in the manifest before the original is removed from the log directory. The archive keeps every partition it has moved, so the total across `log` and `archive` keeps growing with writes.

An old `liam.toml` that still sets `archive.enabled` loads with one warning, and the key is ignored. Delete it.
