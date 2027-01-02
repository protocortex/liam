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

Plan for about 1 GB of database per 270,000 writes. A stress test on 2026-11-11, with 6 writers and 4 readers for 50 minutes, measured about 3.7 MB of database per 1,000 writes, and the event log grew from 1.1 MB to 54 MB. Check the figure against `liam stats` on your own workload. At that rate, 2.7 million writes need roughly 10 GB before archiving.

## Retention

Retention deletes episode rows once both their `valid_from` and the time they were written are older than `gc.episode_retention_days`, which defaults to 30 days. Set `gc.expire_episodes = false` to keep every episode. Each sweep is recorded in the log before its rows are deleted, so a rebuild does not bring them back. See [garbage collection](garbage-collection.md).

Every store uses SQLite's incremental auto-vacuum mode. With `gc.reclaim` on, the default, each sweep runs `PRAGMA incremental_vacuum`, which hands the pages the sweep freed back to the file system, so `db` shrinks after a sweep. While something else is reading the database, the file shrinks at a later checkpoint instead. Sweeps need no full `VACUUM`, which would rewrite the whole file. Old versions of facts and entities free no pages, because nothing deletes them.

A database that an earlier version made has auto-vacuum off, so it cannot shrink. The first command that opens it, usually `liamd` at start, rewrites it once with a full `VACUUM`, unless it is over 256 MiB. A larger one logs a warning and stays as it is, because the rewrite would delay the start. Keep free space of about its size in the temporary directory, and the same again beside the database for the write-ahead log. If the space runs out, or the process stops part way, the database stays as it was. A failed rewrite logs a warning, the store works as before without shrinking, and the next start tries again.

The ranking log is in the database file, not in the event log. It keeps at most `ranking.log_retention_days` of recalls and `ranking.log_max_rows` rows, and pruning removes whole recalls. See [ranking](../concepts/ranking.md).

Retention does not shrink `log`. The tombstones a sweep writes add to the log.

A new version of a fact or entity closes the old version and keeps it, because `recall` with `as_of`, `facts` with `believed_at` and the fact history read old versions. Only [deleting a subject](deleting-a-subject.md) removes them, and no setting limits them. In the 2026-11-11 stress test, old versions made up 50,611 of 81,235 facts. Episodes are the exception: retention removes an old episode whether or not a newer version replaced it.

## Write-ahead log

SQLite writes new data to `liam.db-wal` first and copies it into `liam.db` at a checkpoint. After a checkpoint, SQLite trims the file to at most 64 MiB. During a consolidation run, the file also grows with every write that lands while the run copies the database for its snapshot. At the end of every run, including a failed one, and at a clean stop, `liamd` tries to empty the file. When a reader still holds it, `liamd` logs a warning and leaves the file for the next run or the next stop.

To copy the database, stop `liamd` first. If `liam.db-wal` is then missing or empty, `liam.db` alone is a complete copy. Otherwise, for example after a crash, a `SIGKILL` or a stop that logged a warning about the write-ahead log, copy `liam.db` and `liam.db-wal` together.

## Archive

Archiving is on by default. It moves closed log partitions out of the log directory into `[archive] dir`, which is `archive` beside the database unless you set another path. A partition moves once its newest event is `[archive] after_days` old, which defaults to 90 days. The directory is created on the first run. It may hold other files, or the archive of another log: `liamd` never replaces one, and adds a number to the name of a partition when the name is taken, as in `00000000000000000000.1.parquet`. A sealed log stays sealed in the archive: the archived partition holds the same encrypted records. Each partition is rewritten with zstd, checked against the original, and listed in the manifest before the original is removed from the log directory. The archive keeps every partition it has moved, so the total across `log` and `archive` keeps growing with writes.

An old `liam.toml` that still sets `archive.enabled` loads with one warning, and the key is ignored. Delete it.
