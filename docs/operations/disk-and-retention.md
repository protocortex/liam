# Disk and retention

[Back to the docs index](../README.md)

Run `liam stats` to see how much disk a store uses. It prints four lines, each
in bytes and each equal to the size of the files on disk:

- `db`: the database file.
- `wal`: the open and closed WAL segments (`.wal`) in the log directory.
- `log`: the compacted segments (`.parquet`) in the log directory.
- `archive`: every file in the `[archive]` directory. It is zero when no
  archive is configured.

A missing directory counts as zero, so the command succeeds on a store that has
not written anything yet. It reads file sizes only and works while a daemon runs.

## Growth

The measured rate is about 1 GB per 270,000 writes. Use it to size the disk for
a workload: 2.7 million writes need roughly 10 GB before archiving.

Nothing is deleted by retention. Archiving moves closed log partitions to the
`[archive]` directory, so the total across `log` and `archive` keeps growing.
See [garbage collection](garbage-collection.md) for how swept rows are recorded.
