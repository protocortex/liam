# The event log

[Back to the docs index](../README.md)

Every write goes into an event log before it reaches the database, so the
database is a projection of the log. `liamd` opens the log at startup, before
it serves anything, and replays any event the database has not applied yet, such
as one left by a crash between the two. The maintenance tick does the same
before each sweep.

The log lives in `log.dir`. The default config sets it to `~/.liam/data/log`,
beside the database at `~/.liam/data/liam.db`. With `log.dir` unset, the log is
`<database stem>.log` beside the database. Back it up with the database: it is the source of truth that `liam rebuild` reads.

Old partitions move out of `log.dir` into `archive.dir`, and the log is not
complete without them, so back that directory up too. The default, `archive`,
sits beside the database. When the archive is inside the directory that holds
`log.dir`, you can move or restore that directory as a whole. When it is
elsewhere, restore it to the same path. Moving only `log.dir` to another parent
loses an archive that was inside the old one, so move the two together. A scan
that cannot reach a partition names the path it looked at.

`liamd` compacts each closed WAL segment into a Parquet file in the background
and finishes the ones a crash left behind at startup. A segment is closed by the
first write after it reaches `log.wal_segment_max_bytes` or
`log.wal_rotate_interval_secs`, so an idle daemon keeps its last segment open.

One writer owns the log directory at a time. A second `liamd`, or a `liam
rebuild` while `liamd` runs, fails at once with an error naming the directory.
The lock needs a filesystem with advisory locks, so keep the log on a local disk.

If the log is poisoned, which a failed disk write does, `liamd` logs `the event
log is poisoned; restart liamd to replay it` at error level and exits with a
failure. Restarting replays the log into the database.

`liam rebuild [--database PATH] [--log-dir DIR] [--force]` recreates the nodes and
edges from the log and checks the result against it, row by row. It needs the
store to itself, so stop `liamd` first. The log directory is `--log-dir`, else
`log.dir` from the config, else the default beside `--database`.

Vectors stored before documents and queries were embedded separately carry the
`query: ` prefix on documents too. After upgrading, run `liam rebuild --database
PATH` once: it clears the stored vectors and re-embeds every live node as a
document, which makes the store consistent.

## Upgrading a database that predates the log

The first start with the log copies every row the database already holds into
the log, nodes first, then edges. Writes are refused with `BackfillRequired`
until the copy is done, and since the daemon runs it before serving, clients see
nothing but a slower start on a large database. The cost grows with the number
of rows: the copy is one log write per row, so expect minutes for millions of
rows. A client that connects while it runs can time out, so retry once the
daemon logs `backfill completed`. The log reports `logged/total` at every saved
resume point. An interrupted copy resumes where it stopped, and a database that
is already logged is not copied again.

## Mentions on a new version

When a new version supersedes a row, the row's `mentions` links move to the new
version in the same write. The link on the old version is closed, so a read as of
an earlier time still finds it. The `supersedes` record asks for the move and no
record is written per link, so a replay or a rebuild makes the same move. A
record from an earlier version does not ask for it and replays as before. An
older build reads the newer record and leaves the links where they were.

## Quarantined events

When replay refuses an event, the daemon appends a `Quarantined` record that
cancels it and carries the reason, and keeps the reason in the store's
`log_quarantine` table. A store restored from a snapshot, or rebuilt from the
log, gets the row back from that record. A log written before this record
existed holds a plain `Voided` record instead, which has no reason, so a replay
skips the event and recreates no row. Schema version 7 adds the record; a build
that reads only version 6 refuses a log that holds one.

## Entity pages

An entity page quotes memories of other subjects. Its row is sealed under the key
of its entity, and its text and the list of events it quotes are sealed as a second
row under a key of their own. Deleting a quoted subject destroys that key, so the
page reads back as an entity with no text. Schema version 8 adds the second row; a
build that reads only version 7 refuses a log that holds one.

Each record is stored under the lowest version that can hold it, and it keeps that
version when it is compacted or archived. Only a sealed entity page with text needs
version 8. Every other new record is stored as version 7, so an older build can
still read a log until the first such page is written to it.

## Refused at open

The database remembers which log it belongs to. If you delete the log directory
and keep the database, `liamd` refuses to start with an error naming both ids,
because a fresh log would not hold the rows the database has. Restore the log
directory, point `log.dir` at it, or rebuild from a log that holds the rows.
