# Deleting a subject

[Back to the docs index](../README.md)

LIAM can forget a subject. The log is sealed by default: each row
is encrypted under a key for its subject, and the keys are wrapped by a master
key. A plaintext log is not opened until `liamd encrypt-log` seals it. Deleting a subject destroys its keys, removes what was derived from its
rows (summaries, facts, cache entries, tier and usage rows, ranking log rows, snapshots), and
scrubs the database. The data stays unreadable even where a copy of the log
remains.

The page of another entity can quote the subject. A delete takes the text out of
every such page, old versions included. The entity keeps its row, its links and its
other mentions, and the daemon writes the page again from the memories that are
left at its next maintenance run. A memory that someone recorded about another
subject is not a page. It stays, even if it names the deleted subject.

The subject's name goes too. The job file holds it only until the log has been
scanned. The job then drops each line of the daemon log, and of its rotated files,
whose `subject` or `entity` field is that name. Earlier versions of `liamd` wrote
names only in those two fields.

At `log_filter = "debug"` or lower, the MCP library also logs whole requests and
responses, with the text of the memories in them. The job drops each of those lines
that holds the name anywhere, whatever else is in the line. A line that holds text
about the subject but not its name stays, such as a recall result that does not name
it. If you ran `liamd` at that level, delete the daemon log and its rotated files
yourself.

Only `liamd delete` destroys data, and it needs the daemon stopped. The `delete`
tool is a dry run: it counts what a delete would destroy, store by store, and
changes nothing.

```sh
liamd delete --subject alice           # the counts, nothing changes
liamd delete --subject alice --yes     # start the job
liamd delete --status                  # job ids and states, never subjects
liamd delete --resume                  # finish every open job
liamd delete --cancel JOB              # only before a key was destroyed
```

A job has `deletion.deadline_days` to finish. It is warned about at 80 percent
of that time and alerted at the deadline (the `deletion_backlog_age_days`
metric). The daemon finishes open jobs when it starts, and refuses to start if
one cannot finish, because rows of a half-deleted subject would otherwise be
served.

A delete removes every snapshot of the database, because each one holds the
deleted rows:

- **Consolidation snapshots.** If a consolidation run was interrupted, the delete
  ends that run where it stopped. The steps it finished stay, and the next run
  starts fresh. If a rollback was interrupted, the delete refuses, because the
  rollback needs its snapshot. Start `liamd` once: it finishes the rollback, then
  runs the open delete job. Only folders of the database you delete from go, and only
  the snapshot files in them. A folder that 0.2.0 or earlier made outside the default
  snapshot directory, or one that names a database that is no longer there, is kept
  and named like an upgrade copy of unknown origin. Delete it yourself if it is a copy
  of this database.
- **Upgrade copies.** The `upgrade-snapshot*` and `upgrade-failed*` folders in
  `~/.liam` go too, when they are copies of the database you delete from. After a
  delete you cannot go back to the older version by hand. A copy names its database
  in its `database-path` file. Copies made by 0.2.0 or earlier have no such file, so
  a delete removes them only if your database is the default one,
  `~/.liam/data/liam.db`. A copy of another database stays. When `liamd` cannot tell
  whose copy a folder is, it keeps the folder and names it in the log, in the output
  of the delete and in `liamd delete --status`. Delete it yourself if it is a copy
  of this database. If `HOME` is not set, `liamd` cannot find these folders and logs
  a warning. Delete them yourself then.

What to know before you rely on it:

- Backups and cloud-synced copies of the database are out of reach. A copy made
  before a delete still holds the old pages.
- Losing the master key or the key registry (`keys.registry` in the log
  directory) loses all log content. There is no escrow. Make a recovery copy of
  the key with `liam key export`, as [Backing up the key](backup.md) says.
- Versions up to 0.2.0 sealed a page's text under its entity's key. The first
  `liamd delete --yes` gives each of those pages a key of its own, in the log and in
  the archive. A copy of the log made before that still opens the old pages with the
  entity's key.
- A delete does not recognise a page that was logged before event log schema
  version 3, because those records do not say that a row is a page. If such a page
  quotes the subject, its text stays. Delete the page's own entity to
  destroy it.
- A subject deleted with 0.2.0 or earlier can still be quoted in other entities'
  pages. Its keys are gone, so a second delete of that subject finds nothing.
- A client name is a claim, not an authenticated identity. `[admin].producers`
  guards against mistakes, and any client that claims an admin name can read the
  dry-run counts.
- An edge body is sealed under its source subject's key. Deleting only the
  destination subject does not make it unreadable.
- On Linux there is no keychain. A `0600` key file beside the data gives little
  protection against a local reader.
- Dedup applies within a key group. A subject that changed names across versions
  needs each name deleted.
- `secure_delete` lowers the risk that freed pages keep text, and does not
  remove it on an SSD or a copy-on-write file system.
- Only episodes expire by age, after `gc.episode_retention_days`. Facts, entities
  and their old versions stay until you delete the subject.

`liamd encrypt-log` seals an existing plaintext log in place, with the daemon
stopped.

## Archive

With archiving on (the default), a closed log partition whose newest event is older
than `after_days` is copied to `archive.dir` as zstd, checked, and removed from
the log directory. Nothing is deleted. A rebuild or a catch-up reads archived
partitions, and one that was archived and then lost fails with an error naming
the partition instead of rebuilding a store with a hole in it. Sealed bodies
barely compress, so zstd saves little on an encrypted log. The 90 days and
level 3 are starting values, not measured.
