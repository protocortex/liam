# Upgrading from v0.1

[Back to the docs index](../README.md)

`liam upgrade` moves a v0.1 store to v0.2. It encrypts the event log, rebuilds the
database on the arctic embedder and checks the result. `liamd` refuses to start on a
v0.1 store that is still plaintext, and the refusal names this command.

## Steps

1. Install the new binaries. `install.sh` keeps your `liam.toml` and migrates it with
   `liam upgrade --config-only` before it fetches models. That step keeps your old
   file as `liam.toml.v0.1.bak`, removes the keys v0.2 no longer accepts and reports each
   one. It does not touch the store. Comments in `liam.toml` are not kept in the new
   file, so read them in the `.bak` copy.
2. Run `liam upgrade`. It asks before it rewrites anything, then:
   1. stops the `liamd` launchd job and takes the store lock;
   2. reads the master key, so a locked keychain stops it before any file changes;
   3. checks that the disk has twice the store's size free;
   4. copies the database and the log to `~/.liam/backup-v0.1/` and checks every file
      by size and hash. The copy is made in a partial directory and renamed into place
      once, so `backup-v0.1/` is either complete or absent;
   5. writes `upgrade-v0.2.marker` beside the database;
   6. rewrites `liam.toml` through a temporary file;
   7. encrypts the log, one partition at a time;
   8. rebuilds the database from the encrypted log with the configured embedder;
   9. runs the `liam doctor` checks;
   10. removes the marker and starts `liamd` again.
3. Run `liam doctor` whenever you want to check the store again.

`--yes` skips the first question. `--no-launchd` leaves the launchd job alone, for a
`liamd` you run another way. Stop it yourself first: the store lock refuses the
upgrade while a daemon holds it.

## The plaintext backup

The backup in `~/.liam/backup-v0.1/` is plaintext, so it holds your memory readable by
anyone who can read the file. `liam upgrade` keeps it by default. After `liam doctor`
passes, it asks a separate question, whether to delete the backup. Only a yes deletes
it. `--yes` does not answer that question. Keep the backup until you have used v0.2
for a while, then delete the directory yourself. A later `liam upgrade` on the
upgraded store asks the same question again, default no, and a yes deletes it.

Back up the master key too: `liam key export PATH`. See [Backing up the key](backup.md).

## Running it again

The command is safe to rerun.

- On an upgraded store with a current config it prints `nothing to upgrade` and
  changes nothing, except that it asks whether to delete a backup that is still there.
- If a run stopped part way, `upgrade-v0.2.marker` is still there. The next run
  resumes. It never makes a second backup and never overwrites `backup-v0.1/`. If the
  earlier run stopped `liamd` and never started it again, the next run starts it.
- A failed run starts `liamd` again and releases the store lock. The plaintext copy in
  the backup is untouched.

## When something fails

| Message | What to do |
|---------|------------|
| `not enough free space` | Free space on the volume that holds the store, then rerun. Nothing was changed. |
| `keychain is locked` | Unlock the login keychain with `security unlock-keychain`, then rerun. Nothing was changed. |
| `the backup ... was not kept` | The copy did not match its source. Check the disk, then rerun. Nothing was changed. |
| `the rebuild failed` | Read the cause above it. If it asks for `--force`, run `liam rebuild --force`, then rerun `liam upgrade`. |
| `liam doctor found problems` | Fix what the check names, then rerun. The backup is kept. |

## Recovering

To go back to v0.1, stop `liamd`, move the current `liam.db*` files and the log
directory aside, copy the contents of `~/.liam/backup-v0.1/` back into `~/.liam/`, and
restore `liam.toml.v0.1.bak` as `liam.toml`. Then install the v0.1 binaries.

A log that already holds sealed records from an earlier opt-in is not touched by
`liam upgrade`. Seal the rest of it with `liamd encrypt-log`.
