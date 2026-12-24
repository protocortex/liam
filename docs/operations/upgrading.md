# Upgrading and uninstalling

[Back to the docs index](../README.md)

## Upgrade

```sh
liam upgrade
```

What happens depends on how you installed liam.

**Script install.** `liam upgrade` takes the setup lock first and holds it for the whole run, so a setup or an uninstall waits until the upgrade ends. It looks up the latest release and asks before it downloads. `--yes` skips that question. Then it:

1. downloads the release archive and checks it against the release's
   `SHA256SUMS`;
2. stops the launchd job;
3. snapshots the store, which needs free disk space of twice the database size;
4. swaps in the new `liam` and `liamd`, keeping the old ones as `.prev` files;
5. migrates the store with the new binary, and pins `provider = "local"` in a config that names no provider when the store was built with arctic, so an upgrade keeps your embedder;
6. starts the job again and waits until the daemon answers.

### When the new daemon does not become ready

If the daemon does not answer within 30 seconds of its start, `liam upgrade` goes back
to the old version by itself and keeps the memories that the new daemon wrote:

1. It checks that the snapshot is whole and that both `.prev` binaries are there.
2. It stops the job and copies the current database, event log and key registry to
   `~/.liam/upgrade-failed-<time>`.
3. It restores the database from the snapshot, then the old binaries. The current event
   log and key registry stay.
4. It starts the old daemon, which replays the newer records from the event log. It
   gets 120 seconds to answer.
5. If the old daemon does not become ready on that log, for example because the new
   release changed the log format, it copies the log once more and restores the one
   from before the upgrade too. What the new daemon wrote is then only in the saved copy.
   That log also brings back data that was deleted since the snapshot, so liam reopens
   those delete jobs, and the old daemon runs them again before it serves. The report and
   `liam doctor` list each job id with its `liamd delete --resume <id>` command. After
   the start, check them with `liamd delete --status`. A snapshot taken by 0.2.0 or
   older does not say how far each job was, so liam runs every older job again. That
   destroys only what the job had already found.
   A delete that you cancelled after the snapshot may come back as failed. The old daemon
   then does not start until you run the `liamd delete --cancel <id>` command in the report.

The command exits with an error that starts with `UPGRADE FAILED`. It says how the
upgrade ended, the cause, what happened to the newer memories, where the saved copy
is and what to do next:

| The first line ends with | Meaning |
| --- | --- |
| `Rolled back to <version>.` | The old version runs, on the event log the new one wrote to. If it refused some records, the report says how many. |
| `Rolled back to <version>, without the memories written after the upgrade.` | The old version runs on its old log. The newer memories are only in the saved copy. |
| `Rolled back to <version>, but its daemon did not become ready either.` | Both versions fail, so the cause is probably outside liam, such as a locked keychain or a full disk. The newer memories are only in the saved copy. |
| `The rollback to <version> did not finish.` | A step failed. Rerun `liam upgrade` to continue. |
| `liam <version> is still installed.` | Nothing was put back, and the report says why. |

liam keeps the new version when it cannot go back safely: the copy could not be
written, the snapshot or a `.prev` file is missing or damaged, or Homebrew or another
tool owns the binaries. Fix the cause, then rerun `liam upgrade` to finish.
If the release itself cannot start, `liam upgrade` cannot reach a newer one, so rerun
`install.sh` (with the same `--prefix`, if you gave one):

```sh
curl -fsSL https://github.com/protocortex/liam/releases/latest/download/install.sh | sh
```

Until the failure is resolved, `liam doctor` fails its `upgrade` check and prints the
report, and `liamd` logs an error at every start. A later upgrade that works resolves it,
unless the saved copy may hold memories that the store does not. To resolve it yourself, run:

```sh
liam upgrade --clear-failure
```

That deletes no saved copy. A liam that is too old to know this flag also reports nothing;
delete `~/.liam/upgrade-failed.toml` there, so that a later version does not report it.

### When an upgrade is interrupted

- **Before the new daemon is started**, for example when the migration fails,
  `liam upgrade` puts the old binaries, the database and the event log back,
  starts the job and reports the original error. If something kills the run
  there, the next `liam upgrade` or `liam setup` does it. If a daemon, `liam rebuild`,
  `liam consolidate`, `liamd delete` or `liamd encrypt-log` uses the store first,
  the snapshot is not put back.
- **After the new daemon is started**, a killed run is not a failed one. The next
  `liam upgrade` or `liam setup` starts the daemon and finishes the upgrade, and never
  restores the snapshot over newer writes. It rolls back, as above, only when the
  daemon does not become ready then either.
- **During a rollback**, the next `liam upgrade` or `liam setup` continues at the step
  that was cut off. The event log is replaced only after a copy of it is whole on disk.
  Once the replacement has begun, no later run treats the log as the newer one.
- **While a restore is half finished**, `liamd` refuses to start and tells you to
  run `liam upgrade`. A snapshot is only put back over the database it was taken
  of. If your config names another one, the command changes nothing and tells you
  which `database_path` to pass with `liam --config <file> upgrade`.

Release 0.2.0 does not record how far it got. When a newer liam finds the `.prev`
files of an unfinished 0.2.0 upgrade, it assumes that the daemon served, so it
finishes the upgrade and keeps the snapshot.

`liam upgrade` does not start while a delete job is open, because finishing that job
removes the snapshot. Resume or cancel the job first.

### A kept snapshot

A snapshot that may still matter stays in `~/.liam/upgrade-snapshot`. No later run
restores or deletes it. Each `liam upgrade` says why it is there, and an upgrade that
takes a new snapshot moves it to `~/.liam/upgrade-snapshot-kept-<time>`.

| Why it is kept | What to do |
| --- | --- |
| The store may hold writes newer than the snapshot. | Run `liam doctor` and check that your memories are there. Then delete the folder. |
| The store was put back, but the old daemon was not seen ready. | The same. |
| Putting the old version back failed. | Do not delete it. It may be the only good copy. Check the store, or go back by hand. |

After you delete the folder, the next `liam upgrade` forgets about it. `liamd delete`
removes these folders when they are copies of the database it deletes from. It keeps
and names a folder when it cannot tell, and you delete that one yourself.

### The saved copy of a failed upgrade

`~/.liam/upgrade-failed-<time>` holds the store as the new version left it: the
database, the `event-log` folder with the key registry, and `upgrade-snapshot`, which is
the store from before the upgrade. If the old event log went back too, a
`before-old-log-<time>` folder in it holds the log as it was right before that. The log
is sealed, so the copy is only readable with the same master key. `liamd delete`
removes it in the same way as a kept snapshot.

If the report says that the store lacks memories, only a release that reads the
newer log can bring them back. This replaces the store, so what you wrote since the
rollback is lost. Install that release, then:

1. Stop the job, and move the current store aside, as in steps 1 and 4 of
   [Go back by hand](#go-back-by-hand).
2. Copy the database and the log from the saved folder. If there is a
   `before-old-log-<time>` folder, still use the outer one, which nothing but the new
   version wrote to:

   ```sh
   SAVED=~/.liam/upgrade-failed-<time>
   cp "$SAVED"/liam.db* ~/.liam/data/
   cp -Rp "$SAVED/event-log" ~/.liam/data/log
   ```

3. Start the job, and run `liam doctor`. Once your memories are there, run
   `liam upgrade --clear-failure`.

Otherwise, delete the folder once `liam doctor` says that the daemon is ready and your
memories are there. Deleting a subject does not reach it.

### A cancelled delete after a rollback

If the snapshot was taken by 0.2.0 or older, the report can only say that the cancel of a
delete job may be undone. If new memories about its subject are refused, cancel it again:

1. Stop the job, as in step 1 of [Go back by hand](#go-back-by-hand).
2. In `~/.liam/data/liam.db.delete-jobs.json`, find the job by its id and change its
   `"state"` from `"Cancelled"` to `"Failed"`. Use no other state, since the daemon would
   then run the delete.
3. Run `liamd delete --cancel <id>`, then start the job again.

### Go back by hand

Only needed when liam could not go back by itself.
This loses everything written since the snapshot. The paths are those of a script
install with the default config. Change them if you set `database_path` or `[log] dir`.

1. Stop the job, and check that no other `liamd` runs:

   ```sh
   launchctl bootout gui/$(id -u)/dev.protocortex.liamd
   ```

2. Set the folder to go back to. It can also be an `upgrade-snapshot-kept-<time>` folder:

   ```sh
   SNAPSHOT=~/.liam/upgrade-snapshot
   ls "$SNAPSHOT"
   ```

   It must hold one `.db` file, one `.json` file and the `event-log` folder. If one
   is missing, stop here.

3. Put the old binaries back, for each `.prev` file that exists:

   ```sh
   mv ~/.local/bin/liam.prev ~/.local/bin/liam
   mv ~/.local/bin/liamd.prev ~/.local/bin/liamd
   ```

4. Move the current database and event log aside, with the `-wal` and `-shm` files,
   because an old one damages the restored database. Leave the other files there:

   ```sh
   mkdir ~/.liam/before-going-back
   for f in liam.db liam.db-wal liam.db-shm log; do
     [ -e ~/.liam/data/"$f" ] && mv ~/.liam/data/"$f" ~/.liam/before-going-back/
   done
   ```

5. Copy both parts of the snapshot. They belong together, so never copy only one:

   ```sh
   cp "$SNAPSHOT"/*.db ~/.liam/data/liam.db
   cp -Rp "$SNAPSHOT/event-log" ~/.liam/data/log
   ```

6. Remove the upgrade state, so that no later run acts on it, and start the job:

   ```sh
   rm -f ~/.liam/upgrade-state
   launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/dev.protocortex.liamd.plist
   ```

7. Run `liam doctor`. Once the daemon is ready and your memories are there, delete
   the snapshot folder and `~/.liam/before-going-back`.

To keep the current store and only settle a failed restore, do steps 1, 6 and 7
and leave out the rest.

**Homebrew install.** Homebrew owns the binaries, so update them with:

```sh
brew upgrade liam
```

`liam upgrade` on a Homebrew install prints that command and leaves the
binaries alone. It still migrates the store with the version you run, under the
setup lock, and restarts the job. If the migration fails, it puts the store back
first. A restore that something kills is run again by the next `liam upgrade` or
`liam setup`. If the daemon does not become ready after the migration, liam cannot put
Homebrew's binaries back, so it keeps the new version and the snapshot and reports
`UPGRADE FAILED`.

The upgrade checksum protects against a corrupt or truncated download. It does
not protect against a compromised release: the archive and `SHA256SUMS` both
come from the same GitHub release, so someone who controls the release controls
both.

To check that a release was built by this repository's release workflow, verify
its build provenance with the GitHub CLI:

```sh
gh attestation verify liam-<version>-aarch64-apple-darwin-netinstall.tar.gz --repo protocortex/liam
gh attestation verify SHA256SUMS --repo protocortex/liam
```

The attestation is stored apart from the release, so editing the release assets
does not change it. `liam upgrade` does not run this check. It still verifies
the archive against `SHA256SUMS`.

Back up the master key before an upgrade: `liam key export PATH`. See
[Backing up the key](backup.md).

## Check the result

```sh
liam doctor
```

`daemon: ready` means the daemon opened its store and answered. A warning named `arctic` means you opted in to the embedding model and it is still missing or downloading. Recall is keyword-only until it finishes. A warning named `embedder` means the store holds arctic vectors but `provider` is `none`. See [Running LIAM](../getting-started/running.md#check-that-it-works).

## Move the key

```sh
liam key move --to file       # keychain to ~/.liam/liam.key
liam key move --to keychain   # key file to the login keychain
```

Stop `liamd` first. The command copies the key, points `liam.toml` at the new
place, then removes the old copy. Any process that runs as your user can read the
key in both places, so the move changes where it sits, not who can read it.

## Uninstalling

```sh
liam uninstall
liam uninstall --purge
```

`liam uninstall` removes:

- the launchd job and its plist;
- the Claude Code plugin, when `claude` is installed;
- the binaries, for a script install (a Homebrew install keeps them);
- `liamd.sock`, `install.toml`, `models/` and `logs/` under `~/.liam`.

It keeps your data in `data/`, `liam.toml` and the master key, in the keychain or
in `liam.key`. On a terminal it also asks whether to purge, and the default is
No. It warns that a purge cannot be undone. With no terminal it takes No.

`liam uninstall --purge` asks nothing. It also deletes the master key and the
whole `~/.liam` folder. Without the key, no backup of the log can be read, so
export the key first if you may want it back.

On Homebrew, `liam uninstall` leaves `liam` and `liamd` in place. Run
`brew uninstall liam` after it. Run `liam uninstall` first: an MCP client that
starts `liamd proxy` sets liam up again while the binaries exist.

`liam uninstall` refuses a `HOME` that is not your real home folder, so a test `HOME` cannot delete real data. When `~/.liam` is already missing, it still removes the launchd job, and with `--purge` it still removes the key.

Running either command again is safe.

## Moving on from v0.1

v0.2 does not migrate v0.1 stores, configs or paths. There is no automatic
upgrade. To move on:

1. Export what you need from v0.1, for example with your MCP client's `recall`
   and `facts` tools. v0.2 starts with an empty store.
2. Remove v0.1 by hand. `liam uninstall` does not exist in v0.1.
   1. Stop the job: `launchctl bootout gui/$(id -u)/dev.protocortex.liamd`.
   2. Delete `~/Library/LaunchAgents/dev.protocortex.liamd.plist`.
   3. Delete the binaries. For Homebrew run `brew uninstall liam`. For a
      script install, delete `liam` and `liamd` from `~/.local/bin`.
   4. Delete `~/.liam`. If you turned on encryption in v0.1, also delete its
      keychain item: `security delete-generic-password -s liam -a log-master-key`.
3. Install v0.2 as described in [Install](../getting-started/install.md).
