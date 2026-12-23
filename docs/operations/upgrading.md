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

### When an upgrade fails or is interrupted

`liam upgrade` restores the snapshot only while no daemon can have written to the
store since it was taken.

- **Before the new daemon is started**, for example when the migration fails,
  `liam upgrade` puts the old binaries, the database and the event log back,
  starts the job and reports the original error. If something kills the run
  there, the next `liam upgrade` or `liam setup` does it. If a daemon, `liam rebuild`,
  `liam consolidate`, `liamd delete` or `liamd encrypt-log` uses the store first,
  the snapshot is not put back.
- **From the start of the new daemon on**, nothing goes back by itself. If the
  daemon does not answer within 30 seconds, the command fails and keeps the new
  binaries, the `.prev` files and the snapshot. Run `liam doctor`, fix what it
  names, then rerun `liam upgrade` to finish. Until the daemon is ready, each run
  fails the same way and removes nothing.
  If the release itself cannot start, `liam upgrade` cannot reach a newer one, so
  rerun `install.sh` (with the same `--prefix`, if you gave one):

  ```sh
  curl -fsSL https://github.com/protocortex/liam/releases/latest/download/install.sh | sh
  ```
- **While a restore is half finished**, `liamd` refuses to start and tells you to
  run `liam upgrade`. A snapshot is only put back over the database it was taken
  of. If your config names another one, the command changes nothing and tells you
  which `database_path` to pass with `liam --config <file> upgrade`.

Release 0.2.0 does not record how far it got. When a newer liam finds the `.prev`
files of an unfinished 0.2.0 upgrade, it assumes that the daemon served, so it
finishes the upgrade and keeps the snapshot.

### A kept snapshot

A snapshot that may still matter stays in `~/.liam/upgrade-snapshot`. No later run
restores or deletes it. Each `liam upgrade` says why it is there, and an upgrade that
takes a new snapshot moves it to `~/.liam/upgrade-snapshot-kept-<time>`.

| Why it is kept | What to do |
| --- | --- |
| The store may hold writes newer than the snapshot. | Run `liam doctor` and check that your memories are there. Then delete the folder. |
| The store was put back, but the old daemon was not seen ready. | The same. |
| Putting the old version back failed. | Do not delete it. It may be the only good copy. Check the store, or go back by hand. |

After you delete the folder, the next `liam upgrade` forgets about it. Deleting a
subject does not reach these folders, so delete them yourself if they may hold
that subject's data.

### Go back by hand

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
`liam setup`.

The upgrade checksum protects against a corrupt or truncated download. It does
not protect against a compromised release: the archive and `SHA256SUMS` both
come from the same GitHub release, so someone who controls the release controls
both.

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
