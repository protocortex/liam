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

If a step after the swap fails, `liam upgrade` stops the job, puts the old
binaries and the snapshot back, starts the job and reports the original error.
If something kills the run part way, the next `liam upgrade` or `liam setup` recovers.
Before the new daemon is started, it puts the old version and the snapshot back. After
that, it finishes the upgrade and keeps the snapshot, because going back would lose
what you wrote since, and prints where the snapshot is.

If putting the old version back fails, the snapshot stays in `~/.liam/upgrade-snapshot`.
No later run restores or deletes it, and a later upgrade moves it to
`~/.liam/upgrade-snapshot-kept-<time>`. Delete it once you no longer need it.

**Homebrew install.** Homebrew owns the binaries, so update them with:

```sh
brew upgrade liam
```

`liam upgrade` on a Homebrew install prints that command and leaves the
binaries alone. It still migrates the store with the version you run, under the
setup lock, and restarts the job.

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
