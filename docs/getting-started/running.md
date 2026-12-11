# Run

[Back to the docs index](../README.md)

After [Install](install.md), `liam setup` has started the daemon as a launchd
job and your MCP client can connect. From a clone of this repo you can also run
the binary directly:

```sh
cargo run -p liam-daemon --bin liamd   # builds and runs the `liamd` binary
```

## Connect an agent

In Claude Code, add the marketplace and install the plugin:

```text
/plugin marketplace add protocortex/liam
/plugin install liam@protocortex
```

`liam setup` runs these for you when `claude` is installed. The plugin points
Claude Code at `liamd proxy` and adds short instructions on when to call
`recall` and `remember`. For any other MCP client, add the proxy by hand as
shown under [One daemon, many agents](#one-daemon-many-agents). That JSON is
the fallback for clients without a plugin.

## The modes of `liamd`

`liamd` has three modes. Running it with no subcommand is the original one, so
existing MCP client configs keep working unchanged.

| Command | What it does | Opens the store |
|---|---|---|
| `liamd` | Serves MCP over this process's stdio. One client, one process. | yes |
| `liamd serve` | The shared daemon: serves many clients over a Unix socket. | yes |
| `liamd proxy` | Forwards stdio to a running daemon's socket. | no |

`--config PATH` overrides `LIAM_CONFIG` for any of them.

## One daemon, many agents

Running `liamd` per client gives each one its own process, and only one of them
can hold the database: the others fail to start on the store lock. Use the daemon
instead when more than one agent needs the same memory.

`liam setup` installs the daemon as a launchd job, so it is already
available. To run it yourself, for example from a clone, start it once:

```sh
liamd serve
```

Point every MCP client at the proxy rather than at `liamd` directly:

```json
{ "command": "liamd", "args": ["proxy"] }
```

Each client keeps its own identity through the proxy, because the proxy forwards
bytes untouched and the daemon reads the name from the client's own MCP
handshake. Map those names to stable producer ids in `[producers.clients]`, and
every fact records who wrote it.

The launchd job `dev.protocortex.liamd` owns the socket and starts the daemon
on the first connection, so nothing has to run `liamd serve` by hand. If liam
is not set up yet, `liamd proxy` runs a shorter setup first, then connects. That setup creates the folder, the config, the key and the launchd job, but fetches no model and installs no plugin, and it runs only with the default config path. Run `liam setup` to add the plugin, or `liam setup --with-model` to add the model too.

## The socket

`socket_path` defaults to `~/.liam/liamd.sock` and is created owner-only (0600).
It carries full tool access with no further authentication, so anyone who can
reach the file can act as any client; owner-only is what makes "can reach it"
mean "is already you". `liamd serve` refuses to start if another daemon is
already listening, and replaces the socket only when it is stale.

## Where LIAM keeps its files

The state lives under `~/.liam`: `liam.toml`, the socket `liamd.sock`,
`liam.key` (only when the key lives in a file), `setup.lock`, `install.toml`,
and the folders `data/` (the database and the event log), `models/` and
`logs/`. See [Install](install.md#what-lives-in-liam) for each one. The event log is encrypted, but the database is not, so
`liamd` and the `liam` command set the process umask to 077 as their first step,
and create their directories as owner-only (0700) and their files as owner-only
(0600) whatever the umask was. That includes the database, which the store
creates itself, so it is never wider than its owner, not even while it opens.
The model cache holds public files and only this user reads it, so it is
owner-only too. The umask applies to the whole process, so a file the `liam`
command writes to a path you choose, for example with `--vectors-out`, is
created owner-only, and child processes inherit the umask.

At start `liamd` also tightens what an older start left wider, for these
directories only: the database directory, the event log directory, the snapshot
directory (`consolidation.snapshot_dir`, by default beside the database) and the
parent directory of the socket. It narrows a directory only when it lies inside
`~/.liam`, after resolving `.` and `..`, and no part of its path from `~/.liam`
down is a symbolic link. The database file and its `-wal` and `-shm` files are
tightened as well at any path, even outside `~/.liam`, because you pointed LIAM at
them (for example `liam rebuild --database /elsewhere/copy.db`), unless they are
symbolic links. A file that is a hard link is narrowed like any other file the same
user owns, so every name it has gets the narrower mode. In the same directories,
inside `~/.liam`, it also narrows the files it keeps itself that an older start left
wider: the sidecars named after the database (`liam.db.*.json`, `.jsonl`, `.lock`),
the log's `.wal` and `.parquet` segments, `log.id`, `log.lock` and `keys.registry`,
and the snapshot `.db` and `.json` files. It only removes group and other access,
never adds any, and skips symbolic links and every file with another name. The
`liam rebuild` and `liam consolidate` commands and the `liamd delete` and
`liamd encrypt-log` commands do the same when they finish. For any other directory, such
as a path you pointed at outside `~/.liam`, `liamd` never changes the mode: it logs
one warning when the directory is readable by others, and you can fix it with
`chmod 700`.

`liam.toml` is your file, so LIAM never changes its mode. It holds paths and
settings and no secrets, and a key written into `liam.toml` is rejected.

If `liam.toml` is not found, `liamd` runs with the built-in default config, which is model-free, and logs one warning that names the path it looked for. Pass `--config <path>` or set `LIAM_CONFIG`.

The tools a client sees, with their fields, are listed in
[Tools](../reference/tools.md).

## The model and recall

LIAM is model-free by default. The shipped `liam.toml` sets `provider = "none"`, so `liamd` loads and downloads no model. Recall uses full-text and graph signals. Writes, consolidation, rebuild and recovery all work without a model.

Arctic is opt-in. It is `Snowflake/snowflake-arctic-embed-m-v2.0`, an int8 ONNX model on the CPU, cut to 384 dimensions. Turn it on with `provider = "local"` in `liam.toml`, or pick a profile:

| Profile | What it does |
|---|---|
| `model-free` | No model. The same as `provider = "none"`. |
| `hybrid` | The model loads at start and stays loaded. Recall uses vectors as well as keywords. |
| `adaptive` | The model loads on the first recall or write and unloads after `embedder.idle_unload_secs` (300 by default) without a request. |

With a model on, `liamd` starts before the model has downloaded. Until the download finishes, `recall` is keyword-only. When the model is loaded, `liamd` switches to vector recall and embeds the memories it stored in the meantime. To fetch the model without starting the daemon, run `liam setup --with-model`. See the [Configuration table](../reference/configuration.md) for the rest of the keys.

With `provider = "mock"` the embedder is a hash-derived placeholder, so recall leans on full-text and graph signals. Use it for tests and dev only.

## Check that it works

```sh
liam doctor
```

`liam doctor` checks that the config loads, the store opens, the key is
reachable and the log decrypts. It also asks the daemon over its socket. The
line `daemon: ready` means the daemon opened its store and answered an MCP
`initialize` and `ping` over the socket. A daemon that is only running, but
has not opened its store, fails the check.

With a model on, `liam doctor` prints a warning named `arctic` while the model is missing or downloading. It is a warning, not a failure: the daemon serves keyword recall until the download ends. With `provider = "none"` and a store that holds arctic vectors, it prints a warning named `embedder`. Set `provider = "local"` to use those vectors again.

## Remove liam

`liam uninstall` removes the job and the generated files and keeps your data
and key. `liam uninstall --purge` removes everything. Uninstall refuses a `HOME` that is not your real home folder. It still removes the launchd job, and with `--purge` the key, when `~/.liam` is already missing. See
[Upgrading](../operations/upgrading.md#uninstalling).
