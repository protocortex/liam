# Install

[Back to the docs index](../README.md)

LIAM runs on Apple Silicon macOS. There are two ways to install it. Both put
`liam` and `liamd` on your machine and end with `liam setup`.

## Install with the script

```sh
curl -fsSL https://github.com/protocortex/liam/releases/latest/download/install.sh | sh
```

The script downloads the latest release and checks the archive against the
`SHA256SUMS` file published with it. It copies `liam` and `liamd` to
`~/.local/bin` and runs `liam setup`. Make sure `~/.local/bin` is on your
`PATH`. The script warns when it is not.

Options go after `sh -s --`:

```sh
curl -fsSL https://github.com/protocortex/liam/releases/latest/download/install.sh | sh -s -- --prefix /usr/local/bin
```

| Option | What it does |
|---|---|
| `--prefix DIR` | Put the binaries in `DIR` instead of `~/.local/bin`. |
| `--with-model` | Download the arctic embedding model and use it for recall. The script passes `--with-model` to `liam setup`. |
| `--skip-models` | Never download the model, even for a config that uses it. The script passes `--no-model` to `liam setup`. It cannot be combined with `--with-model`. |
| `-h`, `--help` | Print the usage text. |

Two environment variables help: `LIAM_VERSION` picks a release (for example `0.2.0`) instead of the latest, and `LIAM_INSTALL_DIR` sets the binary folder (`--prefix` wins over it). Running the script again is safe.

The script refuses to run when Homebrew already owns the install. Use
`brew upgrade liam` there.

## Install with Homebrew

```sh
brew install protocortex/tap/liam
liam setup
```

Homebrew only places the binaries. `liam setup` does the rest, so run it once.
The tap lives in
[protocortex/homebrew-tap](https://github.com/protocortex/homebrew-tap).

## What `liam setup` does

`liam setup` makes liam ready to use. It is safe to run again, and it undoes
what it created if a step fails. In order, it:

1. creates `~/.liam` and the config;
2. makes the master key that encrypts the event log;
3. downloads the arctic embedding model, only with `--with-model` or when your config already sets `provider = "local"` (never with `--no-model`);
4. installs and starts the launchd job `dev.protocortex.liamd`, and waits until
   the daemon answers. When you run `liam setup` again, it restarts the job, so
   an upgraded binary takes over;
5. adds the Claude Code plugin when the `claude` command is installed.

You do not have to run it by hand. `liamd proxy`, which your MCP client starts,
and the `liam` commands `stats`, `rebuild`, `consolidate` and `key` run a shorter setup
first when liam is not set up yet. For `liamd proxy` that means no config or no loaded job.
The `liam` commands run it only when there is no config, so they leave a job you stopped alone. It creates `~/.liam`, the config, the key and the launchd job. It downloads no model and installs no plugin, and it runs only with the default config path. Run `liam setup` yourself to add the Claude Code plugin. Run `liam setup --with-model` to add the model.

`liam setup` manages `~/.liam/liam.toml` only. It refuses `--config` and `LIAM_CONFIG`, so run it without them.

## What lives in `~/.liam`

| Path | What it holds |
|---|---|
| `liam.toml` | The config. |
| `liamd.sock` | The socket clients connect to. |
| `liam.key` | The master key, only when the key lives in a file. |
| `setup.lock` | The lock that setup and uninstall take. |
| `install.toml` | The install method (`script` or `homebrew`), the binary folder and the version. |
| `data/` | The database `liam.db` and the event log in `log/`. |
| `models/` | The arctic embedding model, only when you opt in. |
| `logs/` | `liamd.log` and `liamd.boot.log`. |

## Where the key lives

By default the master key sits in your macOS login keychain, as the item
`liam` / `log-master-key`. LIAM reads it through `/usr/bin/security`, so macOS
does not ask for a password. The file `~/.liam/liam.key` (mode 0600) is the
other choice. `liam.toml` names the choice. Move the key later with
`liam key move --to file` or `liam key move --to keychain`, with `liamd`
stopped.

Any process that runs as your user can read the key, in both places. The key
protects the log from other users and from a copied disk. It does not protect
it from your own processes. Back the key up with `liam key export PATH`, see
[Backing up the key](../operations/backup.md).

## The embedding model

LIAM is model-free by default. A new install downloads no model and starts with `embedder.provider = "none"`. Recall uses full-text and graph signals, and `liamd` starts with nothing to load.

Arctic is opt-in. It adds vector search. The model is `Snowflake/snowflake-arctic-embed-m-v2.0`, an int8 ONNX model that runs on the CPU (about 311 MB, checked against a pinned sha256). To turn it on, use one of these:

- Run `liam setup --with-model`. On a new config it sets `provider = "local"` and downloads the model.
- Set `provider = "local"` in `liam.toml`, or set `profile = "hybrid"` or `profile = "adaptive"`. See [Configuration](../reference/configuration.md).

The model lands under `embedder.cache_dir`, in its own `models--Org--Name` subdirectory. A build made without the `onnx` cargo feature cannot use `provider = "local"`, see [Feature flags](../reference/feature-flags.md).

With the model on, `liamd` does not wait for the download. It starts first and serves keyword recall, then switches to vector recall once the model loads and embeds the memories it stored in the meantime. `liam doctor` shows a warning named `arctic` while the model is missing or downloading.

If your store already holds arctic vectors and you leave the provider at `none`, `liamd` logs a warning at start and `liam doctor` prints one. Recall is keyword-only until you set `provider = "local"`.

## Uninstall

```sh
liam uninstall           # keeps your data, key and liam.toml
liam uninstall --purge   # deletes those too, with no question
```

See [Upgrading](../operations/upgrading.md#uninstalling) for what each one
removes. On a Homebrew install, `liam uninstall` leaves the binaries, so run
`brew uninstall liam` after it.
