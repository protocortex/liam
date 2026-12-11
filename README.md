# LIAM

Layered Intelligence and Memory. Local-first and bitemporal, for AI agents. It
runs as one process, stores to one database file plus an event log folder, and speaks the Model Context
Protocol (MCP) so an agent reads and writes long-term memory.

Agents forget between sessions, and a plain vector database loses history and
contradiction. LIAM tracks when a fact was true and when it was learned, so you
can ask what you believed last Tuesday. See [Why LIAM](docs/concepts/why.md).

## What you get

- Hybrid retrieval: full-text, vector and graph signals, fused with reciprocal rank fusion.
- As-of recall over both timelines.
- Version history on write: a memory with the same `subject` supersedes the old one, which stays readable.
- Labelled provenance: recorded, extracted or inferred, with the events behind it.
- An encrypted event log that the database rebuilds from.
- Model-free by default: search, writes, consolidation and recovery need no model. Opt in to local arctic embeddings for vector search.

## Quickstart

On Apple Silicon macOS, install with one of two channels.

The script downloads the latest release, checks it against the release
checksums, puts `liam` and `liamd` in `~/.local/bin` and runs `liam setup`:

```sh
curl -fsSL https://github.com/protocortex/liam/releases/latest/download/install.sh | sh
```

Or use Homebrew, then run setup yourself:

```sh
brew install protocortex/tap/liam
liam setup
```

`liam setup` prepares `~/.liam`, the config and the encryption key and starts a background job. It downloads no model. LIAM is model-free by default. Run `liam setup --with-model` to opt in to the arctic embedding model for vector search. It is safe to run again.

Then connect your agent. In Claude Code, add the marketplace and install the plugin:

```text
/plugin marketplace add protocortex/liam
/plugin install liam@protocortex
```

`liam setup` adds the plugin for you when `claude` is installed. For any other
MCP client, point it at the proxy, which talks to the shared daemon:

```json
{ "command": "liamd", "args": ["proxy"] }
```

To remove liam, run `liam uninstall`. It keeps your data and key. Add `--purge`
to delete them too. To update, run `liam upgrade` (or `brew upgrade liam`).

See [Install](docs/getting-started/install.md),
[Running LIAM](docs/getting-started/running.md) and
[Upgrading](docs/operations/upgrading.md) for the rest.

## Documentation

The full index is in [docs/README.md](docs/README.md).

| Section | Pages |
|---|---|
| [Getting started](docs/getting-started/install.md) | [Install](docs/getting-started/install.md), [Running LIAM](docs/getting-started/running.md) |
| Reference | [Tools](docs/reference/tools.md), [Configuration](docs/reference/configuration.md), [Feature flags](docs/reference/feature-flags.md) |
| Concepts | [Why LIAM](docs/concepts/why.md), [The event log](docs/concepts/event-log.md), [The embedder fingerprint](docs/concepts/embedder-fingerprint.md), [Reading modes](docs/concepts/reading-modes.md), [Summaries](docs/concepts/summaries.md), [Tiering](docs/concepts/tiering.md), [Extraction](docs/concepts/extraction.md), [Consolidation](docs/concepts/consolidation.md) |
| Operations | [Upgrading](docs/operations/upgrading.md), [Backing up the key](docs/operations/backup.md), [Garbage collection](docs/operations/garbage-collection.md), [Deleting a subject](docs/operations/deleting-a-subject.md), [Metrics and alerts](docs/operations/metrics-and-alerts.md), [Disk and retention](docs/operations/disk-and-retention.md) |
| Development | [Workspace](docs/development/workspace.md), [Build and test](docs/development/build-and-test.md), [Evaluating retrieval](docs/development/evaluating-retrieval.md), [Status and roadmap](docs/development/status-and-roadmap.md) |
| Design history | [ADRs](docs/adr/), [Specs](docs/specs/), [Plans](docs/plans/) |

## Status

LIAM is pre-1.0. The latest release is v0.1.1 (macOS on Apple Silicon). v0.2.0 is not released yet. `main` carries more since. See [Status and roadmap](docs/development/status-and-roadmap.md).

## License

Apache-2.0. See [LICENSE](LICENSE).

Dependencies are permissive too: everything in the tree is MIT, Apache-2.0,
BSD, ISC, Zlib or similar, apart from MPL-2.0, which is weak, file-level copyleft.
`cargo deny check licenses` enforces that with an allowlist, so a new GPL, LGPL, or AGPL
dependency fails CI rather than arriving unnoticed.
