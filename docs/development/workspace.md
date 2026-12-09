# Workspace

[Back to the docs index](../README.md)

Four crates, each usable on its own.

| Crate | Role |
|---|---|
| `liam-store` | The core. Bitemporal graph, hybrid retrieval, GC, clustering. Backend-generic over libSQL or SQLite. No ML. |
| `liam-log` | The append-only event log: write-ahead segments, Parquet compaction, encryption and archive. The store rebuilds from it. |
| `liam-model` | In-process embedding with arctic-embed-m-v2.0 (ONNX, through `fastembed`). The mock embedder stays available for tests and dev. |
| `liam-daemon` | The MCP server (binary `liamd`) and the `liam` CLI (binary `liam`). Wires store and model, serves eleven tools over stdio or a Unix socket, runs GC in the background. |

```
agent ──MCP──▶ liamd ──embed──▶ liam-model
                 │
                 └── store/retrieve ──▶ liam-store ──▶ libSQL/SQLite file
```

The store is the reusable part. The daemon and the `liam` CLI are consumers; a web
graph view would be another.
