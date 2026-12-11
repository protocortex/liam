# Why

[Back to the docs index](../README.md)

Agents forget between sessions. The usual fix is a vector database, but that loses two things a memory needs: history and contradiction. LIAM keeps both.

Every memory tracks two timelines. Valid time is when the fact is true in the world. Transaction time is when the store learned it. Nothing is overwritten. You can ask "what did I believe last Tuesday" and get the answer as of then.

A memory can carry a `subject`. When a new memory has the same subject as a live one, the store closes the old version, keeps it readable, and links the two with a `supersedes` edge. The subject is what tells the store that two memories describe one thing. Without it, both stay live, and consolidation only links them when their embeddings are near-duplicates.

Retrieval blends three signals instead of relying on vectors alone: full-text match, vector similarity, and one-hop graph expansion, fused into one ranked list.

Everything runs on your machine. One `liamd` daemon serves every agent over a Unix socket and keeps its data in `~/.liam`. LIAM is model-free by default, so it loads no model and downloads none. If you opt in to arctic with `provider = "local"`, the model runs locally. The only network calls are the model download when you opt in and it is missing, and `liam upgrade`.

## What you get

- Hybrid retrieval. BM25 full-text, cosine vector search, and graph expansion, fused with reciprocal rank fusion (RRF).
- As-of recall. Point-in-time queries over both timelines. History is a normal read.
- Version history on write. `remember` with a `subject` (the store's `upsert_by`) supersedes the live memory with that subject and records a `supersedes` edge between them.
- Fact arbitration. [Extraction](extraction.md), off by default, derives subject, predicate, object facts by rules. When two sources disagree on a single-valued predicate, source trust decides which fact stays current.
- Ranking that fades. Confidence and a per-query half-life down-weight old or low-trust memories. Graph-expanded neighbours rank below direct matches.
- Housekeeping built in. [Consolidation](consolidation.md) links near-duplicates and rolls back a run that fails its probes. A change cursor drives incremental work, Leiden finds communities, and retention GC works by kind.
- An encrypted record. Every write goes to an encrypted [event log](event-log.md) before the database, and `liam rebuild` rebuilds the database from it. The key lives in the login keychain or a key file. See [Backing up the key](../operations/backup.md).
- Labelled provenance. Every item says whether it was recorded, extracted or inferred and which log events it rests on. Strict reads never return inferred text.
- A model-free core. The store takes vectors as input, and embedding lives in a separate crate. Changing the model leaves storage alone.
