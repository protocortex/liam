# ADR-0025: Two-stage retention for closed fact and entity versions

- **Status:** Accepted
- **Date created:** 2026-12-18
- **Date modified:** 2026-12-18

## Context

LIAM keeps every superseded version of a fact or entity. Only episodes expire, through `gc.episode_retention_days` (`crates/daemon/src/config.rs:206`, default 30). The sweep selects rows by kind and `valid_from` (`crates/store/src/graph/gc.rs:31`) and writes the doomed ids as `Tombstone` events, so `liam rebuild` keeps them gone.

Closed versions have no limit. `docs/operations/disk-and-retention.md:28` says "no setting limits them", and only subject deletion removes them. The 2026-11-11 stress test measured about 3.7 MB of database per 1000 writes. Of 81,235 facts, 50,611 were closed versions (62%).

Closed versions are read by `recall` with `as_of` (`graph.rs:1309-1366`), `facts` with `known_at` (`fact_read.rs:35`), the fact history (`fact_read.rs:85`), subject deletion and `liam rebuild` (`graph/rebuild.rs`, `bin/liam.rs:750-1000`).

The log also grows without bound. Archiving moves a closed Parquet partition into `[archive] dir` after `archive.after_days` (90) and compresses it with zstd, and does not delete it (`crates/log/src/archive.rs:5-10`). Each sweep adds tombstones to the log (`disk-and-retention.md:26`).

Existing decisions constrain the design:

- ADR 0011 (log-first write path, local draft): "no event is deleted", and rebuild works from the log alone.
- ADR 0009 (utility-based tiering, local draft): "A lineage's closed versions keep their f32 vectors", and tiering is off by default.
- ADR 0010 (per-row envelope encryption, local draft, Proposed): deleting a whole encrypted partition interacts with the key registry and with `KeyMissing` on replay.

The `facts` parameter `believed_at` is renamed `known_at` (tracked in a separate issue). This ADR uses the new name. Until the rename ships, read `known_at` as `believed_at` in the code references above.

The three drafts are untracked in one checkout and may change. This ADR relies on their stated rules and flags each point where it depends on one.

## Decision Drivers

- The owner wants a minimal disk and memory footprint, and accepts that history older than a long horizon is rarely read (2026-12-18).
- 62% of facts in the stress test are closed versions, and nothing reclaims them.
- Deletion is hard to reverse. It must go through the log, or a rebuild brings the rows back.
- `as_of` and `known_at` must say what they return for an instant older than the retained history, and never return a silently wrong answer.
- `liam rebuild` must produce the same store from the log, including the retention state.

## Considered Alternatives

### Status quo: keep every closed version (effort: S)
- No change. `as_of` and `known_at` answer for any instant.
- Trade-offs: disk grows with every supersession. It does not meet the footprint goal.

### Compact only: drop the heavy parts, keep the row and text (effort: M)
- After `closed_compact_after_days`, a closed version loses its f32 vector and ANN entry. The row, text and edges stay, so `as_of` and history still answer.
- Trade-offs: no data loss and `rebuild` is unchanged. It saves less than deletion. Semantic ranking at an old `as_of` falls back to lexical ranking. It conflicts with ADR 0009's "closed versions keep their f32 vectors", so 0009 needs an amendment.

### Reuse tier demotion for closed versions (effort: M)
- Mark closed versions past the horizon as demoted, so the existing tier machinery (`TierMove`, `demoted_node_ids` in `crates/store/src/graph/reembed.rs:63-66`) drops the vector and rebuild skips re-embedding.
- Trade-offs: no new event type. It depends on ADR 0009, which is an untracked draft with tiering off by default. Demotion keeps a signature for ranking, which a closed version does not need. The stage 1 design below uses the same skip rule (a compacted-id set read by the re-embed pass) and does not depend on tiering being on.

### Delete only: expire closed versions after a horizon (effort: L)
- After `closed_expire_after_days`, closed versions are tombstoned through the log.
- Trade-offs: the largest saving. It is irreversible. `as_of` older than the horizon must return an explicit answer. It needs a rule for lineages whose only versions are closed.

### Two stages: compact, then delete (effort: L)
- Compaction at the first horizon, deletion at a longer one. Each stage is a separate setting.
- Trade-offs: most of the saving arrives at the first, reversible stage. The second stage stays opt-in. Two settings and two code paths to document and test.

### Delete closed log partitions (effort: XL)
- Drop archived partitions older than a horizon.
- Trade-offs: it breaks ADR 0011's rebuild-from-log-alone rule unless a log snapshot replaces the dropped range. It also needs a key-registry rule from ADR 0010. No snapshot exists today.

## Decision

Adopt the two-stage design. Closed partitions are out of scope.

1. **Stage 1, compact.** `gc.closed_compact_after_days` (proposed default 365) drops the f32 vector and its ANN index entry for closed versions whose `tx_to` is older than the horizon. Live rows stay as they are. The run appends a retention compaction event (a new payload, distinct from the WAL `Compaction` type in `crates/log/src/compactor.rs`). A store table records the compacted ids. The re-embed pass and the index rebuild skip them, and a tombstone removes the id from it. Text and lexical (FTS) entries stay, so a rebuild does not restore what stage 1 dropped. Encrypted rows: expiry is rejected while ADR 0010 encryption is on, until that ADR settles replay.
2. **Stage 2, expire.** `gc.closed_expire_after_days` (proposed default 0, meaning never) tombstones closed versions whose `tx_to` is older than the horizon. A non-zero value must be at least the compact horizon. The sweep reuses the existing chunked tombstone path in `graph/gc.rs`.
3. **Retention floor.** Each expiry run appends a `RetentionFloor` event holding the horizon instant. A rebuild replays it, so the floor survives. The floor is monotonic: replay keeps the largest instant, and raising or lowering a horizon never moves it back.
4. **Answers older than the floor.** `recall` with `as_of` and `facts` with `known_at` for an instant before the floor return a `HistoryNotRetained` error that carries the floor instant. The fact history marks the lineage `retained_since: <floor>`. Neither returns a partial answer that looks complete. Both filter the transaction axis (`tx_from`, `tx_to`). The rule is `instant < floor`. It is deliberately conservative: a retained version that spans the floor still answers for instants at or after the floor only.
5. **Lineages.** Expiry removes a closed version only. Expiry leaves a lineage's live version in place. A lineage that is entirely closed and older than the horizon is removed whole.
6. **Subject deletion** is unchanged and ignores both horizons. After expiry it removes only the rows still retained. The floor does not claim that older history was complete.
7. **Closed log partitions** are not expired here. The rebuild guarantee in ADR 0011 and the key rules in ADR 0010 need a log snapshot design first. That is a follow-up ADR.

Reasons for rejecting the others:

- Status quo does not meet the footprint goal and the closed-version share only grows.
- Compact only leaves the long tail of rows and text for ever, which the owner does not want at a very long horizon.
- Delete only skips the reversible stage, so the first setting that saves disk is also the one that loses data.
- Deleting partitions has no safe path until a snapshot exists.

## Consequences

- Positive: the closed-version share of the database becomes bounded, in two steps. Rebuilds stay deterministic.
- Negative: old `as_of` queries lose semantic ranking after stage 1 and fail after stage 2. Users who need long history must leave stage 2 off.
- Follow-up: ADR 0009 needs an amendment for compacted closed versions. The disk-and-retention page needs both settings and the floor behaviour. A follow-up ADR covers log snapshots and partition expiry.
- Open until WU-0: if stage 1 saves little, WU-2 is dropped, the compact setting is removed, and this ADR is amended before it is marked Accepted.
- Not measured: how many bytes per closed version sit in vectors and index entries against text. Stage 1's saving is unknown until someone measures it. The first work unit measures it before any code.

## Architecture Diagrams

Current state:

```mermaid
flowchart LR
  W[write supersedes a fact] --> C[old version closed: tx_to set]
  C --> K[kept for ever, vector and index entries included]
  E[episodes] -->|gc.episode_retention_days| T[tombstone event]
  K --> R[as_of, known_at, history read it]
  P[closed log partitions] -->|after 90 days| A[archive, zstd, never deleted]
```

Proposed state:

```mermaid
flowchart LR
  C[closed version] -->|older than closed_compact_after_days| S1[stage 1: drop vector and ANN entry, keep row and text]
  S1 -->|older than closed_expire_after_days, opt in| S2[stage 2: tombstone event]
  S2 --> F[RetentionFloor event]
  F --> Q[as_of or known_at before the floor: HistoryNotRetained]
  S1 --> R[as_of, known_at, history still answer, lexical ranking]
```

Query behaviour by age:

```mermaid
stateDiagram-v2
  [*] --> Full: closed version younger than the compact horizon
  Full --> Compacted: compact horizon passes
  Compacted --> Expired: expire horizon passes (opt in)
  Expired --> [*]
```
