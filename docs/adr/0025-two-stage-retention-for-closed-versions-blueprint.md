# ADR-0025 Execution Blueprint

- **Parent ADR:** docs/adr/0025-two-stage-retention-for-closed-versions.md

## System Snapshot

- Settings: `crates/daemon/src/config.rs` (`episode_retention_days` at :206, `gc_policy()` near :660, range check near :354).
- Sweep: `crates/store/src/graph/gc.rs` (doomed query, chunked tombstones, orphan edges, vector sweep).
- Log events and tombstones: `crates/log/src/event.rs`, `crates/log/src/event/`.
- Replay and rebuild: `crates/store/src/graph/rebuild.rs`, `crates/store/src/graph/replay.rs`, `crates/daemon/src/bin/liam.rs`.
- Readers: `crates/store/src/graph/fact_read.rs` (`known_at`, history), recall `as_of` in `crates/store/src/graph.rs`, MCP tool in `crates/daemon/src/mcp/facts.rs`.
- Consolidation steps: `crates/daemon/src/consolidation/maintenance.rs`.
- Docs: `docs/operations/disk-and-retention.md`, `docs/reference/configuration.md`.

## Work Units

### WU-0: Measure closed-version cost
- Requires: nothing
- Goal: a recorded number for bytes per closed version in vectors, index entries and text, on the scaled store.
- Files: `docs/adr/0025-two-stage-retention-for-closed-versions.md` (record the numbers in Consequences).
- Verification: run the heap and size harness on the scaled store and paste the table into the ADR.
- Tests: none (measurement only).
- Done When:
  - [ ] Stage 1 saving is stated as a number. If it is small, WU-2 is dropped, WU-1 loses the compact setting, and the ADR is amended before it is marked Accepted.

### WU-1: Settings
- Requires: WU-0
- Goal: `gc.closed_compact_after_days` (365) and `gc.closed_expire_after_days` (0) load and validate. Expire must be 0 or at least the compact horizon.
- Files: `crates/daemon/src/config.rs` | edit | fields, defaults, validation, tests. `docs/reference/configuration.md` | edit | settings. `liam.toml` | edit | sample.
- Verification: `cargo test -p liam-daemon config`
- Tests: `closed_compact_after_days = 0` is rejected (use a large value to defer). Expire equal to compact is accepted. Expire one below compact fails with a message naming both settings. 0 is accepted.
- Done When:
  - [ ] Both settings load, validate and appear in the reference.

### WU-2: Stage 1 compaction
- Requires: WU-1
- Goal: closed versions older than the horizon lose vector and index entries. A logged event makes rebuild reach the same state.
- Files: `crates/store/src/graph/replay.rs` | edit | replay writes the compacted-id table. `crates/store/src/graph/rebuild.rs` | edit | `LoggedRows::apply` ignores the new payload. A schema migration adds the compacted-id table. The compaction event is chunked at the existing 500-target limit. `crates/store/src/graph/reembed.rs` | edit | skip rule. `crates/log/src/event.rs` | edit | retention compaction payload (not the WAL `Compaction` type). `crates/store/src/graph/gc.rs` | edit | selection and sweep. `crates/store/src/graph/replay.rs` | edit | replay. `crates/daemon/src/consolidation/maintenance.rs` | edit | step. Tests under `crates/store/src/graph/tests/`.
- Verification: `cargo test -p liam-store retention`
- Tests: live rows keep vectors. Closed rows past the horizon lose them. `as_of` still answers with lexical ranking. Rebuild from the log matches the store. A rebuild with `RebuildVectors::Reembed` leaves closed rows past the horizon without a vector. A lexical (FTS) hit on a compacted row still returns. Tests use `gc_graph()` and `clock.set(...)`, never wall time. A version with `tx_to` equal to the horizon is covered. Assert the returned row ids equal the pre-compaction set and `node_vectors` has no row for the compacted id.
- Done When:
  - [ ] Store and rebuilt store are equal after a compaction run.

### WU-3: Stage 2 expiry and floor
- Requires: WU-2
- Goal: expiry tombstones closed versions through the chunked path and logs a `RetentionFloor` event that replay restores.
- Files: `crates/store/src/graph/rebuild.rs` | edit | `LoggedRows::apply` handles the floor and expiry cascade (edges of removed lineages). `crates/log/src/event.rs` | edit | floor payload. `crates/store/src/graph/gc.rs` | edit | expiry. `crates/store/src/graph/replay.rs`, `rebuild.rs` | edit | floor replay.
- Verification: `cargo test -p liam-store retention_expiry`
- Tests (each builds its own graph from `gc_graph()`): a live version of a lineage survives. A fully closed old lineage is removed whole, edges included. Rebuild keeps the rows gone and the floor set. The floor never moves back when a horizon changes. Subject deletion with one closed version younger and one older than both horizons removes both. Expiry is rejected while encryption is on. Expiry with `expire = 0` keeps every closed row. Stage 1 alone never sets the floor. A tombstone prunes the compacted-id table. History of a surviving lineage after expiry has no dangling chain and carries `retained_since`.
- Done When:
  - [ ] Rebuild after expiry matches the store.

### WU-4: Readers
- Requires: WU-3 and issue #649 (the `known_at` rename)
- Goal: `as_of` and `known_at` before the floor return `HistoryNotRetained` with the floor instant. Fact history carries `retained_since`.
- Files: `crates/store/src/graph/fact_read.rs`, `crates/store/src/graph.rs`, `crates/daemon/src/mcp/facts.rs` | edit | errors and field. Tests beside them.
- Verification: `cargo test -p liam-store fact_read`, `cargo test -p liam-store as_of` and `cargo test -p liam-daemon mcp::facts`
- Tests: an instant before the floor errors with the floor. An instant equal to the floor answers. A retained version that spans the floor answers at or after the floor and errors before it. A tx instant after the floor is unaffected by expiry. An instant after answers. History carries `retained_since`. Both a valid-time and a transaction-time instant are covered.
- Done When:
  - [ ] No reader returns a partial answer that looks complete.

### WU-5: Docs and ADR 0009 note
- Requires: WU-4
- Goal: the retention page documents both settings and the floor. ADR 0009 amendment is recorded.
- Files: `docs/operations/disk-and-retention.md` | edit. `docs/operations/garbage-collection.md` | edit.
- Verification: `playbook prose check docs/operations/disk-and-retention.md`
- Tests: none (docs).
- Done When:
  - [ ] The page no longer says "no setting limits them".

## Ordering

| WU | Requires | Parallel group |
|---|---|---|
| WU-0 | none | none |
| WU-1 | WU-0 | none |
| WU-2 | WU-1 | none |
| WU-3 | WU-2 | none |
| WU-4 | WU-3 | none |
| WU-5 | WU-4 | none |

## Parallel Groups

- Sequential only. WU-2 to WU-4 all edit `gc.rs`, `replay.rs` or the event enum.

## Dependency Graph

```mermaid
graph LR
  WU0 --> WU1 --> WU2 --> WU3 --> WU4 --> WU5
```

## Confidence + open items

- Confidence: MEDIUM. The paths are real. The event and replay shapes are untested guesses.
- Open items:
  - Stage 1 saving is unmeasured. WU-0 decides whether stage 1 ships.
  - ADR 0009 is an untracked owner draft. The amendment cannot be committed until the owner tracks it.
