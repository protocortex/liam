# ADR-0026 Execution Blueprint

- **Parent ADR:** docs/adr/0026-store-the-project-on-disk-and-open-the-default-tenant-in-place.md

## Scope

This plan covers #486, #488, #489, #490, #491 and #493, and the part of #487 that ADR-0024 keeps in M2: a policy module inside `liam-daemon`. It leaves out the `liam-core` crate and #492, the versioned local contract. ADR-0024 places #492 in M2, and it needs its own plan before M2 can close.

No user can create a named project before WU-9 or a named tenant before WU-12. Every earlier work unit can merge on its own, because it changes nothing for the default project.

## Decisions this plan makes

1. **A token names one tenant, one project and one producer.** A client that works in two projects has two tokens. The connection does not pick a project, and no tool gets a project argument. This keeps the check in one place.
2. **The token goes ahead of the MCP stream.** The client side sends one JSON line, `{"liam_client":1,"token":"..."}`, before its first MCP message. The daemon reads the first line and decides before it starts the MCP session. A first line that has no `liam_client` key is passed on unchanged, so today's clients still work. A line that has the key with an unknown version, no token or a bad token is refused.
3. **`liamd proxy` reads the token from `LIAM_CLIENT_TOKEN`.** A command line argument would show in the process list.
4. **A token is `liam_<tenant>_<secret>`**, with 32 random bytes in the secret. Each tenant keeps the SHA-256 of its tokens in `clients.toml` in its own state directory. The tenant name in the token only says which file to read.
5. **Tenant and project names are 1 to 32 characters from `a-z`, `0-9` and `-`,** and start with a letter or a digit. `default` is the project and the tenant of today's data. It is a valid project for any client, and no new tenant can use the name.

## System Snapshot

- Log records: `crates/log/src/event.rs` (`LogPayload`, `schema_version` at :416), sealed form `crates/log/src/envelope.rs` (`SealedShape`, `RowBody`, `split_rows`).
- Identity: `crates/log/src/hash.rs:77`, `crates/log/src/crypto/registry.rs:209` and `:612`, `crates/store/src/graph/tiers/lineage.rs:33` and `:41`, `crates/store/src/graph.rs:319`, `crates/store/src/graph/fact_write.rs:44`.
- Schema and upgrades of a database: `crates/store/src/schema.rs`, `crates/store/src/migrate.rs` (`add_column_if_missing`, and `ensure_usage_key` as the pattern for a changed key).
- Writes and replay: `crates/store/src/graph/logged_plan.rs`, `logged_write.rs`, `projection.rs`, `replay.rs`, `rebuild.rs`, `backfill.rs`, `fact_write.rs`, `arbitration.rs`, `fact_projection.rs`.
- Search and the `same_as` fetch: `crates/store/src/graph.rs:1196` (`query_core`) and `:1294`.
- Tools: `crates/daemon/src/mcp.rs` and `crates/daemon/src/mcp/`. Connections: `crates/daemon/src/transport/socket.rs`, `proxy.rs`.
- Start: `crates/daemon/src/main.rs:304` (`serve_until`), `crates/daemon/src/log_startup.rs`, `crates/daemon/src/event_log.rs`.
- Old-store fixtures: `crates/daemon/tests/compat_store.rs` and `crates/daemon/tests/fixtures/`.

## Work Units

All commands use the toolchain of the repo and run from the repo root. Each verification runs every test of the crates that the work unit changes, with no name filter, because a filter that matches no test passes and the daemon has a library and two programs with their own tests. Each work unit also runs `cargo clippy --workspace --all-targets --locked -- -D warnings` and `cargo fmt --check`. The pull request gives the number of tests that ran before and after, and the names of the new ones.

**One rule for wrapped records.** Code that reads a `LogPayload` calls `split_project()` first and works on the inner payload. Three forms skip a wrapped record with no compiler error: a `_` arm, an `other =>` arm, and an `if let`, `let else` or `matches!`. Each work unit below lists its sites. Before its pull request, a search for these forms on `LogPayload` and `RowBody` in the crate must show that each site works on the inner payload or handles only variants that are never wrapped.

### WU-1: Log record with a project

- Requires: nothing
- Goal: a record for a named project round-trips, plain and sealed, under log version 9. A record for `default` keeps its bytes.
- Files:
  - `crates/log/src/event.rs` | edit | append `LogPayload::InProject { project, payload }` as the last variant, `PROJECT_SCHEMA_VERSION = 9`, and `LogPayload::split_project()`, which returns the project and the inner payload.
  - `crates/log/src/envelope.rs` | edit | append `SealedShape::InProject(Box<SealedShape>)` and `RowBody::InProject`. The project name is inside each sealed row.
  - `crates/log/src/hash.rs`, `dedup.rs`, `compactor.rs`, `migrate.rs`, `reader.rs`, `archive.rs` | edit | read the inner payload.
  - `crates/store/src/graph/projection.rs` (`:172`), `crates/store/src/graph/replay.rs` (`:679`), `crates/daemon/src/extraction/inputs.rs` (`:92`) | edit | these matches name every variant, so the workspace does not compile without an arm for `InProject`. Until WU-4, catch-up and rebuild refuse a wrapped record with an error, so that no build puts it in `default`. The error must not count as a refusal, because replay quarantines a refused record for good (`replay.rs:297`).
  - `crates/log/src/event.rs`, `crates/log/src/envelope/tests.rs` | edit | tests.
- Rules: a payload in a project is version 9, and this check comes before the page text check in `schema_version`, so a page in a named project is 9 and not 8. `NEWEST_SCHEMA_VERSION` becomes 9. `encode` refuses a wrapper for `default`, a wrapper in a wrapper, and a wrapper around any payload other than `NodeWrite`, `EpisodeBatch`, `FactWrite` and `DerivedArtifact`.
- Risk: these matches have a catch-all arm, so the compiler does not report a missing case. On `LogPayload`: `event.rs:253`, `:269` and `:417`, and `envelope.rs:734` and `:748`. A miss at `:734` would seal an edge under the wrong key group, and a delete would then leave it readable. On `RowBody`: `envelope.rs:482`, `:862` and `:882`. Replace each `_` with the named variants. Two more sites look at `RowBody` with `let else` and `if let`: `:330` takes the text out of a page, and `:841` puts it back. Sealing wraps each row after `:330`, and opening unwraps each row before `:841`.
- Verification: `cargo test --locked -p liam-log`, `cargo test --locked -p liam-store`, `cargo test --locked -p liam-daemon` and `cargo check --workspace --all-targets --locked`
- Tests:
  - Given one record of each payload kind for `default`, when it is encoded, then the bytes equal bytes stored in the test from before this change.
  - Given a node, an episode, facts and an artifact in project `work`, when each is encoded and decoded, then the result is equal and the version is 9. The same holds sealed and opened.
  - Given a sealed record in project `work`, when its raw bytes are searched, then `work` is not found.
  - Given a sealed record in project `work` whose shape is changed to the plain one, when it is opened, then it fails authentication.
  - Given an episode in `work` with one destroyed key group, when it is opened, then the other rows still carry `work`.
  - Given an entity page with text and a basis in `work`, when it is sealed, encoded, decoded and opened, then its version is 9 and its text and basis are equal. Its text has a key of its own.
  - Given an episode in `work` with an edge whose source node is in an earlier record, when it is sealed, then the edge is under the key group of that node.
  - Given a log with a wrapped record, when the store replays it before WU-4, then it gives an error, applies nothing and adds no `Quarantined` record. This test goes in `crates/store/src/graph/tests/catch_up.rs`.
  - Given a log with the same node in `work` and in `default`, plain and sealed, when it is compacted to Parquet and read back by the plain reader and by the opening reader, then each record keeps its project. The same holds after the archive step of `archive.rs`.
  - Given the same log, when the dedup filter is built from it, then both records are known, and neither counts as a duplicate of the other.
  - Given a plain log with a record in `work`, when `migrate.rs` seals it, then the opened record is still in `work`.
  - Given a wrapper for `default`, when it is encoded, then it gives an error.
  - Given a wrapper in a wrapper, when it is encoded, then it gives an error.
  - Given a wrapper around each payload kind outside the four allowed ones, when it is encoded, then it gives an error. The test takes the kinds from a helper with a `match` that names every variant, so a new variant breaks the build.
- Done When:
  - [ ] Version 9 is written only for a named project.
  - [ ] No match on `LogPayload` or `RowBody` in `crates/log/src` has a catch-all arm, outside tests. A source test in `crates/daemon/tests/code_hygiene.rs` checks it. It covers one crate per work unit: `crates/log` here, `crates/store` in WU-4 and `crates/daemon` in WU-7. It covers `_` and `other` arms, `if let`, `let else` and `matches!`. A site that handles only variants that are never wrapped goes on a list in the test with its reason. The test has one sample of each of the five forms and must report all five.

### WU-2: Hashes and keys include the project

- Requires: WU-1
- Goal: the content hash, the encryption key group and the lineage key differ between two projects, and keep today's values for `default`.
- Files:
  - `crates/log/src/hash.rs` | edit | tag `0x03` for a node in a named project, with the project length-prefixed after the tag. `CONTENT_HASH_SCHEME` stays 1. A new `node_row_hash_in(project, row)` takes the project, and `node_row_hash(row)` calls it with `default`. `content_hashes` reads the project from the wrapper, and `header_hash` gets it from `split_rows`. WU-4 moves the store callers in production code. The short form stays for the default project.
  - `crates/log/src/crypto/registry.rs` | edit | `key_for_subject(project, scope, subject)`. The input for a named project starts with byte `0x01`, which no valid scope can start with, and each part has a length prefix.
  - `crates/log/src/envelope.rs` | edit | pass the project to `for_subject`.
  - `crates/store/src/graph/tiers/lineage.rs` | edit | prefixes `pe:` and `ps:` for a named project. `root_key` stays, because a node id is unique. Stored rows pass `default` until WU-4 reads their column.
  - `crates/store/src/graph/tests/sealed.rs`, `crates/log/src/envelope/tests.rs`, `crates/log/src/envelope/tests/hint_tests.rs`, `crates/log/src/crypto/registry/tests/damage_tests.rs` | edit | their calls of `key_for_subject`.
  - Tests in the same files and in `crates/log/src/crypto/registry/tests.rs`.
- Verification: `cargo test --locked -p liam-log` and `cargo test --locked -p liam-store`
- Tests:
  - Given fixed inputs in `default`, when hashed and keyed, then the results equal literal values stored in the test from before this change.
  - The test `the_three_forms_never_collide_and_each_field_is_length_prefixed` in `tiers/lineage.rs` pins the default keys `e:4:work:3:ada` and `s:!:3:ada:7:agent-a`. Its expected values must not change. Two more literal values join it: `entity_key` with no scope and `subject_key` with a scope.
  - Given the same node in `default`, `a` and `b`, then its three content hashes differ, its three key groups differ, its three `subject_key` values differ and its three `entity_key` values differ. Each of the four is its own test.
  - Given a scope that starts with byte `0x01`, when the store checks it, then it is refused. This holds today, and the test pins it.
  - Given a named project and default inputs built to look like its input, then the key groups differ, the content hashes differ and the lineage keys differ. Each of the three is its own test. The default inputs hold byte `0x03`, `pe:` and `ps:` where a caller can put them.
  - Given a project `a` with scope `b/c` and a project `a-b` with scope `c`, when keyed, then the values differ.
- Done When:
  - [ ] No identity value of the default project changed.

### WU-3: Project columns in the database

- Requires: nothing in this plan. The branch `feat/ranking-log-and-longmemeval` must be on `main` first.
- Goal: new and existing databases have the same shape, and every existing row is in `default`.
- Files:
  - `crates/store/src/schema.rs` | edit | `project TEXT NOT NULL DEFAULT 'default'` on `nodes`, `edges`, `facts`, `entity_mention_state`, `fact_suppressions`, `summaries` and `summary_tree_state`. The project joins the key of `entity_mention_state`, `fact_suppressions` and `summary_tree_state`.
  - `crates/store/src/migrate.rs` | edit | `add_column_if_missing` for the four tables that keep their key. A table rebuild in one transaction for the three others, as `ensure_usage_key` does.
  - `crates/store/src/graph.rs`, `crates/store/src/graph/fact_projection.rs`, `crates/store/src/graph/summaries.rs` | edit | the statements and `ON CONFLICT` clauses that name a changed key.
  - `bench/baseline.toml` | edit | new `page_count` when it changes.
- Verification: `cargo test --locked -p liam-store` and `cargo test --locked -p liam-daemon`. The new tests go in the `tests` module of `migrate.rs`.
- Tests:
  - Given a database from before the change with rows in all seven tables, when it opens, then its shape equals a new database and every row is kept with project `default`.
  - Given the migration ran, when it runs again, then nothing changes.
  - Given a leftover rebuild table from a stopped migration, when the database opens, then the migration finishes.
  - Given two projects with the same subject, scope and level, when each table gets a row for both, then both rows exist.
  - Given the committed v0.2.0 store, when it opens, then the recall results that `compat_store.rs` checks are the same as before.
- Done When:
  - [ ] The old-store fixture opens and returns the same recall results as before.

### WU-4: Writes, replay and rebuild keep the project

- Requires: WU-1, WU-2, WU-3
- Goal: a write goes to one project, and a rebuild from the log gives the same rows in the same projects.
- Files:
  - `crates/store/src/types.rs` | edit | `ProjectId`, checked on creation, and `project` on `NewNode`, new facts and new summaries.
  - `crates/store/src/graph.rs` | edit | the project in `by_subject_query`, `insert`, `upsert_by`, `supersede`, `relate` and `ingest_episode`.
  - `crates/store/src/error.rs` | edit | errors for a bad name and for a link between two projects.
  - `crates/store/src/graph/logged_plan.rs`, `logged_write.rs`, `projection.rs`, `replay.rs`, `rebuild.rs`, `backfill.rs`, `fact_write.rs`, `fact_write/batch.rs`, `arbitration.rs`, `fact_projection.rs`, `summaries.rs`, `rolled_back.rs`, `run_marker.rs`, `swept_by.rs`, `deletion_log.rs`, `lineage.rs`, `tiers/verify.rs`, `tiers/lineage.rs` | edit | wrap on write, split on read. An edge takes the project of its source node. `tiers/lineage.rs:74` reads the project column for the lineage key.
  - `crates/store/src/graph/tests/projects.rs` | create | tests.
  - `crates/store/src/graph/tests.rs` | edit | `mod projects;`. Without this line the new tests do not compile and do not run.
- Facts: the project joins `Key`, `KEY_FILTER` (`fact_write.rs:44`) and every query built on it: the current versions, the latest write time and the suppressions.
- Queries: these compare a scope and need the project beside it. `graph.rs:331`, `:334`, `:1798`, `:1906` and `:1948`, `fact_write.rs:44`, `:47` and `:163`, and `summaries.rs:261`, `:560`, `:581` and `:660`. Before the pull request, a search for `scope = ?`, `.scope =`, `scope IS` and `scope, ''` in `crates/*/src` must show no other query without a project.
- Hashes: `backfill.rs:509`, `logged_plan.rs:273` and `:292`, and `rebuild.rs:295`, `:331` and `:556` call `node_row_hash_in`. The source test in `code_hygiene.rs` reports the short form in `crates/store/src` outside tests.
- Risk: catch-all arms at `replay.rs:479`, `:567` and `:687`, `deletion_log.rs:67`, and `tiers/verify.rs:65`, `:161` and `:163` would skip a wrapped record with no error. Name the variants. The same holds for `rolled_back.rs:35`, `:91`, `:235`, `:294` and `:364`, and for `fact_projection.rs:89`. A miss in `rolled_back.rs` would bring back what a rolled-back run had closed.
- Verification: `cargo test --locked -p liam-store` and `cargo test --locked -p liam-daemon`
- Tests:
  - Given Alice's city saved in project `a`, when another city is saved for her in `b` by the same producer and scope, then both memories are live.
  - Given a current fact with the same subject, predicate and scope in `a` and `b`, when a new value is asserted, ended or retracted in `b`, then the fact in `a` stays open and is not suppressed.
  - Given a memory in `a`, when the same text is saved in `b`, then `b` gets a new id and nothing counts as a duplicate.
  - Given nodes, edges, facts, a retraction and a summary in `a`, `b` and `default`, when the store is rebuilt from the log, then all rows and their projects are equal. The same holds for a sealed log. `entity_mention_state` and `summary_tree_state` are not in this comparison, because the log does not hold them. One more test writes a row for `a` and `b` in each and reads both back.
  - Given a consolidation run in `a` that closed a fact and was rolled back, when the store is rebuilt, then it equals the live store and the fact is open.
  - Given an episode in `a` with an edge to a node whose key was destroyed, when the store is rebuilt, then the edge is left out, the other rows are there and no record is quarantined.
  - Given an empty name, 33 characters, `A`, `a/b` or a leading `-`, when a `ProjectId` is made, then it fails. Given `default`, a leading digit, 1 and 32 valid characters, then it succeeds.
  - Given Alice in `a` and `b`, when her lineage in `a` moves to the cold tier and gets a verdict, then the tier and verdicts of `b` do not change, before and after a rebuild.
  - Given a node in `a` and a node in `b`, when they are linked or one replaces the other, then the call fails and writes nothing.
  - Given a store with only `default`, when it takes writes, then every log record has version 7 or 8.
- Done When:
  - [ ] No match on `LogPayload` in `crates/store/src` has a catch-all arm.
  - [ ] Rebuild equals the store with three projects.

### WU-5: Reads stay in one project

- Requires: WU-4
- Goal: code that serves a client can only read through a view of one project (#488).
- Files:
  - `crates/store/src/graph/project_view.rs` | create | `Graph::in_project(&ProjectId) -> ProjectView`. It holds search, get, neighbours, mentions, `resolve_handle`, fact reads, summary reads, clusters, embeddings and event ids of a node.
  - `crates/store/src/graph.rs` | edit | the project in `lexical`, `vector_search`, the cold search, `fetch_candidates`, neighbour expansion and `same_as_closure`. The second `same_as` fetch drops the scope filter and keeps the project filter.
  - `crates/store/src/backend.rs`, `crates/store/src/backends/libsql.rs`, `crates/store/src/graph/tiers/cold.rs`, `fact_read.rs`, `summaries.rs`, `node_events.rs` | edit | the filter.
  - `crates/store/src/graph/tests.rs` | edit | `mod project_reads;`. `crates/store/src/graph.rs` gets `mod project_view;`.
  - `crates/store/src/graph/tests.rs`, `crates/store/src/graph/tests/support.rs`, `log_open.rs`, `log_write.rs`, `reembed.rs`, `vector_reads.rs`, `ingest_episode_scope_and_dedup.rs` | edit | the test backends and calls of `vector_search`.
  - `crates/store/src/graph/tests/project_reads.rs` | create | tests.
- Verification: `cargo test --locked -p liam-store` and `cargo test --locked -p liam-daemon`
- Tests:
  - Given the same text in `a` and `b`, when `a` searches by keyword, by vector, in the cold tier and with an `as_of` time, then only rows of `a` return.
  - Given more matching rows in `b` than the search pool holds, when `a` searches, then `a` still gets its full result. This shows that the filter runs before the cut.
  - Given a `same_as` edge between `a` and `b` that was written straight into the database, when `a` searches, then nothing of `b` returns.
  - Given an id or a handle of a node in `b`, when `a` resolves it, then the answer equals the one for an id that does not exist.
  - Given the same data in `a` and `b`, when `a` calls get, neighbours, mentions, current facts, facts at a time, fact history, summaries, children and sources of a summary, clusters, embedding and event ids of a node, then nothing of `b` returns. Each read is its own test.
- Done When:
  - [ ] Every public read of `ProjectView` has a test with two projects.

### WU-6: Background work stays in one project

- Requires: WU-5
- Goal: extraction, entity pages, summaries, clusters and duplicate detection never mix two projects.
- Files:
  - `crates/daemon/src/extraction/inputs.rs`, `extraction/apply.rs` | edit | inputs grouped by project and scope.
  - `crates/daemon/src/maintenance/page.rs`, `maintenance/steps.rs`, `crates/daemon/src/entity_page.rs` | edit | a page reads and writes in the project of its subject.
  - `crates/daemon/src/summary/hooks.rs`, `summary/tree.rs`, `crates/store/src/graph/summaries.rs` | edit | `summary_scopes` returns project and scope pairs.
  - `crates/daemon/src/consolidation/dedup.rs` | edit | candidates and groups by project (`:141`, `:276`, `:288`).
- Verification: `cargo test --locked -p liam-store` and `cargo test --locked -p liam-daemon`
- Tests:
  - Given the same person, scope and near-equal texts in `a` and `b`, when one consolidation run finishes, then each project has its own page, facts and summary, and no edge joins them.
  - In `crates/daemon/src/consolidation_job/tests.rs` too: given text that appears only in `b`, when pages and summaries of `a` are built, then that text is in none of them.
- Done When:
  - [ ] The first test above is in `crates/daemon/src/consolidation_job/tests.rs` and runs a whole job.

### WU-7: Deletion by project

- Requires: WU-4
- Goal: a delete reaches one project and leaves the same subject in another readable.
- Files:
  - `crates/daemon/src/delete_job/target.rs` | edit | `project` on the subject target, with a default for job files from before this change. `node_rows` names its variants (`:105`).
  - `crates/daemon/src/delete_job.rs` | edit | the job file is version 2 when it holds a job with a named project, and version 1 otherwise. This build reads both. A finished job forgets its project with its subject.
  - `crates/daemon/src/upgrade/rollback.rs`, `crates/daemon/src/upgrade/failure.rs`, `crates/daemon/src/upgrade/rollback_tests.rs` | edit | the saved folder goes to `reopen_deletes`, and the report gets the number and the path.
  - `crates/daemon/src/upgrade/system.rs` | edit | when a rollback puts back an event log that has no record of a named project, `reopen_deletes` removes the jobs that name a project and are not final, because their data is not in that log. First it writes them to `dropped-delete-jobs.json` in the saved folder, with file mode 0600, and the rollback step fails when that write fails. A job already in the file is kept, so a step that runs again after a crash loses none. A final job stays, without its subject. It reads the records with the plain log reader and does not open them, so it needs no key: version 9 means a named project. When the log or its archive cannot be read, it keeps the jobs, and the old version then refuses the file. When the log has a version 9 record, the jobs reopen as jobs of `default` do. These jobs are left out of the list of reopened jobs. The failure report takes the number of removed jobs from that file and names its path. It says that the saved copy of the newer log still holds the data, and that the user must ask for the delete again if they return to it.
  - `crates/daemon/src/deletion/scan.rs` (`:208`), `deletion/command.rs`, `deletion/service.rs`, `deletion/preview.rs`, `deletion/exit_criteria/detect.rs`, `crates/daemon/src/mcp/delete.rs` | edit | pass the project. `scan.rs` splits the project off each record before it looks for rows or for citations. An event target carries its project, and an event of another project counts as not found. A page is taken for its citations only when it is in the project of the target, also when it lists no basis (`scan.rs:216`). A miss at `scan.rs:208` or `target.rs:105` would leave a fact or a summary readable that cites a deleted memory.
  - `crates/store/src/graph/deletion_log.rs`, `crates/store/src/graph/lineage.rs` | edit | the project in the subject queries. Two purge joins match on subject and scope alone, at `lineage.rs:190` and `:635`, and would keep or remove rows of another project. `Set::Subjects` holds pairs of project and subject, and the filters at `:275` and `:282` match both.
- Verification: `cargo test --locked -p liam-store` and `cargo test --locked -p liam-daemon`. The tests read rows with direct SQL, because the project view comes from WU-5. The purge joins and filters are tested in `crates/store/src/graph/tests/lineage.rs`.
- Tests:
  - Given Alice in `a` and `b` in a sealed log, when she is deleted in `a`, then `b` still reads her, before and after a rebuild.
  - Given Alice has an entity page, a retraction and a summary in `a` and `b`, when she is deleted in `a`, then all of these stay in `b`, and her mention state and suppressions in `a` are gone.
  - Given a fact and a summary in `a` that cite a memory of Alice in `a`, when she is deleted in `a`, then neither can be read, before and after a rebuild.
  - Given a page in `b` that lists no basis, when Alice is deleted in `a`, then the page in `b` keeps its text.
  - Given an event id of `b`, when `a` asks to delete that event, then it is not found and nothing changes.
  - Given `b` has a retraction for Alice and no node for her, when she is deleted in `a`, then the retraction in `b` stays, with no rebuild needed.
  - Given a pending delete in `a`, when the job file is written, then its version is 2, and the check at `delete_job.rs:307` refuses it when the known version is 1. The test calls that check with the version as an argument and asserts its error. With only default jobs the bytes equal those of today.
  - Given a pending delete of Alice in `a`, when a rollback puts back a log with Alice in `default` and no named project, then the job is gone, the file is version 1, and Alice in `default` stays. `dropped-delete-jobs.json` in the saved folder holds the job, and the report names that file and does not list the job as reopened.
  - Given that file cannot be written, when the step runs, then it fails and the job file has not changed.
  - Given a crash after the jobs were removed, when the step runs again, then the file still holds them and the report has the same number.
  - Given a finished delete in `a`, when the same rollback runs, then the job is still listed as done and has no subject.
  - Given the same rollback to a log with an unreadable segment, then the job stays and the report says why.
  - Given the same rollback to a log that has Alice in `a`, then the job for `a` is requested again.
  - Given a job file with no project, when it resumes, then it deletes in `default`.
  - Given a subject target with child scopes, when it runs in `a`, then no scope of `b` changes.
- Done When:
  - [ ] The preview counts rows of one project only.
  - [ ] No match on `LogPayload` in `crates/daemon/src` has a catch-all arm, outside tests.

### WU-8: Policy module and caller

- Requires: WU-5, WU-6, WU-7
- Goal: each tool call runs as a caller with a tenant, a project, a producer and an admin flag (#487, #490).
- Files:
  - `crates/daemon/src/main.rs` | edit | `mod policy;`.
  - `crates/daemon/src/policy.rs` | create | `Caller` and the services that the tools call. Only this module gets a `ProjectView` for a request.
  - `crates/daemon/src/mcp.rs`, `mcp/facts.rs`, `mcp/summaries.rs`, `mcp/feedback.rs`, `mcp/episode.rs`, `mcp/delete.rs`, `mcp/admin.rs`, `mcp/consolidate.rs`, `mcp/metrics.rs`, `crates/daemon/src/clusters.rs` | edit | call the services.
  - `crates/daemon/tests/code_hygiene.rs` | edit | a check that `mcp.rs` and `mcp/` do not call the store directly.
- Admin: the list in the config makes a client without a token an admin by its producer name, as today. A client with a token is an admin only when its entry in `clients.toml` says so, so a matching name in another tenant gives nothing.
- Verification: `cargo test --locked -p liam-daemon`
- Tests:
  - Given a token caller whose producer name is in the admin list of the config, when it calls `delete`, then it is refused. With the admin flag set, it is allowed in its own project only.
  - Given the input schema of every MCP tool, when the test reads it, then no property at any depth is named `project` or `tenant`.
  - Given a caller in `a`, when it uses each tool with an id, a handle or a subject of `b`, then the answer equals the one for a missing row.
  - Given feedback from `a` on a handle issued to `b`, when it is sent, then no verdict is recorded.
  - The tests for each tool come from one table. A test lists the tools of the server and fails when one has no row.
  - Given a caller that is no admin, when it calls `delete` or `consolidate`, then it is refused as today.
  - Given a caller in a named project that is no admin, when it calls `metrics`, then it is refused, because the readings cover the whole store. The default caller can still read them, as today.
  - Given one producer name in `a` and `b`, when `a` uses all its verdicts for the hour, then `b` still has its own.
  - Given a sample tool file that calls the store, when the hygiene matcher reads it, then it reports the line.
  - Given the default caller, when the existing tool tests run, then they pass with no change.
- Done When:
  - [ ] The hygiene check fails when a tool calls the store.

### WU-9: Client tokens

- Requires: WU-8
- Goal: a token decides the tenant, project and producer of a connection (#491).
- Files:
  - `crates/daemon/src/lib.rs` | edit | `pub mod clients;`, because `liam` and `liamd` both use it.
  - `crates/daemon/src/clients.rs` | create | `clients.toml`: name, project, producer, admin flag, token hash and creation time. File mode 0600, written through a temporary file under a lock.
  - `crates/daemon/src/bin/liam.rs` | edit | `liam client add <name> [--project <project>] [--producer <id>] [--admin]`, `list` and `revoke`. `add` prints the token once. The first client for a named project prints that the previous LIAM version cannot open the store any more, and asks for a yes or `--yes`.
  - `crates/daemon/src/transport/socket.rs` | edit | the check of the connecting uid, the first line, and the caller set before `serve`. Waiting for the first byte has no timeout, as today, because a host may start slowly. Once a byte arrives, the line has 10 seconds to end. A line longer than 4 KiB cannot be a token line, and its bytes go on to MCP unchanged.
  - `crates/daemon/src/upgrade/rollback.rs`, `crates/daemon/src/upgrade/rollback_tests.rs` | edit | when the old daemon is not ready and the config has `require_client_token`, the failure report names the setting and says to remove the line, because the old version refuses an unknown setting. The first upgrade to this release runs the rollback code of the release before it, so only the docs can say it there.
  - `crates/daemon/Cargo.toml` | edit | `getrandom` for the secret and `subtle` for the comparison, both in `Cargo.lock` today through other crates.
  - `crates/daemon/src/transport/proxy.rs` | edit | send the first line when `LIAM_CLIENT_TOKEN` is set.
  - `crates/daemon/src/health.rs` | edit | the readiness probe sends no token. It counts the "token required" refusal as ready, because only a running daemon can send it.
  - `crates/daemon/src/main.rs` | edit | the same rule for a stdio session.
  - `crates/daemon/src/config.rs`, `crates/daemon/src/default_config.toml`, `liam.toml`, `docs/reference/configuration.md` | edit | `require_client_token = false`. A test checks that the page names every setting. The page also says that an older version refuses a config file with this setting.
- Rules: hashes are compared in constant time by one named function, and the pull request shows its only caller. No unit test can prove the timing. A token never appears in a log line or an error. A revoked token also ends the access of an open session: each tool call checks whether `clients.toml` changed.
- Verification: `cargo test --locked -p liam-daemon`
- Tests:
  - Given no token, when a client connects, then it reads and writes in the default project under its declared name, as today.
  - Given a connection whose uid is not the uid of the daemon, when the check gets that uid from a test double, then the daemon refuses it and reads no line.
  - Given no token and `require_client_token = true`, when a client connects, then it gets an error and no data.
  - Given a wrong, revoked or malformed token, when a client connects, then it gets one error message, the same for all three, and never the default project.
  - Given a token for project `a` and producer `p`, when the client declares another name, then its writes carry `p` and `a`.
  - Given no token, when a client asks for a handle, an id or a subject of a named project, then the answer equals the one for a missing row.
  - Given `{"liam_client":2}`, a line with the key and no token, and a line with a token of the wrong type, when a client sends it, then it is refused.
  - Given an MCP `initialize`, another JSON line, bytes that are not JSON, or an `initialize` over 4 KiB, when a client sends it first, then the MCP session gets the same bytes.
  - Given a client that sends nothing for an hour on the paused clock and then sends `initialize`, then the session starts.
  - Given no named project yet, when `liam client add` names one with no terminal and no `--yes`, then it prints the warning, fails and writes nothing. With `--yes` it works. A second client for a named project gets no question.
  - Given `LIAM_CLIENT_TOKEN`, when the proxy starts, then its first line to the socket holds the token. Without it, the proxy sends nothing of its own. `liamd proxy --token x` fails as an unknown argument.
  - Given two calls of the token generator with tenant `work` as an argument, then each token starts with `liam_work_`, its decoded secret is 32 bytes long and it differs from the other. No tenant has to exist.
  - Given a new client, then `clients.toml` holds the SHA-256 of its token and not the token. The test computes the hash on its own.
  - Given `require_client_token = true`, when an upgrade runs, then it finishes.
  - Given a rollback with that setting on, when the old daemon is not ready, then the failure report names the setting.
  - Given `require_client_token = true`, when the readiness probe runs, then it reports ready.
  - Given one accepted and one refused connection with captured logs at the most detailed level, when both end, then no token and no part of its secret is in the logs.
  - Given `docs/reference/configuration.md`, when `the_configuration_page_documents_every_key_of_the_new_sections` in `config/docs.rs` runs, then it finds `require_client_token`.
  - Given an open session, when its token is revoked, then its next call fails.
  - Given a token line of 4096 bytes, then it is read as a token line. Given one of 4097 bytes, then its bytes go to MCP.
  - Given a first line that ends after 9.9 seconds on the paused clock, then it is accepted.
  - Given a first line under 4 KiB with no end, when 10 seconds pass, then the connection closes and others keep working. The timeout test uses the paused tokio clock.
- Done When:
  - [ ] The two upgrade tests are in `crates/daemon/src/upgrade/tests.rs` and `rollback_tests.rs`.

### WU-10: One runtime per tenant

- Requires: WU-9
- Goal: the code that opens a store and starts its background work is one type, and the default tenant uses it with no change in behaviour.
- Files:
  - `crates/daemon/src/tenant.rs` | create | `TenantRuntime`: store, log, keys, consolidation job, usage recorder, metrics and stop order.
  - `crates/daemon/src/tenants.rs` | create | `TenantName` with its check, and the paths of a tenant. It is in the library, because `liam` needs it for `--tenant`. `crates/daemon/src/lib.rs` gets `pub mod tenants;`.
  - `crates/daemon/src/main.rs` | edit | `mod tenant;`. `serve_until` builds the shared embedder and one `TenantRuntime`.
- Verification: `cargo test --locked -p liam-daemon`
- Tests: the existing start, stop and recovery tests pass with no change to their assertions. One new test: given a runtime that is stopped, when it opens again on the same files, then no lock is held and no record is lost. Another pins the literal Keychain account `log-master-key` for the default tenant, with the `KeychainItems` double. Another starts a runtime from the default config in a temporary `HOME` and finds the database at `.liam/data/liam.db`, the log in `.liam/data/log` and no `.liam/tenants`. A third does the same with custom paths in the config.
- Done When:
  - [ ] Manual check in the pull request: no assertion of an existing test changed.

### WU-11: Named tenants

- Requires: WU-10
- Goal: one daemon serves several tenants, each with its own database, log and key (#489).
- Files:
  - `crates/daemon/src/tenants.rs` | edit | the paths under `~/.liam/tenants/<name>/`.
  - `crates/daemon/src/tenant.rs` | edit | a registry that opens a tenant on its first valid token.
  - `crates/daemon/src/event_log.rs` | edit | the Keychain account `log-master-key/<name>`, or `liam.key` in the tenant directory when the key is a file.
  - `crates/daemon/src/clients.rs`, `crates/daemon/src/bin/liam.rs` | edit | `liam tenant list` and `delete`, and `--tenant` on `client`, `rebuild`, `stats`, `key` and `consolidate`.
  - `crates/daemon/src/transport/socket.rs`, `crates/daemon/src/transport/shutdown.rs`, `crates/daemon/src/main.rs` | edit | the accept loop asks the registry for the server of a connection, and a stop waits for the calls of every open tenant.
  - `crates/daemon/src/cli.rs` | edit | `--tenant` on `liamd delete`.
  - `crates/daemon/src/state_dir.rs`, `doctor.rs`, `uninstall.rs`, `uninstall/tests.rs` | edit | every tenant directory gets the same file modes, checks and removal.
- Rules: this work unit has no command that creates a tenant, and its tests create one in code. WU-12 adds the command, after an upgrade can protect a tenant. Every `--tenant` fails for a name with no tenant and creates nothing. `liam tenant delete` refuses `default`, refuses a tenant whose store lock is held, and needs `--yes` or an answer that repeats the name. The daemon checks the token before it opens a store. A tenant path comes only from a checked name and must not be a symbolic link. A tenant that fails to open gives its own clients an error, and the others keep working.
- Verification: `cargo test --locked -p liam-daemon`
- Tests:
  - Given an install with only `default`, when the daemon starts, takes writes and stops, then the list of its files equals the list from the same steps in WU-10, and no `tenants` directory exists.
  - Given tenants `default` and `work`, when both take writes, then their databases, logs and keys are in different places, and the key of one cannot open the log of the other.
  - Given tenant `work`, when it is deleted, then every file of `default` has the same bytes and its key still works.
  - Given a wrong token for `work`, when a client connects, then the store of `work` is not opened.
  - Given an unknown tenant, when `liam client add --tenant` or `rebuild --tenant` runs, then it fails and no directory appears.
  - Given a tenant that the daemon has open, `default`, or no confirmation, when `liam tenant delete` runs, then it refuses and every file stays.
  - Given a tenant directory that is a symbolic link, when a client with a valid token connects, then the tenant is not opened.
  - Given names of 1 and 32 valid characters and one with a leading digit, then they are accepted. Given 33 characters or a leading `-`, then they are refused.
  - Given names such as `..`, `a/b`, `Work` and `default`, when a tenant name is checked, then it is refused.
  - Given the `KeychainItems` double, when both tenants open, then `default` reads the literal account `log-master-key` and `work` reads `log-master-key/work`.
  - Given a call that runs in `work`, when the daemon stops, then the call finishes and both locks are released.
  - Given a damaged log in `work`, when its client connects, then that client gets an error and `default` still answers.
  - Tests use a fake Keychain and a temporary home.
- Done When:
  - [ ] An install with only `default` has the same files as before.

### WU-12: Upgrade of tenants, and the command that creates one

- Requires: WU-11
- Goal: `liam upgrade` protects each tenant as it protects the default store.
- Files: `crates/daemon/src/upgrade.rs`, `upgrade/system.rs`, `upgrade/rollback.rs`, `upgrade/journal.rs`, `upgrade/rollback_tests.rs`, `upgrade/tests.rs` | edit | snapshot, space check and database restore for every tenant. The migration step (`system.rs:446`) opens each tenant, so a schema error shows while the snapshot can still go back. `crates/daemon/src/bin/liam.rs` | edit | `liam tenant add`.
- Verification: `cargo test --locked -p liam-daemon`
- Faults: the tests inject them with the doubles in `upgrade/tests.rs`. `FakeStore` gets a list of tenants and fails a snapshot or a restore of a named one, and `FakeMigrator` fails a named one.
- Tests:
  - Given two tenants, when an upgrade fails its readiness check, then both databases go back and both logs stay.
  - Given a journal file written before this change, when the upgrade resumes, then it finishes the default store.
  - Given a rollback that stops after the first tenant, when it runs again, then it finishes the second.
  - Given a valid name, when `liam tenant add` runs twice, then the first run makes the tenant and the second says that it exists and changes nothing.
  - Given a tenant whose migration fails, when the upgrade runs, then it rolls back and the default store works on the old version.
  - Given a snapshot of one tenant that fails, when the upgrade runs, then no binary changes.
- Done When:
  - [ ] An old journal file without tenants still resumes.

### WU-13: Attack tests

- Requires: WU-12
- Goal: one suite tries to cross each boundary, and CI runs it (#493).
- Files:
  - `crates/daemon/tests/isolation.rs` | create | tests against a real `liamd` over its socket.
  - `crates/daemon/tests/compat_store.rs` | edit | the committed v0.2.0 store, opened with one named project added. The test works on a copy in a temporary directory, as the others there do (`copy_dir`).
- Verification: `cargo test --locked --workspace`
- Setup: each test has its own temporary `HOME`, a key file in place of the Keychain, and a short socket path under `/tmp` that is unique per test. The daemon is ready when the health probe says so, with no fixed waits.
- Tests: a table with one row for each MCP tool and two attackers, one in another project and one in another tenant. Each row uses a unique secret word in the victim's data. The word must not appear in any reply, and the victim's rows must not change. The table also covers guessed handles, a `same_as` edge planted in the database, a delete, a rebuild and error texts. One test fails when a tool exists that has no row in the table.
- Done When:
  - [ ] Manual check: the pull request shows the output of the suite with the project filter in `fetch_candidates` removed by hand, and at least one test fails in it.
  - [ ] `cargo test --workspace` in CI runs it with no special setup.

### WU-14: Docs and roadmap

- Requires: WU-13
- Goal: a user can set up a project and a tenant from the docs.
- Files:
  - `docs/concepts/isolation.md` | create | tenant, project, scope and producer, and what each one protects.
  - `crates/daemon/tests/disk_docs.rs` | edit | the test below.
  - `docs/operations/backup.md`, `docs/operations/upgrading.md`, `docs/operations/deleting-a-subject.md`, `docs/concepts/event-log.md`, `CHANGELOG.md` | edit | tenant backup, the return to an older version, and log version 9.
  - `docs/development/core-1.0-roadmap.md` | edit | isolation is v0.3.x and operational stabilisation is v0.4.x (`:86` and `:87`), with the diagram at `:95`.
- Verification: `playbook prose check docs/concepts/isolation.md` and `cargo test --locked -p liam-daemon --test disk_docs --test release_paperwork`
- `playbook prose check` is a tool on the developer's machine and not a check in CI.
- Tests: given `docs/concepts/isolation.md`, when the test reads it, then it finds four fixed sentences: the previous version cannot open a store after the first named project, a client without a token reads the default project until `require_client_token` is on, tokens do not stop a hostile program of the same user, and a return to the previous version after that needs the log from before the upgrade.
- Done When:
  - [ ] The docs say that tokens prevent mistakes between agents and do not stop a hostile program of the same user.
  - [ ] The docs say that a client without a token reads the default project until `require_client_token` is on.
  - [ ] The owner approved the new wording of #491 and #463.

## Ordering

| WU | Segment | Requires | Files | Parallel group |
|---|---|---|---|---|
| WU-1 | S1 | none | `crates/log/src/event.rs`, `crates/log/src/envelope.rs`, `crates/log/src/hash.rs`, `crates/log/src/dedup.rs`, `crates/log/src/compactor.rs`, `crates/log/src/migrate.rs`, `crates/log/src/reader.rs`, `crates/log/src/archive.rs`, `crates/log/src/envelope/tests.rs`, `crates/store/src/graph/projection.rs`, `crates/store/src/graph/replay.rs`, `crates/daemon/src/extraction/inputs.rs`, `crates/store/src/graph/tests/catch_up.rs`, `crates/daemon/tests/code_hygiene.rs` | P1 |
| WU-2 | S1 | WU-1 | `crates/log/src/hash.rs`, `crates/log/src/crypto/registry.rs`, `crates/log/src/envelope.rs`, `crates/store/src/graph/tiers/lineage.rs`, `crates/log/src/crypto/registry/tests.rs`, `crates/store/src/graph/tests/sealed.rs`, `crates/log/src/envelope/tests.rs`, `crates/log/src/envelope/tests/hint_tests.rs`, `crates/log/src/crypto/registry/tests/damage_tests.rs` | none |
| WU-3 | S2 | none | `crates/store/src/schema.rs`, `crates/store/src/migrate.rs`, `crates/store/src/graph.rs`, `crates/store/src/graph/fact_projection.rs`, `crates/store/src/graph/summaries.rs`, `bench/baseline.toml` | P1 |
| WU-4 | S3 | WU-1, WU-2, WU-3 | `crates/store/src/types.rs`, `crates/store/src/graph.rs`, `crates/store/src/error.rs`, `crates/store/src/graph/logged_plan.rs`, `crates/store/src/graph/logged_write.rs`, `crates/store/src/graph/projection.rs`, `crates/store/src/graph/replay.rs`, `crates/store/src/graph/rebuild.rs`, `crates/store/src/graph/backfill.rs`, `crates/store/src/graph/fact_write.rs`, `crates/store/src/graph/fact_write/batch.rs`, `crates/store/src/graph/arbitration.rs`, `crates/store/src/graph/fact_projection.rs`, `crates/store/src/graph/summaries.rs`, `crates/store/src/graph/rolled_back.rs`, `crates/store/src/graph/run_marker.rs`, `crates/store/src/graph/swept_by.rs`, `crates/store/src/graph/deletion_log.rs`, `crates/store/src/graph/lineage.rs`, `crates/store/src/graph/tiers/verify.rs`, `crates/store/src/graph/tiers/lineage.rs`, `crates/store/src/graph/tests/projects.rs`, `crates/store/src/graph/tests.rs`, `crates/daemon/tests/code_hygiene.rs` | none |
| WU-5 | S4 | WU-4 | `crates/store/src/graph/project_view.rs`, `crates/store/src/graph.rs`, `crates/store/src/backend.rs`, `crates/store/src/backends/libsql.rs`, `crates/store/src/graph/tiers/cold.rs`, `crates/store/src/graph/fact_read.rs`, `crates/store/src/graph/summaries.rs`, `crates/store/src/graph/node_events.rs`, `crates/store/src/graph/tests/project_reads.rs`, `crates/store/src/graph/tests.rs`, `crates/store/src/graph/tests/support.rs`, `crates/store/src/graph/tests/log_open.rs`, `crates/store/src/graph/tests/log_write.rs`, `crates/store/src/graph/tests/reembed.rs`, `crates/store/src/graph/tests/vector_reads.rs`, `crates/store/src/graph/tests/ingest_episode_scope_and_dedup.rs` | P2 |
| WU-6 | S4 | WU-5 | `crates/daemon/src/extraction/inputs.rs`, `crates/daemon/src/extraction/apply.rs`, `crates/daemon/src/maintenance/page.rs`, `crates/daemon/src/maintenance/steps.rs`, `crates/daemon/src/entity_page.rs`, `crates/daemon/src/summary/hooks.rs`, `crates/daemon/src/summary/tree.rs`, `crates/store/src/graph/summaries.rs`, `crates/daemon/src/consolidation/dedup.rs`, `crates/daemon/src/consolidation_job/tests.rs` | none |
| WU-7 | S5 | WU-4 | `crates/daemon/src/delete_job/target.rs`, `crates/daemon/src/deletion/scan.rs`, `crates/daemon/src/deletion/command.rs`, `crates/daemon/src/deletion/service.rs`, `crates/daemon/src/deletion/preview.rs`, `crates/daemon/src/deletion/exit_criteria/detect.rs`, `crates/daemon/src/mcp/delete.rs`, `crates/store/src/graph/deletion_log.rs`, `crates/store/src/graph/lineage.rs`, `crates/store/src/graph/tests/lineage.rs`, `crates/daemon/src/delete_job.rs`, `crates/daemon/src/upgrade/system.rs`, `crates/daemon/tests/code_hygiene.rs`, `crates/daemon/src/upgrade/rollback.rs`, `crates/daemon/src/upgrade/failure.rs`, `crates/daemon/src/upgrade/rollback_tests.rs` | P2 |
| WU-8 | S6 | WU-5, WU-6, WU-7 | `crates/daemon/src/policy.rs`, `crates/daemon/src/mcp.rs`, `crates/daemon/src/mcp/facts.rs`, `crates/daemon/src/mcp/summaries.rs`, `crates/daemon/src/mcp/feedback.rs`, `crates/daemon/src/mcp/episode.rs`, `crates/daemon/src/mcp/delete.rs`, `crates/daemon/src/mcp/admin.rs`, `crates/daemon/src/mcp/consolidate.rs`, `crates/daemon/src/mcp/metrics.rs`, `crates/daemon/src/clusters.rs`, `crates/daemon/tests/code_hygiene.rs`, `crates/daemon/src/main.rs` | none |
| WU-9 | S7 | WU-8 | `crates/daemon/src/clients.rs`, `crates/daemon/src/bin/liam.rs`, `crates/daemon/src/transport/socket.rs`, `crates/daemon/src/transport/proxy.rs`, `crates/daemon/src/main.rs`, `crates/daemon/src/config.rs`, `crates/daemon/src/default_config.toml`, `liam.toml`, `crates/daemon/src/health.rs`, `docs/reference/configuration.md`, `crates/daemon/src/upgrade/rollback.rs`, `crates/daemon/src/upgrade/rollback_tests.rs`, `crates/daemon/src/upgrade/tests.rs`, `crates/daemon/src/lib.rs`, `crates/daemon/Cargo.toml` | none |
| WU-10 | S8 | WU-9 | `crates/daemon/src/tenant.rs`, `crates/daemon/src/main.rs`, `crates/daemon/src/tenants.rs`, `crates/daemon/src/lib.rs` | none |
| WU-11 | S9 | WU-10 | `crates/daemon/src/tenant.rs`, `crates/daemon/src/event_log.rs`, `crates/daemon/src/clients.rs`, `crates/daemon/src/bin/liam.rs`, `crates/daemon/src/cli.rs`, `crates/daemon/src/state_dir.rs`, `crates/daemon/src/doctor.rs`, `crates/daemon/src/uninstall.rs`, `crates/daemon/src/uninstall/tests.rs`, `crates/daemon/src/transport/socket.rs`, `crates/daemon/src/transport/shutdown.rs`, `crates/daemon/src/main.rs`, `crates/daemon/src/tenants.rs` | none |
| WU-12 | S10 | WU-11 | `crates/daemon/src/upgrade.rs`, `crates/daemon/src/upgrade/system.rs`, `crates/daemon/src/upgrade/rollback.rs`, `crates/daemon/src/upgrade/journal.rs`, `crates/daemon/src/upgrade/rollback_tests.rs`, `crates/daemon/src/upgrade/tests.rs`, `crates/daemon/src/bin/liam.rs` | none |
| WU-13 | S11 | WU-12 | `crates/daemon/tests/isolation.rs`, `crates/daemon/tests/compat_store.rs` | none |
| WU-14 | S11 | WU-13 | `docs/concepts/isolation.md`, `docs/operations/backup.md`, `docs/operations/upgrading.md`, `docs/operations/deleting-a-subject.md`, `docs/concepts/event-log.md`, `CHANGELOG.md`, `docs/development/core-1.0-roadmap.md`, `crates/daemon/tests/disk_docs.rs` | none |

## Parallel Groups

- P1 (first): WU-1 and WU-3. Their file lists do not overlap.
- P2 (after WU-4): WU-5 and WU-7. Their file lists do not overlap.
- Everything else runs in order, because the work units share `graph.rs`, `mcp.rs`, `main.rs` or `bin/liam.rs`.

## Segments

Each segment is one pull request against `main`, in this order.

| Segment | Work units | Title |
|---|---|---|
| S1 | WU-1, WU-2 | Log format and identity with a project |
| S2 | WU-3 | Project columns |
| S3 | WU-4 | Writes and rebuild by project |
| S4 | WU-5, WU-6 | Reads and background work by project |
| S5 | WU-7 | Deletion by project |
| S6 | WU-8 | Policy module |
| S7 | WU-9 | Client tokens |
| S8 | WU-10 | Tenant runtime, no behaviour change |
| S9 | WU-11 | Named tenants |
| S10 | WU-12 | Upgrade of tenants and `liam tenant add` |
| S11 | WU-13, WU-14 | Attack tests and docs |

## Dependency Graph

```mermaid
graph LR
  WU1 --> WU2 --> WU4
  WU1 --> WU4
  WU3 --> WU4
  WU4 --> WU5 --> WU6 --> WU8
  WU5 --> WU8
  WU4 --> WU7 --> WU8
  WU8 --> WU9 --> WU10 --> WU11 --> WU12 --> WU13 --> WU14
```

## Confidence + open items

- Confidence: MEDIUM. The record, key and table changes follow code that was read for this plan. The split of `serve_until` in WU-10 is the least certain part.
- Open items:
  - The branch `feat/ranking-log-and-longmemeval` adds two tables to `schema.rs` and edits `mcp.rs`, `main.rs` and `feedback.rs`. It must merge before S1 starts. Its tables hold numbers and a lineage key, which includes the project after WU-2, and no query or memory text. They need no `project` column. It adds no log record type, so version 9 and the last variant stay free.
  - The memory cost of a second open tenant is not measured. WU-11 records the resident memory with one and with two tenants on the same machine, and the owner decides whether idle tenants must close.
  - The effect of the project filter on recall time is not measured. WU-5 runs `recall_bench` before and after, and a rise of more than 1 ms in the median total p95 goes to the owner.
