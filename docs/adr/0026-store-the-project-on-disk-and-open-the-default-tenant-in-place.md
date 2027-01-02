# ADR-0026: Store the project on disk and open the default tenant in place

- **Status:** Accepted, 2026-12-30. Builds on [ADR-0022](0022-installation-tenant-project-scope-and-producer-boundaries.md) and replaces none of its decisions.
- **Date created:** 2026-12-30
- **Date modified:** 2026-12-30

## Context

[ADR-0022](0022-installation-tenant-project-scope-and-producer-boundaries.md) set the identity model. A tenant is a separate store, log and key. A project is a permission inside a store, held in a column `project TEXT NOT NULL DEFAULT 'default'` on nodes, edges and facts. Four points stay open, and epic #485 cannot start without them.

**The log does not hold a project.** `liam rebuild` recreates the database from the event log. A logged node has a `scope` and a `producer` and no project (`crates/log/src/event.rs:70`). Logged facts and summaries also have only a scope (`FactRowEffect`, `DerivedArtifact` in the same file). With the column alone, a rebuild puts every row in `default`.

**Identity inside a store ignores the project.** Five mechanisms decide whether two writes are the same thing, and none knows about projects:

| Mechanism | What it uses today | Effect of two projects with the same values |
|---|---|---|
| Version lookup, `by_subject_query` (`crates/store/src/graph.rs:319`) | subject, scope, producer | A save in project B closes the memory of project A. |
| Content hash, `encode_node` (`crates/log/src/hash.rs:77`) | kind, label, content, producer, scope, subject and more | An identical save in B counts as a duplicate, and B gets the id of A's memory. |
| Lineage key, `subject_key` (`crates/store/src/graph/tiers/lineage.rs:41`) | scope, subject, producer | A and B share tiering and feedback, and a purge by lineage reaches both. |
| Encryption key group, `key_for_subject` (`crates/log/src/crypto/registry.rs:209`) | scope, subject | Deleting a subject in A destroys the key that seals B's rows. |
| Fact key, `KEY_FILTER` (`crates/store/src/graph/fact_write.rs:44`) | subject, predicate, scope | A fact in B closes the current fact of A. |

Four more tables hold one row or one set of rows per scope: `entity_mention_state`, `fact_suppressions`, `summaries` and `summary_tree_state` (`crates/store/src/schema.rs`). ADR-0022 does not list them.

**The rule for clients without a token has two versions.** ADR-0022 lets them into the default tenant and project until v1.0. Issue #491 says that a client with no token gets no tenant data.

**The path for existing stores is open.** ADR-0022 calls it a task for this milestone. Issue #463 proposes to move the store to `~/.liam/data/default/`. Today the database is at `~/.liam/data/liam.db` (`crates/daemon/src/default_config.toml:12`), the log is at `~/.liam/data/log` (line 34 of the same file), and the master key is the Keychain item `log-master-key` (`crates/daemon/src/event_log.rs:28`). A user can change the first two paths.

## Decision Drivers

- A rebuild from the log must give the same store, projects included.
- One project must not close, reuse or delete a memory of another project.
- Most installs will have one tenant and one project. They should pay nothing: no rewrite, no new key and no larger log.
- `liam upgrade` can return to the old version when the new daemon does not start. That version must be able to read the log that the new one wrote. The log already supports this: it stores each record under the lowest version that can hold it (`crates/log/src/event.rs:414`).
- Existing MCP clients keep working without a change to their config.

## Considered Alternatives

### A. Write the project in each new log record (effort: M)

- Raise the log version, add a `project` field to each row and include it in each hash and key.
- Trade-offs: one record layout and one hash rule. The previous version cannot read any record written after the upgrade, even on an install that uses no projects. Stored hashes and lineage keys no longer match new ones, so both need a rewrite, and the version of the hash scheme must change (`crates/log/src/hash.rs:53`).

### B. Keep the project in the database only (effort: S)

- Add the column and leave the log as it is.
- Trade-offs: the smallest change. A rebuild loses each project assignment. The hash and key collisions stay.

### C. Keep the project in a separate file that maps nodes to projects (effort: M)

- The log format stays the same, and a rebuild reads the file.
- Trade-offs: a second source of truth that a crash can leave out of step with the log. A backup without the file loses the boundary, with no error. The collisions still need a fix.

### D. Write the project only when it is not `default` (effort: M, chosen)

- A record for a named project uses a new log version with a `project` field. A record for `default` keeps today's layout, hash and keys.
- Trade-offs: an install without projects sees no change on disk, and the previous version can still read its log. The code has two layouts to maintain and test. Once a store holds a record for a named project, an older version refuses its log.

### Where the default tenant lives

- **Move the store to `data/default/` during an upgrade (effort: L).** All tenants get the same layout. The move touches the database, the log, the key file, the snapshots and any custom path, and a failure part way puts existing data at risk.
- **Leave it where it is (effort: S, chosen).** The default tenant is the store that the config names today. The layout then has one exception to document.

## Decision

1. **The log holds the project when it is not `default`.** Node, fact, suppression and summary records for a named project use a new log version with a `project` field. A record without the field belongs to `default`. Old records need no rewrite. The record format has no optional fields, so the project is a wrapper around the whole record, and one record belongs to one project. In a sealed log the project name is encrypted with the rows, and only the fact that a record has a named project stays readable. An edge record needs no field, because both of its ends must be in one project, and a rebuild copies the project from them.
2. **Identity includes the project.** The version lookup and the fact key filter on it. The content hash, the lineage key and the encryption key group include it when it is not `default`, and keep today's bytes when it is. The new forms use their own tag or prefix, so no named project can produce the value of a default one.
3. **Four more tables get the column.** `entity_mention_state`, `fact_suppressions`, `summaries` and `summary_tree_state` gain `project TEXT NOT NULL DEFAULT 'default'`. It joins the primary key where the scope is part of that key. The upgrade recreates the tables whose key changes and copies their rows.
4. **A client without a token reaches the default tenant and the default project, and nothing else.** This keeps ADR-0022's rule. Other tenants, and named projects in the default tenant, need a token. A token that is wrong or revoked is an error, and the client does not fall back to `default`. The setting `require_client_token`, which ADR-0022 decided and this work adds, turns access without a token off. Issue #491 must change to match.
5. **The default tenant stays in place.** It uses the configured `database_path`, log directory and master key, and the Keychain item keeps its name. A new tenant gets `~/.liam/tenants/<name>/` with its own database, log and key registry, and the Keychain item `log-master-key/<name>`. `default` is a reserved name. This replaces the layout proposed in #463.

**Why not the others.** A makes each install pay for a feature that most will not use, and it breaks the return to the previous version. B loses data on a rebuild. C can lose the boundary without an error. The move to `data/default/` adds a risk to existing data and gives the user only a tidier folder.

## Consequences

- An upgrade changes the database schema and leaves the log, the keys and the file locations as they are.
- The previous version cannot write to a database whose keys changed, because its `ON CONFLICT` clauses name the old key. `liam upgrade` is safe, because its rollback puts the old database back from the snapshot (`crates/daemon/src/upgrade/rollback.rs:5`). A user who swaps the binaries by hand must restore the snapshot or run `liam rebuild` into a new database.
- A pending delete job for a named project must not reach the previous version, which would ignore the project and delete the subject in `default`. The job file gets a new version when it holds such a job, and the previous version already refuses a version that it does not know (`crates/daemon/src/delete_job.rs:307`). When a rollback puts back a log from before the first named project, the rollback moves those jobs to a file in the saved folder and names it in its report, because the restored log does not hold their data and the saved copy of the newer log does.
- Two projects can hold the same subject, text and producer as two separate memories. Deleting the subject in one leaves the other readable.
- After the first record for a named project, the previous LIAM version cannot open that store. `liam upgrade` can then return to it only with the log from before the upgrade, as it does today for a changed log format. The docs and the command that creates a project must say this.
- Any local program of the same user can read the default project until `require_client_token` is on. This is true today.
- Tokens keep one agent from reading or changing the memory of another by mistake. They do not stop a hostile program of the same user, which can read the database files and the environment of another process.
- Tests must cover both layouts: a rebuild with two projects, a hash and key comparison that shows `default` did not change, and a store from an earlier release.
- The roadmap table in `docs/development/core-1.0-roadmap.md` lists isolation under v0.4.x. The owner moved it to v0.3 on 2026-12-30, so the table needs an update.
- **Left to the plan:** how a token names the projects it allows, and how a connection picks one. ADR-0022 says that a token selects the tenant and the producer, and does not mention projects.

## Architecture Diagrams

Current state: one store, and no identity uses a project.

```mermaid
flowchart LR
    A[Client in project A] --> S[Save]
    B[Client in project B] --> S
    S --> I[Identity: subject, scope, producer]
    I --> L[(Event log, no project)]
    L --> D[(Database)]
    L -->|rebuild| D
```

Proposed state: the token selects the store and the project, and identity includes the project.

```mermaid
flowchart LR
    N[Client without a token] --> T0[Default tenant, default project]
    K[Client with a token] --> T[Tenant and project from the token]
    X[Client with a wrong token] --> E[Error]
    T0 --> I0[Identity as today]
    T --> P{Project is default?}
    P -->|yes| I0
    P -->|no| I1[Identity with the project]
    I0 --> L0[(Log record in today's layout)]
    I1 --> L1[(Log record with a project field)]
    L0 -->|rebuild| D[(Database with a project column)]
    L1 -->|rebuild| D
```

File layout with one extra tenant.

```mermaid
flowchart TD
    H[~/.liam] --> D[data: default tenant, unchanged]
    H --> T[tenants]
    T --> W[work: own database, log and key registry]
    KC[Keychain service liam] --> K0[log-master-key: default]
    KC --> K1[log-master-key/work]
```
