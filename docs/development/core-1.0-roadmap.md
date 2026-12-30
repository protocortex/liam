# LIAM 1.0: core memory engine implementation roadmap

[Back to the development status](status-and-roadmap.md)

Status: proposed. Reviewed main at `e41593ca744e8ddd471e293b85880f368229e5f2`. Latest release: v0.2.2. The v0.2.1 epic (#626) is closed. Tracking epic: #641.

## 1. Objective

Finish LIAM as an independently usable, low-resource, local-first temporal memory engine. Make it a reliable foundation for the wider Algorithmic Intelligence platform without coupling the memory kernel to Banksia, Lockstep, Temporal, HTTP, an external database or AI inference.

Model-free operation is the default and the primary release gate. Arctic embeddings remain opt-in. The existing code and database intelligence roadmaps remain valuable; this proposal separates their delivery from the core memory release rather than deleting their issues.

This document is based on repository documentation, selected source files, release metadata and 131 unique open issues retrieved using ascending and descending issue searches. No builds, tests or benchmarks were executed as part of the review.

## 2. Current architecture

| Component | Implemented foundation | Remaining work |
|---|---|---|
| liam-store | Bitemporal graph, SQLite/libSQL backends, typed values, hybrid retrieval, clustering | Authorised traversal, structured and complete queries, revision consistency |
| liam-log | WAL, encrypted event log, Parquet compaction, replay, archive | Streaming scans, source replay, backup and key recovery, retention |
| liam-model | Optional Arctic embeddings through fastembed/ONNX | Keep opt-in; validate model-free build independently |
| liam-daemon | MCP, CLI, Unix socket, consolidation, health, metrics, shutdown and installation | Versioned service contract, bounded concurrency, host lifecycle, platform support |

Sources: [workspace](workspace.md), [tools](../reference/tools.md), [benchmark methodology](benchmarks.md), [status](status-and-roadmap.md), [Cargo.toml](../../Cargo.toml).

Selected code observations:

- `crates/store/src/graph.rs` uses hierarchical scope predicates. The existing M2 epic #485 explicitly identifies scopes as filters, not security boundaries, and describes same_as traversal and producer identity issues. Do not expose the present socket as a multi-tenant network service.
- `crates/daemon/src/store_open.rs` provides database and log opening functions. Reuse those paths behind an explicit authorised store lifecycle rather than duplicating the storage engine.
- `crates/store/src/backend.rs` exposes backend transactions. Document the actual acknowledged-write boundary across the authoritative event log and derived SQLite projection; do not assume two separate files are one atomic transaction.
- `crates/daemon/src/event_log.rs` contains master-key and registry handling. A managed deployment must inject state paths and key custody without depending on an interactive macOS login.
- `crates/daemon/src/transport.rs` separates Unix socket transport and ordered shutdown. Preserve local transports while introducing the M2 versioned contract; re-test old shutdown and backpressure findings before changing working code.
- `crates/daemon/src/receipt.rs` is an installation receipt, not a durable business-operation idempotency receipt.
- The recall contract returns ranked top-k results (k capped at 32). This is suitable for contextual retrieval, not guaranteed complete enumeration of facts used by deterministic solvers.
- Cargo declares Rust 1.89 as MSRV but documents that it is not tested in CI. Verify before promising support.

## 3. Architectural direction

```mermaid
flowchart TD
    A[Local MCP and CLI] --> C[Versioned authorised service contract]
    B[Rust and TypeScript clients] --> C
    H[External managed API adapter] --> C
    C --> I[Identity and authorisation]
    I --> T[Tenant store lifecycle]
    T --> S[liam-store]
    T --> L[liam-log]
    S --> Q[Exact temporal queries]
    S --> R[Ranked retrieval]
    S --> K[Knowledge consolidation]
    M[Optional liam-model] --> R
    L --> D[Per-tenant durable event log]
    S --> E[Per-tenant SQLite projection]
```

Use the existing M2 proposal for installation, tenant, project and producer identity. A tenant owns its state directory, database, log and keys. Project and producer authorisation applies within that tenant. Authorise every handle resolution, traversal, aggregate, mutation, export, delete and administrative operation, not just search filters. Deny by default and avoid revealing whether an inaccessible object exists.

A managed host should lazily open tenant stores, bound active stores and background maintenance, drain requests before eviction, and enforce one authoritative writer per store. Keep the tenant placement registry, cross-host leases/fencing, authenticated HTTP, API keys, billing and object storage outside LIAM. Do not share a live SQLite database between arbitrary pods. In the initial deployment use local durable volumes, one owner per store, and explicit failover through verified recovery.

## 4. Existing roadmap and scope dependencies

M0 (#469) and M1 (#475) are closed. Preserve their baseline and model-free acceptance gates.

| Existing epic | Current purpose | Core 1.0 treatment |
|---|---|---|
| #626 | v0.2.1 memory efficiency | Done in v0.2.1 and v0.2.2 |
| #485 M2 | Identity and isolation | Required in full |
| #494 M3 | Structured sources and revisions | Required for supported source ingestion; preserve Git revision semantics |
| #508 M4 | Independent retrieval strategies | Core subset required; symbol strategy #516 depends on code work; optional semantic work #517 stays opt-in |
| #519 M5 and #583-587 | Code intelligence and freshness | Separate specialised track, proposed |
| #526 M6 | Database intelligence | Separate specialised track, proposed |
| #532 M7 | Knowledge improvement | Core evidence and knowledge-state subset required; full M7 depends on M4, M5 and M6 |
| #502 M8 | Recovery and resilience | Required for supported source and memory operations |
| #540 M9 | Cross-platform distribution | Native release gates for every advertised platform |
| #546 M10 | SDKs and integrations | Rust and TypeScript/Bun plus supported CLI/MCP first; Python separately |

Important: #532 currently explicitly depends on #508, #519 and #526. The full #508 exit criterion includes all strategies, including symbol search. The full #546 exit criterion includes Python. Therefore the proposed narrower core 1.0 gate requires a maintainer-approved scope split, not a claim that M4, M7 or M10 are complete. Preserve existing epic dependencies and issue acceptance criteria; implement shared core prerequisites separately, then complete full epics in their original dependency order. If the split is declined, those full epics and their dependencies remain release blockers. No existing issues are closed, relabelled or reassigned by this plan.

## 5. Proposed delivery sequence

Release numbers after v0.2.1 are planning proposals. P0 gates apply to the proposed core scope; optional feature tracks retain existing priorities and issue definitions.

| Target | Work | Primary issues | Exit gate |
|---|---|---|---|
| v0.2.1 | Memory efficiency | #626, #616-625, #638, #639 | Existing measured footprint and allocation gate |
| v0.3.x | Operational stabilisation | #366-388, #564-568 (open items only) | Current model-free repro matrix; bounded concurrency and correct shutdown |
| v0.4.x | Identity and isolation | #485-493, #463, #642 | Separate tenant stores and keys, adversarial tests, safe lifecycle |
| v0.5.x | Structured sources | #494-501 | Idempotent resumable ingestion, atomic revision publication and exact citations |
| v0.6.x | Retrieval and complete queries | #509-515, #518, #643 | Independent CPU strategies and complete temporal enumeration |
| v0.7.x | Recovery and evidence lifecycle | #502-507, #533, #535-539, #461, #571, #644 | Recoverable acknowledged writes, verified backup, provenance, retry-safe mutations |
| v0.8.x | Distribution and contracts | #350, #540-545, #492, #547-548, #550-551 | Native lifecycle tests, stable Rust and TS contracts |
| v0.9.x | Production acceptance | #645 | Measured load, recovery, isolation and compatibility gates |
| v1.0.0 | Pilot and stable core release | #646, #641 | Supported scope approved, pilot evidence and maintainer sign-off |

```mermaid
flowchart LR
    M[Memory efficiency] --> O[Operational hardening]
    O --> I[Isolation]
    I --> S[Source revisions]
    S --> Q[Structured queries]
    S --> R[Recovery]
    Q --> E[Evidence lifecycle]
    R --> E
    I --> C[Versioned clients]
    O --> P[Native packaging]
    C --> G[Release acceptance]
    P --> G
    E --> G
    G --> U[Pilot and 1.0]
    S --> X[Code and database tracks]
    X --> Y[Full M7 knowledge improvement]
```

### 5.1 Memory efficiency

Start with #626. The 10k-fact model-free baseline reports 9.3 MB idle footprint, 22 MB startup peak, 28 MB consolidation peak and 19.7 MB retained afterwards. Its exit criterion is retained footprint at or below 11 MB on the stated fixture, plus measured improvement for each fix. Keep measurement methods and workloads comparable.

#639 reports 27.5 GB cumulative allocation churn during a 10k consolidation run, not peak memory; that run's reported peak was 23.2 MB. Profile the hot loop, explain the difference between fixtures and add a regression guard. #638 covers streaming Parquet scans. Follow existing #626 sub-issues including already completed work; do not reopen completed items without a failing reproduction.

### 5.2 Operational stabilisation

Triage all older open stress-test issues before implementation. #366, #369 and #374 describe earlier model-enabled workloads; re-run under current provider-none configuration and separately under the supported opt-in model. Do not extrapolate old model throughput to the model-free service.

Prioritise #373 consolidation/write concurrency, #375 bounded in-flight requests, #377 graceful shutdown, #386-388 failure and startup handling, and #564-568 installer and model lifecycle hardening where still reproducible. Address #370, #372, #379-380 according to current profile and feature support. Preserve acknowledged writes and observable errors when maintenance fails. Add bounded request queues, deadlines, cancellation, write timeout, and fair maintenance admission where required. Model-only work stays on its optional track.

### 5.3 Identity and isolation

Implement #486 identity, #487 authorised service layer, #488 safe same_as traversal, #489 separate stores and keys, #490 authorised handles/admin, #491 verified producer identity, #492 versioned IPC and #493 adversarial suite. #463 is the existing local account use case. #642 extends those boundaries for an external managed host without adding network dependencies.

Test malicious cross-tenant handle guesses, traversal, aggregate inference, source queries, log replay, cache reuse, deletion and maintenance. Reject unauthorised operations before opening another tenant's store. Host provisioning must not trust path strings supplied by callers.

### 5.4 Structured sources and revisions

Follow #494 and #495-501. Treat source identity and revision as first-class knowledge dimensions; temporal timestamps alone cannot distinguish concurrent branches. Preserve precise evidence citations and stable content fingerprints. Checkpoint ingestion, resume safely, deduplicate by documented content identity, publish a complete revision atomically and keep failed revisions invisible. Verify edge-only changes and node/embedding atomicity in #500, including the no-model path.

Use general structured source records as the minimum integration interface. Git-specific manifests remain supported by the existing roadmap. No connector marketplace, arbitrary document interpretation or production database row ingestion in this release.

### 5.5 Retrieval and exact facts

Implement the core strategy work in #509-515 and core retrieval evaluation in #518. Retain existing ranked hybrid recall and optional model semantics. The ranking log records each recall's candidates and score columns for later ranking measurement; see [ranking](../concepts/ranking.md). #643 adds a distinct complete query surface with typed predicates, authorisation, separate valid-time and transaction-time cutoffs, revision selection, stable pagination, evidence, conflict semantics and explicit completeness.

Do not present ranked retrieval as exhaustive. A downstream optimiser or simulator must receive every authorised matching fact from a consistent snapshot, or an explicit error/incomplete outcome. Preserve the distinction between an asserted fact, a verified source-backed fact and an inference. Define how contradictory claims are returned instead of silently resolving them with similarity or confidence scores.

Illustrative request, not a committed contract:

```json
{
  "contract_version": 1,
  "query": {
    "kind": "availability",
    "project": "operations",
    "valid_at": "2026-12-17T00:00:00Z",
    "known_at": "2026-12-17T12:00:00Z",
    "knowledge_states": ["accepted"],
    "predicates": [
      {"field": "site", "op": "eq", "value": "sydney"}
    ]
  },
  "page_size": 100,
  "cursor": null
}
```

The authenticated principal and authorised tenant are supplied by the service context, not trusted from the request. Finalise field names and time representations against existing bitemporal types. Return snapshot identity, typed results, provenance and a continuation cursor; absence of a continuation must mean complete enumeration within the declared snapshot and filters.

### 5.6 Recovery, retention and knowledge integrity

Implement #502-507 in dependency order. Define durability guarantees for the acknowledged log boundary, replay all supported source entities, make backup consistent during writes, test restore on a new machine with recovered keys, and verify deletion propagates to derived records and retained artifacts according to the documented retention policy.

#505 acceptance includes 1,000 random process kills, disk-full handling and corrupt-index recovery. #506 requires resource budgets for maintenance and indexing. #571 defines retention for old versions and log partitions; retention must not silently invalidate an advertised historical query or restore guarantee.

#644 adds durable operation receipts for ordinary remember/relate mutations and supported batches. #498 already covers ingestion-specific idempotency. Ensure retries with the same authenticated operation ID and canonical input return the original logical result; a different input with the same key is a conflict. Persist receipts through crash/replay; define expiry. Do not promise exactly-once external effects.

The core subset of #533 and #535-539 covers knowledge states, credibility, evidence validation, rule-based extraction, persistent feedback, conflict invalidation and safe consolidation. Implement shared prerequisites without claiming the full M7 epic complete. #534's engineering conventions and code/database-specific evaluation remain on the specialised track unless needed for core safety. Approve the split explicitly before freezing release scope.

### 5.7 Native distribution and clients

Follow #540-545: platform abstraction, Linux x86_64/ARM64, Windows named pipes and service, macOS x86_64, and native lifecycle CI. Prioritise Linux for managed deployments, retain macOS local experience, and test every advertised platform before claiming support. Confirm the declared MSRV and pin release toolchain. Support clean install, upgrade, crash recovery, uninstall and portability of authorised backups.

Follow #492, #547-548, #550-551 for versioned IPC, Rust SDK, TypeScript/Bun SDK and existing CLI/MCP compatibility. Thin clients contain no second knowledge engine. Use typed error codes, stable request/result types and golden compatibility fixtures. Python SDK #549 can follow core 1.0 only if the proposed M10 scope split is accepted. No mandatory Python runtime for consumers.

## 6. New implementation issues

Only missing cross-cutting requirements were created; reuse existing feature issues.

| Issue | Gap | Dependencies |
|---|---|---|
| #642 LI01 | Managed tenant store lifecycle | M2 isolation, separate stores, adversarial suite, budgets |
| #643 LI02 | Complete snapshot-consistent fact enumeration | M2, M3, structured/temporal retrieval |
| #644 LI03 | Retry-safe ordinary writes and durable receipts | M2, IPC, ingestion idempotency, recovery |
| #645 LI04 | Core production acceptance and measurement | All approved core gates and LI01-03 |
| #646 LI05 | Stable contract and external pilot | LI01-04, supported client and CLI/MCP work |

## 7. Remaining backlog treatment

| Work | Existing issues | Treatment |
|---|---|---|
| Broader intelligence umbrella | #460 | Preserve; no implied completion |
| Ontologies and external memory imports | #462, #464 | Future integrations |
| Code graph and Claude plugin | #465, #466 | Specialised track |
| Code extraction and query | #519-525, #583-601 | Separate code track, preserve nested epic gates |
| Database intelligence | #526-531 | Separate schema track |
| Symbol strategy | #516 | Requires code intelligence |
| Optional semantic strategy, embedder footprint and acceleration | #517, #351, #578, #582 | Optional model track |
| Model-enabled legacy stress findings | Applicable #366-388 | Reproduce, then classify as fixed, model-only or still blocking |
| Python SDK and specialised source tools | #549 and specialised parts of #550-551 | Follow supported core client delivery if approved |
| Remote HTTP/OAuth, connectors and ACP | Existing status roadmap marks remote transport and ACP unplanned | External platform or future demand-driven work |

This categorisation covers the retrieved issue families; it does not close or rewrite individual issues. Recheck issue status and dependencies before each implementation PR. Existing roadmap issues are authoritative for their own acceptance criteria.

## 8. Production validation

Use the existing deterministic retrieval gate and baseline script in [benchmarks](benchmarks.md). Measure model-free independently of optional Arctic inference. Start with 1k, 10k and 100k facts, then increase only within safe resource limits. Record commit, hardware, OS, compiler, backend, model profile, fixture shape, active tenants and concurrency.

| Test area | Acceptance evidence |
|---|---|
| Memory | #626 footprint target, #639 allocation profile and regression check |
| Retrieval | Golden recall/nDCG baseline, exact fact and temporal fixtures, source revision isolation |
| Throughput | Mixed reads, writes and maintenance; p50/p95/p99 latency, throughput, CPU/RSS/allocations |
| Tenancy | #493 adversarial tests, many cold and active stores, idle eviction, concurrent open and failover |
| Durability | #505 kill/disk-full/corruption tests, consistent backup, fresh-host restore and key recovery |
| Retry | Lost acknowledgement, duplicate key and conflicting payload across restart |
| Lifecycle | Native install, upgrade, drain, uninstall, packaging and supported MSRV |
| Security | Dependency/licence audit, hostile input, authorisation and retention tests |
| Pilot | Independent consumer using stable public service or client contract, no AI model |

Derive service budgets from measured data, not invented SLAs. Use bounded read and write concurrency, tenant memory accounting, maintenance limits and fair admission. Report both CPU time and wall latency. Publish supported workload limits and explicit degraded/error outcomes. Keep test data synthetic or authorised; do not publish private customer evidence.

## 9. Deployment and integration boundary

Initial managed deployment: external Rust API adapter, LIAM service on durable local volumes, per-tenant database/log/key, one store owner and bounded active-store cache. The host manages identity, tenant placement and keys, quotas, audit, telemetry, backups and recovery routing. A single-node pilot is not a high-availability service. At scale add tenant placement, fenced ownership and verified failover rather than allowing concurrent arbitrary access to shared SQLite files.

```mermaid
flowchart TD
    A[External intelligence API] --> B[Authenticated tenant router]
    B --> C[LIAM service contract]
    C --> D[Tenant A owner]
    C --> E[Tenant B owner]
    D --> F[Tenant A database and log]
    E --> G[Tenant B database and log]
    F --> H[Authorised encrypted backup]
    G --> H
    W[External durable workflow activities] --> A
    A --> X[Other computational engines]
```

Durable workflow Activities call LIAM through the external host. Pin facts to a consistent snapshot for deterministic computation, use stable operation IDs on mutation, return compact references instead of large payloads, and retain enough evidence to reproduce business decisions. Do not equate workflow execution history with LIAM's knowledge log. No Temporal dependency or API gateway inside the engine.

First reference integration: ingest typed availability and resource facts, retrieve the exact authorised facts at a fixed temporal snapshot, pass them to a separate deterministic consumer, then record decision provenance and observed outcomes with retry-safe operation IDs. Use synthetic fixtures; the engine need not depend on or redistribute other repositories.

## 10. Definition of done

- [ ] Maintainer agrees the core 1.0 scope and resolves existing M4/M7/M10 dependency conflicts.
- [x] #626 measured memory gate passes.
- [ ] No unresolved critical model-free correctness, security or recovery issues.
- [ ] Adversarial tenant/project/producer isolation tests pass.
- [ ] Every acknowledged durable mutation survives recovery within documented filesystem guarantees.
- [ ] Complete temporal fact queries, revision publication, evidence states and retry-safe writes are verified.
- [ ] Resource budgets, backpressure and graceful drain are tested under load.
- [ ] Backup, restore, deletion, retention and key recovery procedures are verified.
- [ ] Advertised native platforms, client contracts, migrations and release packaging pass CI.
- [ ] Model-free installation and operations need no model download, GPU or external inference.
- [ ] Independent pilot and measured performance report are accepted.
- [ ] Release publication is explicitly approved by the maintainer.

Start with #626, not a new feature. Preserve the existing roadmap and release process. No source changes, tests, releases or production readiness are claimed by this planning document.
