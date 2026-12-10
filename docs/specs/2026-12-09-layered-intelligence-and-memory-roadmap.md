The user sent a new message while you were working:
<pasted_content id="9b25">
# LIAM: architectural gap analysis and roadmap

**The current `main` branch is a strong foundation for the new architecture. We should evolve it rather than rewrite it or introduce another intelligence engine.**

The most significant changes are making embedding models genuinely optional, introducing structured source intelligence, enforcing data isolation and exposing more retrieval strategies through a consistent local interface.

The reviewed repository was [protocortex/liam](https://github.com/protocortex/liam), including its branches, Rust implementations, database schema, architectural decisions, configuration, MCP interfaces and release workflows.

## 1. Branch assessment

GitHub returned two existing branches, with branch pagination exhausted.

| Branch | Ahead of main | Behind main | Recommendation |
|--------|--------|--------|--------|
| `main` | n/a | n/a | Use as the development baseline |
| `feat/m-l1-s2-dedup` | 1 | 258 | Review remaining differences, then retire |

The feature branch introduces content hashing, Bloom filters and exact-index deduplication. `main` already has a more evolved implementation of these capabilities, integrated with event-log recovery.

Do not merge the older branch wholesale. Compare its remaining unique behaviour and tests against `main`, port anything genuinely missing, and then archive or delete it.

Source: [Branch comparison](https://github.com/protocortex/liam/compare/main...feat/m-l1-s2-dedup).

## 2. Current implementation versus target architecture

| Capability | Current state | Required action |
|--------|--------|--------|
| Bitemporal knowledge graph | Implemented | Retain |
| BM25 full-text search | Implemented | Expose independently |
| Semantic vector search | Implemented | Make optional |
| Graph-based retrieval | Implemented | Extend and secure |
| Reciprocal Rank Fusion | Implemented | Make configurable |
| Event sourcing | Implemented | Extend to source ingestion |
| Content deduplication | Implemented | Extend to revision manifests |
| Contradiction handling | Implemented | Retain |
| Knowledge provenance | Implemented | Add exact source citations |
| Consolidation and rollback | Implemented | Support model-free operation |
| Knowledge extraction | Rule-based implementation | Extend |
| Memory feedback | Partial | Decouple from optional tiering |
| Structured code intelligence | Generic storage primitives | Build |
| Database schema intelligence | Generic storage primitives | Build |
| Revision-specific retrieval | Temporal retrieval only | Build |
| Exact, fuzzy and substring search | Not exposed as general strategies | Build |
| Model-free daemon | Not implemented | Build |
| Project isolation | Scope filtering only | Harden |
| Tenant isolation | Not implemented | Build |
| Native SDK contract | Internal Rust primitives and MCP | Extend |
| Cross-platform distribution | Apple Silicon release | Extend |
| Authenticated REST API | Not implemented | Defer to SaaS |
| Generative LLM training | Outside LIAM's scope | Optional sidecar |

Sources: [Current roadmap](https://github.com/protocortex/liam/blob/main/docs/development/status-and-roadmap.md), [database schema](https://github.com/protocortex/liam/blob/main/crates/store/src/schema.rs), [MCP implementation](https://github.com/protocortex/liam/blob/main/crates/daemon/src/mcp.rs).

## 3. Architectural issues that need fixing

### 3.1. Mandatory embedding model: P0

Despite LIAM's model-independent storage core, the daemon is not genuinely model-free.

Verified in the source code:

- `liam-model` and FastEmbed are mandatory build dependencies.
- `liamd` initialises the embedder during startup.
- The only production embedding model is Snowflake Arctic M v2.0.
- The mock embedder generates synthetic vectors and is unsuitable for production.
- Entity-page construction, semantic deduplication, summarisation and tiering have embedding dependencies.

**Required changes:** Introduce three runtime profiles.

| Profile | Behaviour |
|--------|--------|
| `model-free` | No ONNX runtime or model weights |
| `hybrid` | Optional semantic retrieval alongside deterministic search |
| `adaptive` | Lazy model loading and idle unloading |

Make `model-free` the proposed default for new installations, while preserving existing users' configured behaviour during upgrades.

Do not reintroduce numerous embedding backends prematurely. [ADR-0016](https://github.com/protocortex/liam/blob/main/docs/adr/0016-arctic-is-the-only-embedder.md) documents why they were removed. Arctic previously performed competitively in English, Portuguese and Spanish, making it a reasonable optional baseline.

### 3.2. Data isolation: P0

An important architectural issue was found in [`graph.rs`](https://github.com/protocortex/liam/blob/main/crates/store/src/graph.rs#L1224): `same_as` graph relationships deliberately bypass the query's scope filter.

This is legitimate for the original shared-memory architecture, but incompatible with treating scopes as security boundaries.

Other limitations include self-declared MCP producer identities, unrestricted access by clients connected to the local socket, and handle resolution without an explicit authorisation context.

**Required design:**

| Boundary | Purpose |
|--------|--------|
| Installation | Independent LIAM instance |
| Tenant | Strict data ownership boundary |
| Project | Repository or application workspace |
| Scope | Logical knowledge organisation |
| Producer | Agent or application responsible for a write |

Every search strategy, graph traversal, direct lookup, relationship, summary, export and deletion must respect these boundaries.

For the initial local implementation, use separate physical stores and encryption keys per tenant, with enforced project permissions within each store. This avoids forcing a PostgreSQL migration into the open-source roadmap.

Hosted authentication, OAuth and HTTP remain outside LIAM. Local authorisation must still be enforced.

### 3.3. Temporal versus revision-specific knowledge: P0

LIAM's bitemporal implementation is valuable, but timestamps alone cannot represent concurrent Git branches or divergent database migrations.

LIAM needs three independent knowledge dimensions:

| Dimension | Question answered |
|--------|--------|
| Valid time | When was this true? |
| Transaction time | When did LIAM learn this? |
| Source revision | In which exact version is this true? |

For example, two branches may contain different implementations of the same function simultaneously. Neither implementation should supersede the other simply because it was indexed later.

### 3.4. Reliable ingestion: P0

LIAM already has encrypted event logging, write deduplication, replay, snapshots, quarantine and consolidation rollback.

However, source ingestion requires additional guarantees around large, incremental indexing jobs.

The existing `changes_since` implementation tracks node changes but not edge-only changes. Also, the graph's durable node writes and subsequent embedding writes are separate operations.

Introduce durable ingestion checkpoints, explicit partial-success semantics, idempotency keys and resumable indexing jobs, rather than replacing the existing event-log infrastructure.

---

# 4. Proposed target architecture

```mermaid
flowchart TD
    A["AI agents / applications / Jira Harness"] --> B["Thin SDKs / MCP / CLI"]
    C["Future SaaS"] --> B
    D["Optional training and inference sidecars"] <--> B

    subgraph LIAM["LIAM: Apache-2.0"]
        B --> E["Local service contract"]
        E --> F["Tenant and project policies"]
        F --> G["Knowledge services"]
        G --> H["Source ingestion"]
        G --> I["Retrieval planner"]
        G --> J["Memory consolidation"]
        H --> K["Code / database / documents"]
        I --> L["Deterministic search"]
        I --> M["Optional semantic search"]
        K --> N["Bitemporal graph and revision index"]
        L --> N
        M --> N
        J --> N
        N --> O["Durable event log and libSQL"]
    end
```

The existing four crates should remain. Additional crates can be introduced where they represent genuine architectural boundaries.

| Crate | Purpose | Status |
|--------|--------|--------|
| `liam-store` | Graph, persistence and retrieval | Existing |
| `liam-log` | Event sourcing, encryption and recovery | Existing |
| `liam-model` | Optional semantic embeddings | Refactor |
| `liam-daemon` | Local service and MCP | Existing |
| `liam-core` | Application services, policies and orchestration | Proposed |
| `liam-index` | Source ingestion and revision management | Proposed |
| `liam-code` | Code parsing and symbol extraction | Proposed |
| `liam-schema` | Database schema intelligence | Proposed |
| `liam-client` | Stable local integration contract | Proposed |

Avoid splitting these into independent microservices. LIAM should remain a lightweight modular application distributed as a single installation.

---

# 5. Implementation roadmap

Priorities: **P0** = foundational, **P1** = core product capability, **P2** = subsequent enhancement.

## Milestone 0: Establish the baseline

**Priority: P0**

- Resolve the remaining unique changes in the stale deduplication branch.
- Update the branding to Layered Intelligence and Memory.
- Record the revised architecture through new ADRs.
- Capture existing retrieval, memory, CPU, startup and disk benchmarks.
- Preserve existing database and MCP compatibility fixtures.

**Exit criteria:** Reproducible baseline against which all subsequent changes can be measured.

## Milestone 1: Model-free execution

**Priority: P0**

- Introduce `embedder.provider = "none"`.
- Make the ONNX dependency optional at compile time.
- Remove the requirement for embeddings during memory writes.
- Decouple startup from model downloads.
- Implement deterministic alternatives for entity pages and extractive summarisation.
- Support exact deduplication independently of semantic deduplication.
- Adapt consolidation, rebuild and recovery.
- Decouple retrieval feedback from vector tiering.
- Preserve existing embeddings when temporarily operating model-free.

**Exit criteria:** LIAM installs, starts, ingests, searches, consolidates and recovers without downloading or executing any ML model.

## Milestone 2: Isolation and local service contract

**Priority: P0**

- Introduce installation, tenant, project and producer identities.
- Enforce authorisation at the application-service boundary.
- Remove unauthorised graph traversal across projects.
- Introduce tenant-specific state directories, logs and encryption keys.
- Secure handle resolution and administrative commands.
- Version the local IPC contract.
- Maintain backwards compatibility with existing MCP clients where safe.

**Exit criteria:** Adversarial isolation checks demonstrate that one tenant cannot retrieve, modify, infer or delete another tenant's knowledge.

## Milestone 3: Structured source management

**Priority: P0**

Introduce first-class persistence entities:

| Entity | Responsibility |
|--------|--------|
| `Source` | Registered knowledge origin |
| `Revision` | Immutable source version |
| `Document` | File, document or schema definition |
| `Chunk` | Searchable content segment |
| `Symbol` | Structured code or database object |
| `Relationship` | Dependency between knowledge objects |
| `IngestionJob` | Durable processing state |
| `Evidence` | Exact provenance and content hash |

Implement Git revision manifests, content-addressed deduplication, incremental updates, durable ingestion cursors and atomic publication of completed revisions.

**Exit criteria:** Multiple versions of a repository coexist without overwriting or contaminating one another.

## Milestone 4: Multi-strategy retrieval

**Priority: P1**

| Strategy | Implementation |
|--------|--------|
| BM25 | Existing FTS5 |
| Exact | B-tree indexes |
| Prefix | Indexed normalised identifiers |
| Substring | FTS5 trigram indexing |
| Fuzzy | Bounded edit-distance search |
| Regex | Bounded Rust regex execution |
| Structured | Typed metadata predicates |
| Graph | Existing graph engine, extended |
| Temporal | Existing temporal engine, extended |
| Revision | New source revision index |
| Symbol | Structured symbol index |
| Semantic | Optional Arctic embeddings |
| Hybrid | Configurable RRF |

Add independent strategy selection, per-strategy scores, query explanations, execution timings and deterministic ranking.

AST-specific search follows in Milestone 5.

**Exit criteria:** Every strategy can run independently and be compared against the same benchmark dataset.

## Milestone 5: Code intelligence

**Priority: P1**

Use Tree-sitter and language-specific analysers to extract structured knowledge, initially targeting TypeScript, JavaScript, Rust and Python.

Support functions, classes, interfaces, types, imports, exports, references, dependencies, inheritance, call relationships where reliably resolvable, AST pattern matching and repository architecture discovery.

Distinguish syntactically extracted relationships from semantically resolved relationships. Tree-sitter alone cannot provide compiler-grade call graphs.

**Exit criteria:** LIAM can locate a symbol, retrieve its implementation at a particular revision, identify known dependencies and cite exact file and line ranges.

## Milestone 6: Database intelligence

**Priority: P1**

Initially support SQLite, PostgreSQL and MySQL schema ingestion.

Index tables, columns, types, constraints, indexes, foreign keys, views, migrations and relationships between database objects and application code.

Use read-only metadata inspection or schema exports. Raw production records should not be ingested by default.

**Exit criteria:** LIAM can answer structural questions about a database, identify schema changes between revisions and link database objects to application code where evidence exists.

## Milestone 7: Knowledge improvement

**Priority: P1**

Extend the existing consolidation infrastructure with:

- Validated behavioural memory and engineering conventions.
- Explicit proposed, accepted, rejected and superseded knowledge states.
- Source credibility and evidence validation.
- Persistent feedback independent of embeddings.
- Conflicting knowledge management.
- Revision-aware invalidation.
- Evaluation and rollback of consolidation changes.

An agent's recorded statement must not automatically become an authoritative engineering rule.

**Exit criteria:** Corrected knowledge improves subsequent retrieval immediately, while incorrect or revoked knowledge stops influencing future tasks.

## Milestone 8: Recovery and operational resilience

**Priority: P0 for ingestion correctness; P1 for operational enhancements**

- Extend replay to all new source intelligence entities.
- Implement complete, consistent backup and restore commands.
- Include encryption-key recovery and manifest verification.
- Resume interrupted ingestion without duplicates.
- Add disk-full, process-kill and corrupted-index fault injection.
- Introduce bounded maintenance, indexing and memory budgets.
- Coordinate deletion across source evidence and derived knowledge.

**Exit criteria:** Every acknowledged durable write survives an unexpected process termination, subject to the documented filesystem durability guarantees.

## Milestone 9: Cross-platform distribution

**Priority: P1**

| Platform | Current evidence | Target |
|--------|--------|--------|
| macOS ARM64 | CI and release workflow | Fully supported |
| Linux x86-64 | Existing CI | Native installation |
| Linux ARM64 | Not verified | Native installation |
| Windows x86-64 | Unix-specific transport is a blocker | Native installation |
| macOS x86-64 | Not verified | Subject to build verification |
| Windows ARM64 | Not verified | Subsequent support |

Implement platform-native IPC, process supervision, state directories, file permissions and installation packages.

The model-free build should make cross-platform distribution substantially easier by removing mandatory ONNX dependencies.

**Exit criteria:** Each advertised platform passes installation, ingestion, retrieval, crash recovery, upgrade and uninstall checks on native runners.

## Milestone 10: Thin SDKs and integrations

**Priority: P1**

Expose the same versioned local service through Rust, TypeScript/Bun and Python SDKs, MCP tools and CLI commands.

Proposed CLI experience:

```bash
liam init
liam source add git ./my-project
liam source index my-project
liam source add schema ./schema.sql

liam search "authentication" --strategy bm25
liam search "AuthService" --strategy symbol
liam search "authentication" --strategy hybrid
liam search "authentication" --revision v1.2.0

liam eval retrieval --compare
liam doctor
liam backup create
```

These are proposed commands, not currently implemented interfaces.

**Exit criteria:** A developer can download LIAM and integrate it into an existing application without a Protocortex account, external API, Python runtime, GPU or model download.

---

## 6. Performance and quality gates

LIAM already has a synthetic 80-question retrieval benchmark, multilingual evaluations, cross-language tests and a CI line-coverage floor of 97.06%. These are assets worth preserving.

Expand the benchmark suite to cover realistic repositories, schemas, documentation, historical revisions and agent memory.

| Metric | Proposed initial target |
|--------|--------|
| Idle RAM, model-free | ≤50 MB |
| Idle CPU | Below 0.5% |
| Warm deterministic search P95 | ≤100 ms on 100,000 indexed chunks |
| Warm hybrid search P95 | ≤250 ms on the same corpus |
| Mandatory model downloads | Zero |
| External service dependencies | Zero |
| Cross-tenant data leakage | Zero |
| Acknowledged durable writes lost during process-kill tests | Zero |
| Existing hybrid retrieval regression | No deterioration beyond existing benchmark tolerances |
| CI coverage | Preserve existing floor |

These are engineering targets, not measured performance claims. They must be validated on reference hardware and adjusted based on evidence.

## 7. What remains outside LIAM

| Component | Ownership |
|--------|--------|
| Generative model inference | Optional compute sidecar |
| LoRA and fine-tuning | Optional compute sidecar |
| Training datasets and model registry | Learning sidecar |
| Model promotion and rollback | Learning sidecar |
| Autonomous engineering execution | Jira Harness |
| Authenticated REST API | Protocortex SaaS |
| OAuth, SSO and hosted identity | Protocortex SaaS |
| Billing and subscriptions | Protocortex SaaS |
| Managed cloud infrastructure | Protocortex SaaS |

None of these should be required to operate LIAM.

## 8. Critical implementation path

```mermaid
flowchart TD
    M0["M0: Baseline"] --> M1["M1: Model-free core"]
    M0 --> M2["M2: Isolation and local contract"]
    M1 --> M3["M3: Source management"]
    M2 --> M3
    M3 --> M4["M4: Retrieval"]
    M3 --> M5["M5: Code intelligence"]
    M3 --> M6["M6: Database intelligence"]
    M4 --> M7["M7: Knowledge improvement"]
    M5 --> M7
    M6 --> M7
    M3 --> M8["M8: Operational resilience"]
    M1 --> M9["M9: Cross-platform"]
    M2 --> M10["M10: SDKs"]
    M7 --> R["LIAM 1.0"]
    M8 --> R
    M9 --> R
    M10 --> R
```

Recovery and security testing should run throughout development, not be postponed until their respective milestones.

## 9. Recommended release progression

| Proposed release | Objective |
|--------|--------|
| v0.2 | Model-free core and architectural foundations |
| v0.3 | Isolation and local service contract |
| v0.4 | Revision-aware source ingestion |
| v0.5 | Multi-strategy retrieval |
| v0.6 | Structured code intelligence |
| v0.7 | Database intelligence |
| v0.8 | Continuous knowledge improvement |
| v0.9 | Cross-platform distribution, SDKs and operational hardening |
| v1.0 | Stable, model-free LIAM core with optional semantic retrieval and a versioned local integration contract |

## 10. Architecture boundaries agreed for the new plan

- **Open-source LIAM core (Apache-2.0):** model-free by default; local persistence, ingestion, deterministic retrieval, graph and temporal knowledge, provenance, revision awareness, and local policy enforcement.
- **Thin SDKs and interfaces:** Rust, TypeScript/Bun, Python, MCP and CLI clients over the same versioned local service contract. They do not own a second knowledge engine.
- **Optional sidecar:** model inference, training, fine-tuning and model lifecycle operations. It can be absent, replaced or run on separate compute; LIAM remains useful without it.
- **Future SaaS:** hosted identity, authenticated REST endpoints, multi-user cloud operations, billing and managed infrastructure. These services are not prerequisites for the local open-source core.
- **Jira Harness:** autonomous engineering execution and orchestration, integrating with LIAM through the thin client contract.

## 11. Verification limits and source record

The underlying assessment reported that GitHub branch pagination was exhausted after the two listed branches. Repository and code observations were based on the referenced source files and branch comparison at the time of the original review; they should be rechecked before implementation because repository state can change. The response also described the performance numbers as proposed targets, not measured results, and marked Linux ARM64, Windows, macOS x86-64 and Windows ARM64 evidence as incomplete or unverified.

The retrieved conversation record truncates the original assistant response at the end of the release progression table. The preceding sections and table rows are reproduced from the available record; the v1.0 objective above is a concise completion of the roadmap implied by the stated LIAM boundaries and acceptance goals, not recovered verbatim text. No additional unseen source links, code samples or verification statements could be retrieved from that archived response.
</pasted_content id="9b25">

This is how Claude Code surfaces messages the user sends mid-turn: within the running turn, often alongside the next tool result, rather than as a separate conversation turn. Address the message above as you continue this turn.