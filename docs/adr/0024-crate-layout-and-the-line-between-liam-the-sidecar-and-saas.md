# ADR-0024: crate layout and the line between LIAM, the sidecar and SaaS

- **Status:** Proposed
- **Date created:** 2026-12-10
- **Date modified:** 2026-12-10

**Choices for review**

1. Keep the four existing crates. Rejected: merge them into one crate.
2. Add each new crate only when the milestone that needs it starts, with milestones taken from the roadmap file. Rejected: create all five crates now. Recommended within this choice: build the M2 policy layer as a module inside `liam-daemon` first, and extract `liam-core` when `liam-client` needs it (M10). Rejected: extract `liam-core` in M2 as the roadmap lists, because M2 would then carry the isolation change and a crate extraction together. Cost: the policy code moves later, in one more refactor. This departs from the roadmap's crate table and needs the owner's call.
3. One process and one install, no microservices. Rejected: split into services.
4. `liam-model` becomes optional. Rejected: keep it a mandatory dependency.
5. The LIAM core is Apache-2.0 and works with no account, no network service and no model. From the roadmap, no alternative considered.
6. SDKs are thin clients over one versioned local contract. Rejected: SDKs that carry their own knowledge engine.
7. Inference and training live in an optional sidecar. Hosted identity, REST and billing live in a future SaaS. From the roadmap, no alternative considered.
8. The crate-to-milestone mapping. The milestones for `liam-index` (M3), `liam-code` (M5) and `liam-schema` (M6) follow the features that the roadmap places in those milestones (`docs/specs/2026-12-09-layered-intelligence-and-memory-roadmap.md` section 5). The roadmap names no milestone for `liam-core` or `liam-client`, so the timing of `liam-core` (extracted when `liam-client` needs it, M10) and of `liam-client` (M2, growing in M10) is this ADR's proposal, and it departs from the roadmap's crate table.

## Context

The workspace has four crates: `liam-store`, `liam-log`, `liam-model` and `liam-daemon` (`Cargo.toml` members `crates/*`, with `crates/daemon`, `crates/log`, `crates/model`, `crates/store`). The workspace license is Apache-2.0 (`Cargo.toml:7`).

- **The daemon depends on all three others** (`crates/daemon/Cargo.toml:25-27`).
- **The store depends on the log** (`crates/store/Cargo.toml:20`), not on the model.
- **The model crate wraps fastembed and ONNX Runtime** (`crates/model/Cargo.toml:8`, `crates/model/Cargo.toml:15`).

The roadmap (`docs/specs/2026-12-09-layered-intelligence-and-memory-roadmap.md` section 4) proposes five more crates and says to add them where they mark a real architectural boundary. It also says to avoid microservices. Sections 7 and 10 of the roadmap set who owns what.

[ADR-0021](0021-model-free-by-default.md) makes the model optional. [ADR-0022](0022-installation-tenant-project-scope-and-producer-boundaries.md) needs a policy layer. [ADR-0023](0023-source-revision-as-a-third-knowledge-dimension.md) needs a place for source ingestion.

## Considered Alternatives

### Create all five new crates now (effort: M)

- Trade-offs: the layout is visible early. The crates would be empty or guesses, and each boundary would be drawn before its code exists. Wrong lines are costly to move. Rejected.

### Split into services (effort: XL)

- Trade-offs: independent deploys and scaling. LIAM is a local tool. Services add network contracts, auth between parts, several installs and more failure modes, with no user gain. The roadmap rejects it. Rejected.

### Merge everything into one crate (effort: M)

- Trade-offs: simple build. It loses the compile-time boundary between the log, the store and the optional model, and the model cannot be left out cleanly. Rejected.

### Keep four crates and grow them by milestone (effort: S now, chosen)

- Trade-offs: each new crate arrives with its first real code and tests. A crate may start inside an existing crate and move out later, which costs one refactor.

## Decision

1. **Keep the four crates.** `liam-store`, `liam-log`, `liam-model` and `liam-daemon` stay.
2. **Add a crate only when the milestone that needs it starts.** The milestone for each crate comes from the roadmap (`docs/specs/2026-12-09-layered-intelligence-and-memory-roadmap.md` section 5), except where marked as this ADR's proposal.
   - `liam-core` (application services, policies, orchestration): recommended, for the owner to accept or change: M2 builds the policy layer as a module inside `liam-daemon`, and `liam-core` is extracted when `liam-client` needs it (M10). This departs from the roadmap's crate table. Rejected: extract `liam-core` in M2 as the roadmap lists, because M2 would then stack two risks, the isolation change and a crate extraction. Cost: the policy code moves once more later.
   - `liam-client` (the stable local contract for SDKs): M2 for the versioned contract, and it grows in M10 with the SDKs.
   - `liam-index` (source ingestion and revision management): M3.
   - `liam-code` (code parsing and symbol extraction): M5.
   - `liam-schema` (database schema intelligence): M6.
   The roadmap names the purpose of each crate (`docs/specs/2026-12-09-layered-intelligence-and-memory-roadmap.md` section 4) and the milestone of its feature (section 5). It names no milestone for `liam-core` or `liam-client`.
3. **One process, one install, no microservices.** LIAM stays a modular application shipped as a single install.
4. **`liam-model` becomes optional**, behind the build feature set in [ADR-0021](0021-model-free-by-default.md).
5. **The product line.**
   - **LIAM core, Apache-2.0:** model-free by default. Local persistence, ingestion, deterministic retrieval, graph and temporal knowledge, provenance, revision awareness and local policy enforcement.
   - **Thin SDKs and interfaces:** Rust, TypeScript/Bun, Python, MCP and CLI over one versioned local service contract. They own no second knowledge engine.
   - **Optional sidecar:** model inference, training, fine-tuning and model lifecycle. It can be absent, replaced or remote, and LIAM works without it.
   - **Future SaaS:** hosted identity, authenticated REST, multi-user cloud operation, billing and managed infrastructure. None is needed to run the core.
   - **Jira Harness:** autonomous engineering execution. It uses LIAM through the client contract.

## Consequences

- **A stable workspace now.** No empty crates and no churn.
- **Planned refactors.** Policy code that starts in `liam-daemon` in M2 moves to `liam-core` when `liam-client` needs it (M10). Each move needs its own PR and test pass.
- **A clear rule for scope creep.** A request for REST, OAuth, billing or training goes to the SaaS or the sidecar, not to the core.
- **A lighter core.** The optional model keeps the default build and install small.
- **One contract to keep stable.** Every SDK follows the versioned local contract, so a contract change is a change for all of them.
- **A way back.** Crates can merge again, and the line can move through a new ADR.
