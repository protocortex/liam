# ADR-0022: installation, tenant, project, scope and producer boundaries

- **Status:** Proposed
- **Date created:** 2026-12-10
- **Date modified:** 2026-12-10

**Choices for review**

1. A tenant is a separate physical store, event log and encryption key. Rejected: one store with a tenant column.
2. A project is a permission enforced inside one store. Rejected: a store per project.
3. A scope is a logical grouping, not a security boundary. Rejected: scopes as the security boundary.
4. A producer is an identity taken from the connection. Rejected: the self-declared MCP client name.
5. `same_as` traversal stays inside the caller's project. Rejected: keep the cross-scope bridge.
6. Local stores stay on libSQL. Rejected: move to PostgreSQL now.
7. Hosted auth, OAuth and HTTP stay outside LIAM. Rejected: ship an HTTP server in the core.
8. Recommended: a project is a column `project TEXT NOT NULL DEFAULT 'default'` on nodes, edges and facts. Rejected: a scope prefix. Cost: a schema change and a backfill on upgrade.
9. Recommended: each client gets a token from `liam client add`, and the daemon also checks the connecting uid. Rejected: one socket per tenant (more sockets and launchd units, no producer identity inside a tenant), and peer credentials alone (one uid runs every agent). Cost: clients must store and send a token.
10. Recommended: one daemon serves every tenant, each with its own store, log and key, opened on first use. Rejected: one daemon per tenant. Cost: one process holds every open tenant, so a crash affects all of them.

## Context

The owner's roadmap (`docs/specs/2026-12-09-layered-intelligence-and-memory-roadmap.md` section 3.2, priority P0) found that LIAM has scopes but no isolation. Scopes suit one shared memory, and they give no security.

- **`same_as` bypasses the scope filter.** After the scoped fetch, `same_as` ids that were not hydrated are fetched again with no scope (`crates/store/src/graph.rs:1224-1237`). The comment says the bridges are "exempt from the query's own scope filter" (`crates/store/src/graph.rs:1224`). The closure comes from `same_as_closure` (`crates/store/src/graph.rs:1297`).
- **Scope is a nullable column.** Nodes carry `scope TEXT` (`crates/store/src/schema.rs:56`). It is a filter, not a permission.
- **The producer is self-declared.** The socket handler reads the client name from the MCP `initialize` message and maps it to a producer id (`crates/daemon/src/transport/socket.rs:363-368`, `crates/daemon/src/mcp/producer.rs:34-46`). A client chooses its own name.
- **The socket has no per-client authorisation.** [unverified] The roadmap (`docs/specs/2026-12-09-layered-intelligence-and-memory-roadmap.md` section 3.2) says any client that reaches the local socket has full access. This ADR did not re-audit the socket permissions.
- **Handles resolve without a caller.** [unverified] The roadmap (`docs/specs/2026-12-09-layered-intelligence-and-memory-roadmap.md` section 3.2) says handle resolution has no authorisation context. This ADR did not trace it.
- **One store, one key.** The default config has one `database_path` (`crates/daemon/src/default_config.toml:12`) and one master key (`crates/daemon/src/default_config.toml:115-118`).

Hosted authentication is a different problem. A hosted service has users and credentials. LIAM runs on one machine for one user or one application.

## Considered Alternatives

### One store with a tenant column (effort: M)

- Trade-offs: simple to build and one file to back up. One missed `WHERE` leaks data across tenants, and every tenant shares one key and one log. Deletion and export need per-row care. Rejected.

### PostgreSQL with row-level security (effort: XL)

- Trade-offs: strong, proven tenancy for hosted use. It adds a server to a local, single-install product and breaks the libSQL storage and the event-log design. The roadmap says to avoid forcing this into the open-source core (`docs/specs/2026-12-09-layered-intelligence-and-memory-roadmap.md` section 10). It stays a SaaS concern. Rejected for the core.

### Scopes as the security boundary (effort: S)

- Trade-offs: no new concept. Scopes are free-form, nullable and cross-linked on purpose, so they cannot carry a guarantee without losing their use. Rejected.

### Separate stores per tenant, permissions per project, scopes for organisation (effort: L, chosen)

- Trade-offs: strong isolation by construction. More files, keys and open handles to manage, and no cross-tenant query at all.

## Decision

1. **Installation.** One LIAM instance with its own state directory.
2. **Tenant: a separate physical store.** Each tenant has its own database, event log and encryption key, in its own state directory. No code path reads two tenants at once.
3. **Project: a permission inside a store.** A project is a repository or application workspace. The application-service layer checks the caller's project permission on every operation.
4. **Scope: logical organisation only.** It groups knowledge inside a project. It is not a security boundary, and no check depends on it.
5. **Producer: identity from the connection.** The producer is set by LIAM from how the caller connected, not from a name the caller sends. The self-declared client name may stay as a label.
6. **`same_as` stays within the caller's project.** The unscoped second fetch at `crates/store/src/graph.rs:1224-1237` gives way to a project-bounded fetch. Traversal skips a `same_as` edge to another project.
7. **Every operation respects the boundaries.** This covers search of every strategy, graph traversal, direct lookup by id or handle, relationships, summaries, export and deletion.
8. **Hosted auth stays outside.** OAuth, SSO, REST and HTTP belong to the future SaaS. Local authorisation is still enforced inside LIAM.
9. **Implementation is M2, epic #485 (`docs/specs/2026-12-09-layered-intelligence-and-memory-roadmap.md` section 5, Milestone 2). Older in-repo specs put multi-tenant work at M6 (`docs/specs/2026-07-31-liam-gbrain-architecture-roadmap-design.md:128`, `docs/specs/2026-08-11-multi-consumer-substrate-roadmap-amendment-design.md:47`). The 2026-12-09 roadmap moves isolation to M2 and replaces that plan.** The exit test is adversarial: one tenant cannot retrieve, modify, infer or delete another tenant's knowledge. Release 0.3 is the target in the roadmap (`docs/specs/2026-12-09-layered-intelligence-and-memory-roadmap.md` section 9). Backwards compatibility with existing MCP clients is kept where it is safe.

10. **Project representation (recommended, for the owner to accept or change).** Nodes, edges and facts get a column `project TEXT NOT NULL DEFAULT 'default'`. Existing rows backfill to `default` on upgrade. The `same_as` bridge fetch (`crates/store/src/graph.rs:1224-1237`) bounds by the caller's project. Rejected: a scope prefix, because scope is not a security boundary (decision 4). Cost: a schema change and a backfill on upgrade.
11. **Producer and tenant identity (recommended, for the owner to accept or change).** Each client gets a token from a new `liam client add` command. The token is stored hashed in the tenant config. The daemon also checks the connecting uid with peer credentials on the Unix socket. The token selects the tenant and the producer. Clients that send no token keep working: they map to the `default` tenant and project under their self-declared name, which is today's path (`crates/daemon/src/transport/socket.rs:363-368`). A setting `require_client_token` (default false until v1.0) turns that off. Rejected: one socket per tenant, which needs more sockets and launchd units and gives no producer identity inside a tenant. Rejected: peer credentials alone, because one uid runs every agent and so it cannot tell producers apart. Cost: every client that wants isolation must store and send a token.
12. **Process model (recommended, for the owner to accept or change).** One daemon serves every tenant. Each tenant has its own store, log and key, opened on first use. Rejected: one daemon per tenant, because memory and CPU grow with tenant count and the owner is focused on idle memory. Cost: one process holds every open tenant, so a crash or a leak affects all of them.

## Consequences

- **Real isolation for local multi-tenant use.** A bug in a query cannot cross a tenant, because the data is in another file under another key.
- **A breaking change for `same_as`.** Cross-project `same_as` links stop contributing to recall. Users who relied on them need to keep both sides in one project.
- **More moving parts.** Key management, backup and recovery now run per tenant. Existing single-store installs become one default tenant. [unverified] The migration path is an M2 task.
- **Producer trust changes.** Writes keep a producer id, now one that LIAM can vouch for. Old records keep their self-declared ids.
- **No cross-tenant features.** Search across tenants is not possible by design.
- **A way back.** A future ADR can add a PostgreSQL backend behind the same service boundary.
