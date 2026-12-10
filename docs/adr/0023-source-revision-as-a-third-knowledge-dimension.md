# ADR-0023: source revision as a third knowledge dimension

- **Status:** Proposed
- **Date created:** 2026-12-10
- **Date modified:** 2026-12-10

**Choices for review**

1. Source revision is a third dimension, next to valid time and transaction time. Rejected: put the revision in the scope string.
2. A revision-specific fact carries a source and an immutable revision id. Rejected: branch names as ids.
3. A fact with no revision stays revision-agnostic and behaves as it does today. Rejected: force a revision on every fact.
4. Supersede applies only within one revision lineage. Rejected: supersede across all revisions of a subject.
5. Queries take an optional revision. Rejected: a global "current revision" setting.
6. Branches are not modelled as valid time. Rejected: valid-time ranges per branch.
7. One store holds all revisions. Rejected: one store per revision.
8. Recommended: define lineage per source kind (Git: source plus ref; database: source plus migration chain id) and use a supersede matrix. Rejected: leave lineage undefined until M3. Cost: M3 must keep the definition, and other source kinds still need a definition then.

## Context

LIAM records two kinds of time. Nodes and facts carry `valid_from` and `valid_until` for when something is true. Nodes, edges and facts carry `tx_from` and `tx_to` for when LIAM knew it.

- **Nodes.** `valid_from`, `valid_until`, `tx_from`, `tx_to` (`crates/store/src/schema.rs:59-62`).
- **Edges.** `tx_from` and `tx_to` (`crates/store/src/schema.rs:104-105`).
- **Facts.** `valid_from`, `valid_until`, `tx_from`, `tx_to` and `closed_by` (`crates/store/src/schema.rs:253-257`). A fact is an immutable version, and only `tx_to` and `closed_by` are set later (`crates/store/src/schema.rs:233`).
- **Supersede closes the older version.** `supersede` takes the old node id and a new node (`crates/store/src/graph.rs:846`). A newer write replaces the older one for the same subject (`crates/store/src/graph/logged_plan.rs:347`, `crates/store/src/graph.rs:914`).

Time cannot express a source version. The roadmap (`docs/specs/2026-12-09-layered-intelligence-and-memory-roadmap.md` section 3.3, priority P0) gives the case: two Git branches hold different implementations of the same function at the same moment. Under time-only rules, whichever branch LIAM indexes last supersedes the other. Both are true in their own revision. The same problem appears for database migrations.

A third question is needed: in which exact version is this true?

## Considered Alternatives

### Encode the revision in the scope (effort: S)

- Trade-offs: no schema change. It overloads a free-form field that [ADR-0022](0022-installation-tenant-project-scope-and-producer-boundaries.md) treats as logical organisation. It cannot be queried by lineage or compared, and supersede would still run across scopes by subject. Rejected.

### Model branches as valid time (effort: M)

- Trade-offs: reuses the existing columns. Branches overlap in time and have no order, so valid-time ranges cannot hold two live versions of one subject without breaking the supersede rule. Rejected.

### One store per revision (effort: L)

- Trade-offs: perfect separation. A repository with many commits means many stores, no shared deduplication of unchanged content, and no query that compares revisions. It conflicts with the one-store-per-tenant design. Rejected.

### Add source revision as an independent dimension (effort: L, chosen)

- Trade-offs: a schema change, a new query parameter and new supersede rules. It fits the Source and Revision entities in M3, and the other two dimensions stay as they are.

## Decision

1. **Three independent dimensions.** Valid time asks when it was true. Transaction time asks when LIAM learned it. Source revision asks in which exact version it is true.
2. **A revision-specific fact carries a source and a revision id.** The revision id is immutable: a Git commit id or a database migration version. A branch or tag name is not an id, because it moves.
3. **A fact with no revision stays revision-agnostic.** It behaves as today. Existing data needs no migration to stay valid.
4. **Supersede applies only within one revision lineage.** A newer fact closes an older one only when both belong to the same lineage. Two branches can hold different facts for one subject at once, and neither supersedes the other because it was indexed later.
5. **Queries take an optional revision.** With a revision, a query returns facts visible in that revision, plus revision-agnostic facts. Without one, it behaves as today. [unverified] How a revision resolves to a lineage, such as a Git ancestry walk, is left to M3.
6. **The new entities are `Source` and `Revision`.** They are among the M3 entities in the roadmap (`docs/specs/2026-12-09-layered-intelligence-and-memory-roadmap.md` section 5, Milestone 3), with Document, Chunk, Symbol, Relationship, IngestionJob and Evidence.
7. **Implementation is M3, epic #494 (`docs/specs/2026-12-09-layered-intelligence-and-memory-roadmap.md` section 5, Milestone 3).** The exit test is that several versions of one repository coexist without overwriting or contaminating each other. Release 0.4 is the target in the roadmap (`docs/specs/2026-12-09-layered-intelligence-and-memory-roadmap.md` section 9).

8. **Lineage (recommended, for the owner to accept or change).** A lineage is the set of revisions that one supersede chain may span.
   - For Git, a lineage is the source plus the ref (branch or tag) the revision was indexed from.
   - For a database, a lineage is the source plus its migration chain id.
   - Lineage for other source kinds is left to M3. This ADR does not define it.
9. **Supersede matrix (recommended, for the owner to accept or change).**
   - A revision-specific fact never closes a revision-agnostic fact, and a revision-agnostic fact never closes a revision-specific one.
   - Within one lineage, a newer revision supersedes an older one.
   - Across lineages, nothing supersedes.
   - Old event-log entries that have no revision fields replay as revision-agnostic.
   - Rejected: leave lineage undefined until M3, because decision 4 cannot be built or tested without it. Cost: M3 must keep this definition, and a ref that is deleted or reused (a force-pushed branch) needs a rule then.

## Consequences

- **Branch-correct answers.** An agent can ask what a function did at a given commit, not only what the last index said.
- **A schema and event-log change.** New columns or tables, new event fields, and replay and rebuild must carry them. The bitemporal columns do not change.
- **More complex supersede.** The rule has one more key. Tests must cover cross-lineage writes, which must not close each other.
- **More storage.** Many revisions of one repository store more rows. Content-addressed deduplication in M3 limits this.
- **Revision ids must be trusted.** LIAM stores the id it is given and does not check it against a Git repository on its own.
- **A way back.** Facts with no revision keep working, so the feature can be left unused.
