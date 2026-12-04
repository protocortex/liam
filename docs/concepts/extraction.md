# Extraction

[Back to the docs index](../README.md)

Extraction derives subject, predicate, object facts from the event log and
stores them beside the nodes and edges. It is off by default. Turn it on with
`extraction.enabled = true` in `liam.toml`. It runs inside the daemon's
consolidation job, so a fact appears after the next run, not at `remember` time.
`recall` is unchanged: facts are read through the `facts` tool only.

Extraction uses rules only, and no model runs. The rules find dates, links,
identifiers and mentions of known entity pages. Every fact must be grounded in
the text of the events it cites or it is dropped.

## Keys

Every key lives under `[extraction]` in `liam.toml`. A key left out keeps its
default, and an unknown key fails at load. The shipped `liam.toml` lists them
all.

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Off makes the whole hook a no-op. |
| `max_events_per_run` | `200` | Events each pass reads per run. A larger log is worked through over several runs. |
| `min_event_chars` | `40` | Shorter events are skipped. |
| `max_event_chars` | `8192` | The rules read at most this many characters of one event. |
| `max_competing_per_key` | `5` | Competing facts one single-valued key may hold. |
| `default_trust` | `0.5` | Trust of a source `trust` does not name. |
| `trust` | empty | The `[extraction.trust]` table, below. |
| `predicates` | empty | The `[extraction.predicates]` table, below. |

All counts must be at least `1`, and every trust value must lie in `[0.0, 1.0]`.

The keys of the old model extractor were removed. A key that chose the model,
such as `extraction.provider`, stops the config load with an error that names
it. A tuning key, such as `extraction.port`, is ignored with a warning. See the
[Configuration](../reference/configuration.md) page for both lists.

## Trust and arbitration

`[extraction.trust]` maps a source name, the producer that wrote the event, to a
score in `[0.0, 1.0]`. The name `backfill` stands for history backfilled from a
database that predates the log.

```toml
[extraction.trust]
notetaker = 0.9
backfill = 0.3
```

A fact's trust is the maximum over the sources that support it. `LogEvent.trust_score`
is ignored, because live writes do not set it.

Arbitration applies to single-valued predicates only, and decides at write time:

- A fact with the same object as a live one only adds a source.
- A different object closes the live fact when its trust is at least the live
  one's, so a tie goes to the newer evidence. The closed fact stays readable as
  history.
- A lower-trust fact does not close a higher-trust one. It is stored beside it
  as a competing fact, and the `facts` tool marks both `competing: yes`. A key
  holds at most `max_competing_per_key` of them, and the weakest is retracted
  when it overflows.
- Recency is the evidence time of the cited events (the earlier of observed and
  ingested time), not the time of the run, so a restated old event cannot
  displace newer evidence.

Many-valued predicates never destroy each other.

This is a scoped departure from ADR-0006. That decision keys a fact's identity
on subject, scope and producer so a producer never closes another's fact. The
`facts` table has no producer column and arbitrates by trust instead. `nodes`
keeps the ADR-0006 rules.

The store keys facts on the subject exactly as written, so the extractor trims and
lower-cases every subject, as the `facts` tool does for its query. Without that, a fact stored as `Iris Pinto` would never be found by `iris pinto`.

## Predicates

The vocabulary is closed. Built in:

| Predicate | Cardinality | Notes |
|---|---|---|
| `lives_in` | one | Matches when one place contains the other ("Sydney" and "Sydney, Australia"). |
| `works_at`, `has_title`, `status` | one | |
| `born_on` | one | The object must be a date found in the text. |
| `knows`, `member_of`, `mentioned_in`, `references_date`, `references_url`, `references_id` | many | |

`[extraction.predicates]` overrides a built-in or declares a new one. Each entry
may set `cardinality` (`"one"` or `"many"`), `match` (`"exact"` or `"contains"`)
and `grounding` (`"text"` or `"date"`). Fields left out keep the built-in value,
and a predicate that is not declared at all is many-valued, which never destroys
a fact.

```toml
[extraction.predicates]
works_at = { cardinality = "many" }
reports_to = { cardinality = "one" }
```

## Reading facts: the `facts` tool

`facts` is read-only. It takes a `subject` (trimmed and lower-cased) and
optionally `scope` (that scope and its descendants), `as_of`, `believed_at` and
`limit` (default 20, at most 100). Times are epoch milliseconds.

Facts are immutable versions with two time axes. Valid time (`valid_from`,
`valid_until`) says when the fact held in the world. Transaction time (`tx_from`,
`tx_to`) says when the store believed it. A change never edits a row: it closes
the old version by setting its `tx_to` once, and inserts the new one, so earlier
belief stays exact. `open` means the end of time.

- `as_of` alone asks what is true at that instant, as believed now.
- `believed_at` asks what the store believed at that instant. With `as_of` as
  well, it asks what the store believed then about that other instant.

Each result lists the claim, `trust`, `confidence`, the extractor, the valid and
recorded ranges, the scope, `competing` when it applies, and the ids of the
supporting log events.

The schema names the columns `valid_from`, `valid_until`, `tx_from` and `tx_to`,
plus `evidence_at` (the recency above), `lineage_id` (stable across versions of
one claim), `object_key` (the normalized object that equality uses) and
`closed_by`. These differ from the names in the original brief.

## Rebuilding

Facts are rebuilt from the event log, which records every fact decision. A run
that is rolled back stays gone after a rebuild.

An older install may leave a `<database>.extraction-cache.jsonl` file beside the
database. LIAM no longer writes to it, and you may delete it.

The store can retract a fact so a restated old event does not revive it
(`retract_fact`, with an option to restore what the fact replaced). No tool
exposes it yet.
