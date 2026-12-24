# Tools

[Back to the docs index](../README.md)

`remember` and `recall` are the core pair, and nine more tools cover reading,
review and admin.

Point a client at `liamd` and it exposes eleven tools. This page has the field
tables for `remember`, `recall`, `timeline` and `relate`. The other seven are
documented in the pages linked here:

| Tool | What it does | Documented under |
|---|---|---|
| `clusters` | Lists memory clusters, largest first. | [Reading modes and provenance](../concepts/reading-modes.md) |
| `summaries` | Lists or shows the summaries LIAM wrote. | [Summaries](../concepts/summaries.md) |
| `facts` | Lists the facts held about a subject. | [Reading facts](../concepts/extraction.md#reading-facts-the-facts-tool) |
| `feedback` | Says whether a `recall` result was right. Works with tiering off; the tiering throttle keys still apply. | [Tiering](../concepts/tiering.md) |
| `relate` | Links two memories by handle. | below |
| `metrics` | Shows LIAM's own metrics and active alerts. | [Metrics and alerts](../operations/metrics-and-alerts.md) |
| `delete` | Previews what a deletion would destroy. Admin only. | [Deleting a subject](../operations/deleting-a-subject.md) |
| `consolidate` | Runs one consolidation now. Admin only. | [Consolidation](../concepts/consolidation.md) |

`remember` records a fact.

| Field | Required | Notes |
|---|---|---|
| `kind` | yes | A label: `decision`, `fact`, `symbol`, `episode`. By default an `episode` is deleted 30 days after it is written. Use another kind for memory you want to keep. |
| `label` | yes | Short title. |
| `content` | yes | The text to embed and store. |
| `scope` | no | Partition by project or agent. Trimmed; ASCII letters, digits, `-`, `_`, `/`; up to 200 characters; no leading/trailing `/` or empty segment (`//`). |
| `subject` | no | Identity. A new value with the same subject supersedes the old. |
| `attributes` | no | A JSON object of extra fields the store returns as written. Rejected if it is not an object or is too large. |
| `valid_from` | no | Backdated "true as of" time, in epoch milliseconds. Omitted means now. |
| `confidence` | no | A number from 0.0 to 1.0. Omitted means 1.0. |
| `episode` | no | More facts and the edges between them, written in one step with this fact. |

`kind`, `label`, `subject`, an entity's `name` and `entity_type`, and an edge's `kind` each take up to 500 characters. So does the `type` of `relate`.

`recall` retrieves the best matches in store order.

| Field | Required | Notes |
|---|---|---|
| `query` | yes | Text; embedded for the vector channel too. Up to 4000 characters; empty, whitespace-only and NUL-containing queries are rejected. Only the first 64 distinct words (case-insensitive) reach the lexical channel; words past the 64th distinct one reach only the vector arm. |
| `kind` | no | Restrict to one kind. |
| `scope` | no | Restrict to one partition. Same format as `remember`'s `scope`. |
| `k` | no | How many hits to return (default 8, range 1 to 32; larger values are clamped to 32). Recall fuses a pool of twice `k`, at least 16 and at most 32, then returns the first `k`. |
| `as_of` | no | Point-in-time recall, in epoch milliseconds. A past time shows the version of each subject that was live then. Omitted means now. |
| `mode` | no | Only `strict` is supported. `infer` is refused. |

## Degraded replies

Every `recall` reply carries a structured `degraded` list next to the text.
An empty list means the reply used every step it was meant to use. A reason in the
list means a step did not run or failed, and the reply is still useful.

| Reason | Meaning |
|---|---|
| `embed_failed` | The embedder failed. The search used keywords only. |

When the list has reasons, the first line of the text is a marker that names each
reason with a short hint, for example
`(degraded: embed_failed, searched by keyword only)`. The body follows on the next
line. Several reasons appear in the order they happened, each once.

A reply sets `isError` when the call failed: the retrieval deadline passed, the
store failed, or the query was invalid. `recall` also sets it when called with `mode` set to `infer`. A cancelled call stays a normal reply with the text `recall cancelled`.

Each degraded reason also adds one to the `degraded_replies` metric, labelled with
the tool and the reason. See [Metrics and alerts](../operations/metrics-and-alerts.md).

`timeline` shows an entity's compiled page and the mentions behind it, most
recent first. The page is built from the stored sentences about the entity, never
from text a model wrote (see [Reading modes](../concepts/reading-modes.md#entity-pages)).

| Field | Required | Notes |
|---|---|---|
| `entity` | yes | Handle or unambiguous prefix, as shown by `recall`. |
| `limit` | no | How many mentions to show (default 50, max 200). A capped result ends with an "(more mentions exist)" trailer instead of claiming an exact total. |
| `mode` | no | Only `strict` is supported. `infer` is refused. |

`relate` records a relationship between two memories.

| Field | Required | Notes |
|---|---|---|
| `from` | yes | Handle of the source memory, as shown by `recall`. A full id works too. |
| `to` | yes | Handle of the target memory. |
| `type` | yes | Relation type, for example `mentions`. Lower-cased on write. `supersedes` is reserved for version history and refused. |
