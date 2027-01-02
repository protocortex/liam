# Ranking and the ranking log

[Back to the docs index](../README.md)

`recall` orders memories with a fixed formula. LIAM also keeps a log of what each recall ranked, so that a later change to the order can be measured on real recalls. The log is on by default. Nothing reads it yet, and `recall` returns the same text with the log on or off.

## The order

Each recall runs a keyword search and a vector search, and it also adds a few cold memories when tiering is on. Each search gives its own rank list. A memory's fused score is the sum, over the lists it appears in, of `weight / (rrf_k + rank + 1)`, where `rank` starts at 0 and `rrf_k` is 60. The keyword and vector lists weigh 1, and the cold list has a weight of its own. A lineage's net counted verdicts then add a bonus of at most `ranking.feedback_weight` (0.1) of one top rank, and take the same from a lineage with wrong verdicts. A neighbour pulled in through the graph gets the weight of `expansion_weight` (0.5). The final score is:

```text
score = rrf × confidence × decay × expansion weight
```

where `rrf` is the fused score with the verdict bonus added. `recall` sets no half life, so `decay` is 1. Memories sort by score, highest first, and ties keep the order they were written in. The reply holds the first `k`. The log holds the whole pool of twice `k` (at least 16, at most 32), so one recall writes up to 32 rows.

## What is logged

One row per ranked memory, shown or not, in the table `ranking_examples`:

| Column | Meaning |
|---|---|
| `recall_id` | A new id for each recall. Rows of one recall share it. |
| `position` | The place in the final order, from 0. |
| `lineage_key` | The memory's lineage, the chain of versions of one subject. A later version of the memory shares it. |
| `at` | The time of the recall, in milliseconds. It is the time `recall` ran, not the time the row was written. |
| `feature_version` | The version of this column set, so a trainer can tell rows apart. Now 1. |
| `shown` | 1 for the first `k` rows, the ones in the reply. |
| `expanded` | 1 when the memory came in as a graph neighbour, not from a search. |
| `vector_used` | 1 when the query had an embedding. 0 when the embedder failed or is not loaded. |
| `filtered` | 1 when the recall had a `kind` or a `scope`, because its pool is then different. |
| `lexical_rank`, `vector_rank`, `cold_rank` | The rank in each list, or empty when the memory was not in it. |
| `bm25` | The keyword score, higher is better, or empty. |
| `vector_similarity` | The cosine similarity, or empty. |
| `rrf` | The fused score, with the verdict bonus. |
| `feedback` | The verdict bonus that is part of `rrf`. |
| `confidence` | The memory's confidence. |
| `score` | The final score above. |
| `age_ms` | The recall time minus the memory's `valid_from`. |
| `content_chars` | The length of the memory's text, in characters. |
| `query_terms` | The number of distinct words in the query. |
| `matched_terms` | How many of those words appear in the memory's label or text. |

The table `ranking_signals` holds what happened to a memory after a recall showed it. It holds three kinds of row, by `source`: a `verdict`, written when a client calls `feedback`, a `replaced`, written when a save gives a shown memory a new version, and a `linked`, written when a save or `relate` links a shown memory to another. One row says which recall is credited (`recall_id`), the memory's lineage (`lineage_key`), the source, `correct` and the time (`at`). `correct` is 1 for a right verdict and 0 for a wrong one. A later verdict on the same recall and lineage replaces the earlier one.

A verdict credits the newest recall of the same connection, in the last 30 minutes, that showed the memory's lineage. A connection keeps its last 32 recalls for this. Another connection's recall is never credited, even for the same memory. Versions of a memory share a lineage, so a verdict on an older version of a memory credits the newest recall that showed any version of it. A verdict the throttle refused writes no signal, and neither does a verdict when the connection has no recall in the last 30 minutes.

`replaced` and `linked` are weak hints that the memory was on topic, and their `correct` is empty. A `replaced` signal is written for a `remember` with a `subject`, and for each fact with a `subject` in an episode, when the save wrote a new version of a lineage a recall showed. The newest recall from before the replacement, of the same connection and in the last 30 minutes, gets the credit. A repeated direct save of the same text returns the live memory and gives no new signal. A repeated episode writes a new version each time, so it does. A `linked` signal is written for both ends of a `relate`, and for each existing memory an episode edge names, once per memory in one episode. It credits the newest recall that showed the memory, as a verdict does.

Both kinds are sent only after the save worked. The save does not wait for them, and its reply stays the same. A save on a connection with no recall in the last 30 minutes sends nothing. Each producer may send 240 of these signals an hour, `replaced` and `linked` together, over all its connections. Over that limit the save still works and no signal is written. The limit is separate from the verdict limit.

A recall with `as_of`, a recall with no match, and a failed, timed out or cancelled recall write nothing.

## What the log holds about people and text

The log holds numbers and the lineage key. It holds no query and no memory text. The lineage key can hold a subject, a scope and a producer name in plain text, as it already does in the verdict table. Treat the log as data that holds names, and leave the key out of anything you export or share.

`liamd delete` removes a subject's rows from both tables. A retention sweep removes the rows of lineages that no longer exist. A `liam rebuild` from the same log keeps the tables, because a replay cannot recreate them, and a rebuild from another log clears them. The tables are not in the event log, so a consolidation rollback, which restores an older copy of the database, also drops the rows logged since that copy.

## How a recall is logged

`recall` builds its reply first. It then puts the ranked hits in a queue of 32 recalls and returns without waiting. One background task reads the queue, works out the columns and writes each recall in one transaction. After a verdict is recorded, or a save or `relate` succeeds, the tool queues a signal in the same queue, behind the recalls it follows, so a recall is stored before its signal. A full queue drops the message, recall or signal, and counts it, and the count is logged at stop. A dropped signal never changes the reply of the tool or what it recorded. A failed recall write logs a warning that names the recall id only, and drops the recall. A failed signal write logs a warning with no names, and the task goes on. A memory deleted between the recall and the write gets no row. At stop, the task writes what is queued before the daemon exits, inside the same deadline as the usage flush.

## Retention

The task prunes when it starts, every hour, and after every 1,000 recalls it writes. Pruning removes whole recalls: first those older than `ranking.log_retention_days` (90), then, only when the table is over `ranking.log_max_rows` (50,000), the oldest recalls that have no signal, then the oldest that have one. A recall has at most 32 rows, so the row limit holds about 1,500 to 3,000 recalls. A busy client can reach it before 90 days. The row limit is shared by every client.

Each prune logs how many rows it removed, how many recalls and rows the log holds, and how many recalls have a signal.

## Turning it off

Set `ranking.log_examples = false` to log nothing new. The task still starts, to prune, so old rows age out. `recall` then queues nothing. See [Configuration](../reference/configuration.md).

## Limits for anyone who trains on the log

- `rrf` and `score` already include the `feedback` bonus. The bonus has its own column, so subtract it to get the score without verdicts.
- A wrong verdict says the memory is wrong. That is not the same as the memory being off topic.
- The cold list has a rank and no score, so a cold hit has `cold_rank` and empty `bm25` and `vector_similarity`.
- The log copies today's order. A client sees the shown rows only, so any later feedback can credit shown memories and never the unshown ones. Positions and the unshown candidates are logged so that a trainer can correct for this. Under the row limit, recalls with a signal stay longer, so the share of recalls with a signal in the table is higher than the real one.

## When a learned ranker can start

This is a plan, and none of it is built. A learned ranker will be considered only when at least 500 logged recalls carry a signal. To replace the fixed formula, it must gain at least 0.03 nDCG@10 on the LongMemEval benchmark, with a 95% interval whose lower end is above 0, and no drop on the 80 golden questions. The number 500 is a starting value, close to the 470 questions of the test that motivated it.
