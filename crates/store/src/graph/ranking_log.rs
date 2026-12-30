// SPDX-License-Identifier: Apache-2.0
//! The ranking log: what each recall ranked, and the later signals that say a
//! memory it showed was on topic.

use crate::backend::{Backend, BackendTx};
use crate::error::{Error, Result};
use crate::graph::logged_write::commit_or_abandon;
use crate::graph::Graph;
use crate::ids::Millis;
use crate::types::{
    relation, RankingLogCounts, RankingRecall, RankingRow, RankingSignal, SignalSource,
};
use crate::value::{Row, Value};

/// A row is written only when its node still has a lineage, so no row can
/// appear for a node deleted since the recall ranked it. A repeated write of
/// the same recall changes nothing.
const ROW_INSERT_SQL: &str = "INSERT OR IGNORE INTO ranking_examples
       (recall_id, position, lineage_key, at, feature_version, shown, expanded, vector_used,
        filtered, lexical_rank, vector_rank, cold_rank, bm25, vector_similarity, rrf, feedback,
        confidence, score, age_ms, content_chars, query_terms, matched_terms)
     SELECT ?1, ?2, lineage_key, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17,
            ?18, ?19, ?20, ?21, ?22
     FROM node_lineage WHERE node_id = ?3";

/// Credits the newest of the named recalls that showed the node's lineage. A
/// replacement counts only when the node's `supersedes` edge was written at or
/// after both that recall (`e.at`) and the start of the save (`?5`). A later
/// signal of the same source on the same recall replaces the earlier one.
const SIGNAL_UPSERT_SQL_HEAD: &str = "INSERT INTO ranking_signals
       (recall_id, lineage_key, source, correct, at)
     SELECT e.recall_id, e.lineage_key, ?2, ?3, ?4
     FROM node_lineage l
     JOIN ranking_examples e ON e.lineage_key = l.lineage_key AND e.shown = 1
     WHERE l.node_id = ?1
       AND (?2 <> 'replaced' OR EXISTS (
         SELECT 1 FROM edges s
         WHERE s.src = ?1 AND s.type = ?6 AND s.tx_from >= e.at AND s.tx_from >= ?5))
       AND e.recall_id IN ";

const SIGNAL_UPSERT_SQL_TAIL: &str = " ORDER BY e.at DESC, e.recall_id DESC LIMIT 1
     ON CONFLICT (recall_id, lineage_key, source) DO UPDATE
       SET correct = excluded.correct, at = excluded.at";

/// The first `?` number that holds a recall id in `SIGNAL_UPSERT_SQL_HEAD`.
const FIRST_RECALL_PARAM: usize = 7;

const PRUNE_BY_AGE_SQL: &str = "DELETE FROM ranking_examples WHERE at < ?1";

/// Keeps recalls with a signal first, then the newest, until the running sum of
/// their rows passes `?1`. A recall is never kept in part, because every row of
/// it shares one position in that order.
const PRUNE_BY_ROWS_SQL: &str = "DELETE FROM ranking_examples WHERE recall_id IN (
       SELECT recall_id FROM (
         SELECT recall_id,
                SUM(row_count) OVER (
                  ORDER BY has_signal DESC, at DESC, recall_id DESC ROWS UNBOUNDED PRECEDING
                ) AS running
         FROM (
           SELECT e.recall_id AS recall_id, MAX(e.at) AS at, COUNT(*) AS row_count,
                  EXISTS (SELECT 1 FROM ranking_signals s WHERE s.recall_id = e.recall_id)
                    AS has_signal
           FROM ranking_examples e GROUP BY e.recall_id))
       WHERE running > ?1)";

const PRUNE_ORPHAN_SIGNALS_SQL: &str = "DELETE FROM ranking_signals WHERE NOT EXISTS (
       SELECT 1 FROM ranking_examples e WHERE e.recall_id = ranking_signals.recall_id)";

const COUNTS_SQL: &str = "SELECT
       (SELECT COUNT(*) FROM (SELECT DISTINCT recall_id FROM ranking_examples)),
       (SELECT COUNT(*) FROM ranking_examples),
       (SELECT COUNT(DISTINCT recall_id) FROM ranking_signals WHERE source = 'verdict'),
       (SELECT COUNT(DISTINCT recall_id) FROM ranking_signals WHERE source = 'replaced'),
       (SELECT COUNT(DISTINCT recall_id) FROM ranking_signals WHERE source = 'linked'),
       (SELECT COUNT(DISTINCT recall_id) FROM ranking_signals)";

impl<B: Backend> Graph<B> {
    /// Stores the rows of one recall in one transaction and returns how many
    /// were written. A node deleted since the recall ranked it writes nothing.
    pub async fn put_ranking_recall(&self, recall: &RankingRecall) -> Result<u64> {
        let mut tx = self.backend.begin().await?;
        let written = write_rows(&mut tx, recall).await;
        commit_or_abandon(tx, written).await
    }

    /// Credits the newest named recall that showed the node's lineage and
    /// returns whether one was credited.
    pub async fn put_ranking_signal(&self, signal: &RankingSignal) -> Result<bool> {
        if signal.recall_ids.is_empty() {
            return Ok(false);
        }
        let (correct, save_started) = match signal.source {
            SignalSource::Verdict { correct } => (Value::from(i64::from(correct)), Value::Null),
            SignalSource::Replaced { save_started } => (Value::Null, Value::from(save_started)),
            SignalSource::Linked => (Value::Null, Value::Null),
        };
        let mut params = vec![
            signal.node_id.as_str().into(),
            signal.source.as_str().into(),
            correct,
            signal.at.into(),
            save_started,
            relation::SUPERSEDES.into(),
        ];
        params.extend(signal.recall_ids.iter().map(|id| Value::from(id.as_str())));
        let marks: Vec<String> = (FIRST_RECALL_PARAM..FIRST_RECALL_PARAM + signal.recall_ids.len())
            .map(|n| format!("?{n}"))
            .collect();
        let sql = format!(
            "{SIGNAL_UPSERT_SQL_HEAD}({}){SIGNAL_UPSERT_SQL_TAIL}",
            marks.join(", ")
        );
        Ok(self.backend.execute(&sql, &params).await? > 0)
    }

    /// Removes the recalls older than `before`, then the recalls past `max_rows`
    /// rows, those without a signal first, and the signals of every recall
    /// that went. Three statements in one transaction. Returns the rows of
    /// `ranking_examples` removed.
    pub async fn prune_ranking_log(&self, before: Millis, max_rows: u64) -> Result<u64> {
        let mut tx = self.backend.begin().await?;
        let pruned = prune_in(&mut tx, before, max_rows).await;
        commit_or_abandon(tx, pruned).await
    }

    pub async fn ranking_log_counts(&self) -> Result<RankingLogCounts> {
        let rows = self.backend.query(COUNTS_SQL, &[]).await?;
        let row = rows
            .first()
            .ok_or_else(|| Error::Backend("the ranking log count returned no row".to_string()))?;
        Ok(RankingLogCounts {
            recalls: count_at(row, 0)?,
            rows: count_at(row, 1)?,
            recalls_with_verdict: count_at(row, 2)?,
            recalls_with_replaced: count_at(row, 3)?,
            recalls_with_linked: count_at(row, 4)?,
            recalls_with_signal: count_at(row, 5)?,
        })
    }
}

fn count_at(row: &Row, column: usize) -> Result<u64> {
    Ok(u64::try_from(row.get_i64(column)?).unwrap_or(0))
}

async fn write_rows(tx: &mut impl BackendTx, recall: &RankingRecall) -> Result<u64> {
    let mut written = 0;
    for (position, row) in recall.rows.iter().enumerate() {
        written += tx
            .execute(ROW_INSERT_SQL, &row_params(recall, position, row))
            .await?;
    }
    Ok(written)
}

async fn prune_in(tx: &mut impl BackendTx, before: Millis, max_rows: u64) -> Result<u64> {
    let max_rows = i64::try_from(max_rows).unwrap_or(i64::MAX);
    let aged = tx.execute(PRUNE_BY_AGE_SQL, &[before.into()]).await?;
    let over = tx.execute(PRUNE_BY_ROWS_SQL, &[max_rows.into()]).await?;
    tx.execute(PRUNE_ORPHAN_SIGNALS_SQL, &[]).await?;
    Ok(aged + over)
}

fn int(n: usize) -> Value {
    Value::from(i64::try_from(n).unwrap_or(i64::MAX))
}

fn opt_int(n: Option<usize>) -> Value {
    n.map_or(Value::Null, int)
}

fn opt_real(x: Option<f64>) -> Value {
    x.map_or(Value::Null, Value::from)
}

fn flag(on: bool) -> Value {
    Value::from(i64::from(on))
}

fn row_params(recall: &RankingRecall, position: usize, row: &RankingRow) -> Vec<Value> {
    vec![
        recall.recall_id.as_str().into(),
        int(position),
        row.node_id.as_str().into(),
        recall.at.into(),
        Value::from(i64::from(recall.feature_version)),
        flag(row.shown),
        flag(row.expanded),
        flag(recall.vector_used),
        flag(recall.filtered),
        opt_int(row.lexical_rank),
        opt_int(row.vector_rank),
        opt_int(row.cold_rank),
        opt_real(row.bm25),
        opt_real(row.vector_similarity),
        row.rrf.into(),
        row.feedback.into(),
        row.confidence.into(),
        row.score.into(),
        row.age_ms.into(),
        int(row.content_chars),
        int(recall.query_terms),
        int(row.matched_terms),
    ]
}
