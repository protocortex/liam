// SPDX-License-Identifier: Apache-2.0
//! Keeping the stored vectors through a rebuild. A reset deletes every node,
//! and `node_quant` cascades with them while `node_vectors` references them, so
//! the vectors are copied into stash tables first, in the reset transaction,
//! and put back once the replay has reached the log's head.

use super::log_cursor;
use liam_log::LogOffset;

use super::logged_write::commit_or_abandon;
use super::Graph;
use crate::backend::{Backend, KEPT_VECTORS_TABLE};
use crate::error::{Error, Result};

const KEPT_QUANT_TABLE: &str = "rebuild_kept_quant";
const KEPT_SUMMARIES_TABLE: &str = "rebuild_kept_summaries";
const STASH_TABLES: [&str; 3] = [KEPT_VECTORS_TABLE, KEPT_QUANT_TABLE, KEPT_SUMMARIES_TABLE];

const STASH_EXISTS_SQL: &str = "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1";
const ANY_VECTOR_SQL: &str = "SELECT node_id FROM node_vectors LIMIT 1";

/// Drops every stash table, whether or not it exists.
pub(super) fn drop_stash_statements() -> impl Iterator<Item = String> {
    STASH_TABLES
        .into_iter()
        .map(|table| format!("DROP TABLE IF EXISTS {table}"))
}

/// `INSERT OR IGNORE` throughout, so a stash a failed rebuild left keeps what it
/// held and a second rebuild never overwrites it.
fn stash_statements() -> [String; 4] {
    [
        format!(
            "CREATE TABLE IF NOT EXISTS {KEPT_QUANT_TABLE} (
  node_id       TEXT    NOT NULL PRIMARY KEY,
  content       TEXT    NOT NULL,
  bin           BLOB    NOT NULL,
  i8            BLOB,
  scale         REAL    NOT NULL,
  quant_version INTEGER NOT NULL
)"
        ),
        format!(
            "INSERT OR IGNORE INTO {KEPT_QUANT_TABLE}
             SELECT q.node_id, n.content, q.bin, q.i8, q.scale, q.quant_version
             FROM node_quant q JOIN nodes n ON n.id = q.node_id"
        ),
        format!(
            "CREATE TABLE IF NOT EXISTS {KEPT_SUMMARIES_TABLE} (
  summary_id TEXT    NOT NULL PRIMARY KEY,
  text       TEXT    NOT NULL,
  dims       INTEGER NOT NULL,
  embedding  BLOB    NOT NULL
)"
        ),
        format!(
            "INSERT OR IGNORE INTO {KEPT_SUMMARIES_TABLE}
             SELECT s.id, s.text, e.dims, e.embedding
             FROM summary_embeddings e JOIN summaries s ON s.id = e.summary_id"
        ),
    ]
}

/// A row comes back only for a node or summary whose id returned with the
/// content it had, so a vector never lands on text it was not made from.
fn restore_statements() -> [String; 2] {
    [
        format!(
            "INSERT OR IGNORE INTO node_quant (node_id, bin, i8, scale, quant_version)
             SELECT k.node_id, k.bin, k.i8, k.scale, k.quant_version FROM {KEPT_QUANT_TABLE} k
             JOIN nodes n ON n.id = k.node_id AND n.content = k.content"
        ),
        format!(
            "INSERT OR IGNORE INTO summary_embeddings (summary_id, dims, embedding)
             SELECT k.summary_id, k.dims, k.embedding FROM {KEPT_SUMMARIES_TABLE} k
             JOIN summaries s ON s.id = k.summary_id AND s.text = k.text"
        ),
    ]
}

impl<B: Backend> Graph<B> {
    /// The statements the reset runs first to stash the vectors, or `None` when
    /// the backend cannot keep them and the rebuild has to re-embed.
    pub(super) fn keep_statements(&self) -> Option<Vec<String>> {
        let mut statements = self.backend.vector_keep_statements();
        if statements.is_empty() {
            return None;
        }
        // The backend's last statement empties its vector table, so the quant
        // and summary copies go in before it, while their sources still exist.
        let tail = statements.split_off(statements.len() - 1);
        statements.extend(stash_statements());
        statements.extend(tail);
        Some(statements)
    }

    /// Refuses, before anything changes, vectors that are not as wide as the
    /// store is configured for, since the table is kept at its stored width.
    pub(super) async fn check_kept_width(&self) -> Result<()> {
        if self.backend.vector_keep_statements().is_empty() {
            return Ok(());
        }
        let rows = self.backend.query(ANY_VECTOR_SQL, &[]).await?;
        let Some(row) = rows.first() else {
            return Ok(());
        };
        match self
            .backend
            .vector_get(&row.get_string(0)?, self.dims)
            .await
        {
            Err(Error::Dimension { got, .. }) => Err(Error::KeptVectorWidth {
                stored: got,
                configured: self.dims,
            }),
            other => other.map(|_| ()),
        }
    }

    /// Settles a stash a keeping rebuild left, and returns how many vectors it
    /// restored. It waits until the store has caught up with the log's head: a
    /// partial replay would put back vectors for only some nodes and drop the
    /// stash that holds the rest. With no head there is nothing the vectors
    /// could belong to, so the stash is dropped unused.
    pub(super) async fn restore_kept_vectors(&self, head: Option<LogOffset>) -> Result<usize> {
        let present = self
            .backend
            .query(STASH_EXISTS_SQL, &[KEPT_QUANT_TABLE.into()])
            .await?;
        if present.is_empty() {
            return Ok(0);
        }
        let cursor = log_cursor::read(&self.backend)
            .await?
            .and_then(|cursor| cursor.last);
        let restore = match head {
            None => false,
            Some(head) if cursor >= Some(head) => true,
            Some(_) => {
                tracing::info!("kept vectors stay stashed, the replay is short of the log head");
                return Ok(0);
            }
        };
        let mut tx = self.backend.begin().await?;
        let settled = async {
            let mut restored = 0;
            if restore {
                for sql in self.backend.vector_restore_statements() {
                    restored += tx.execute(&sql, &[]).await? as usize;
                }
                for sql in restore_statements() {
                    tx.execute(&sql, &[]).await?;
                }
            }
            for sql in drop_stash_statements() {
                tx.execute(&sql, &[]).await?;
            }
            Ok(restored)
        }
        .await;
        let restored = commit_or_abandon(tx, settled).await?;
        tracing::info!(restored, restore, "kept vectors settled, stash dropped");
        Ok(restored)
    }
}
