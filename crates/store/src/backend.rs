// SPDX-License-Identifier: Apache-2.0
//! The backend seam. Everything the shared graph logic needs from storage.
//!
//! The design insight: full-text, graph, and CRUD SQL are identical across
//! libSQL and stock SQLite, so they run through `execute`/`query`. Only vector
//! storage and search diverge (libSQL native functions versus the sqlite-vec
//! extension), so those are their own methods and each backend owns its dialect
//! and its physical layout.

use std::collections::HashMap;
use std::future::Future;
use std::time::Duration;

use crate::error::Result;
use crate::ids::{Millis, NodeId};
use crate::types::ScoredId;
use crate::value::{Row, Value};

/// The table a rebuild that keeps vectors copies `node_vectors` into, which a
/// backend's keep statements create and the shared restore drops.
pub const KEPT_VECTORS_TABLE: &str = "rebuild_kept_vectors";

/// **Concurrency contract.** Writes serialize; reads do not.
///
/// `execute`, `execute_batch`, `execute_atomic`, and the vector-writing
/// methods (`vector_upsert`, `vector_delete`, `vector_sweep_orphans`) are
/// writes: a backend MUST ensure at most one runs at a time, however it
/// chooses to enforce that (`LibsqlBackend` uses one write connection behind
/// an async mutex).
///
/// `query` and `vector_search` are reads: a backend MUST let them run
/// concurrently with an in-flight write rather than queuing behind it.
/// Routing every connection, read or write, through a single shared
/// connection would make "concurrent clients" true at the transport layer
/// and false at the store, which is the whole reason this store gained a
/// separate read pool. Any second backend must honour the same contract.
///
/// `begin` is a write too, but a coarser one than any other method here.
/// Every other write method holds the write lock for exactly one statement
/// (or, for `execute_atomic`, one fixed, small, library-built list); a
/// `BackendTx` returned by `begin` holds it for its entire open lifetime,
/// however long the caller takes between `begin()` and its
/// `commit()`/`rollback()`. A caller that keeps a `BackendTx` open across an
/// unbounded amount of work blocks every other write for that whole span,
/// so this capability is deliberately narrow: it exists for callers that
/// can bound how long they hold it open, not as a general substitute for
/// `execute`/`execute_atomic`.
pub trait Backend: Send + Sync + Sized {
    /// The transaction `begin` opens, borrowing the backend for as long as it
    /// stays open.
    type Tx<'a>: BackendTx
    where
        Self: 'a;

    /// Open (and if needed create) a local database at `path`.
    ///
    /// `read_pool_size` requests that many independent connections be held
    /// open for reads, when this backend pools them at all; a backend that
    /// does not pool reads (or, like `LibsqlBackend` on an unpoolable path,
    /// cannot safely pool the given `path`) MAY ignore it.
    fn open(path: &str, read_pool_size: usize) -> impl Future<Output = Result<Self>> + Send;

    /// Write. Serializes with every other write; see the trait's
    /// concurrency contract above.
    fn execute(&self, sql: &str, params: &[Value]) -> impl Future<Output = Result<u64>> + Send;
    /// Read. Does not serialize with writes or with other reads; see the
    /// trait's concurrency contract above.
    fn query(&self, sql: &str, params: &[Value]) -> impl Future<Output = Result<Vec<Row>>> + Send;
    /// `query` for a caller that has no further use for `params`, so a backend
    /// can move the values into the statement instead of copying them.
    fn query_owned(
        &self,
        sql: &str,
        params: Vec<Value>,
    ) -> impl Future<Output = Result<Vec<Row>>> + Send {
        async move { self.query(sql, &params).await }
    }
    /// Write. Serializes with every other write; see the trait's
    /// concurrency contract above.
    fn execute_batch(&self, sql: &str) -> impl Future<Output = Result<()>> + Send;

    /// Write. Run several statements in one transaction, all or nothing.
    /// Serializes with every other write; see the trait's concurrency
    /// contract above.
    fn execute_atomic(
        &self,
        statements: &[(String, Vec<Value>)],
    ) -> impl Future<Output = Result<()>> + Send;

    // ---- vector capability: the one backend-divergent piece ----

    /// DDL for this backend's vector storage, appended to the core schema.
    fn vector_ddl(&self, dims: usize) -> String;

    /// Write. Serializes with every other write; see the trait's
    /// concurrency contract above.
    fn vector_upsert(
        &self,
        node_id: &str,
        embedding: &[f32],
    ) -> impl Future<Output = Result<()>> + Send;
    /// Write. Store the vector only when the node has none, and say whether it
    /// did, so a repair never overwrites one a concurrent write just stored.
    /// Serializes with every other write; see the trait's concurrency
    /// contract above.
    fn vector_insert_if_absent(
        &self,
        node_id: &str,
        embedding: &[f32],
    ) -> impl Future<Output = Result<bool>> + Send;
    /// Write. Serializes with every other write; see the trait's
    /// concurrency contract above.
    fn vector_delete(&self, node_id: &str) -> impl Future<Output = Result<()>> + Send;
    /// The statement that deletes one node's vector, `?1` being the node id,
    /// for a caller that must do it inside a transaction of its own. `None` for
    /// a backend whose vectors go with their node.
    fn vector_delete_sql(&self) -> Option<&'static str>;
    /// The statement that deletes every stored vector, for a caller that must
    /// do it inside a transaction of its own. `None` for a backend whose vectors
    /// go with their nodes.
    fn vector_clear_sql(&self) -> Option<&'static str>;
    /// The statements that empty the vector storage and leave it sized for
    /// `dims`, for a rebuild that must also follow a change of embedding
    /// width. Clearing is enough for a backend whose vectors carry no width.
    fn vector_reset_statements(&self, _dims: usize) -> Vec<String> {
        self.vector_clear_sql()
            .map(str::to_owned)
            .into_iter()
            .collect()
    }

    /// The statements, run in the reset transaction before any node is deleted,
    /// that copy every stored vector with its node's content into
    /// `KEPT_VECTORS_TABLE` (without overwriting a copy a failed rebuild left)
    /// and then empty the vector storage. Empty for a backend that cannot keep
    /// vectors, which makes a keeping rebuild re-embed instead.
    fn vector_keep_statements(&self) -> Vec<String> {
        Vec::new()
    }
    /// The statements that put the kept vectors back for the nodes whose id and
    /// content returned, without overwriting a vector stored since. Each
    /// statement's affected rows count as vectors restored.
    fn vector_restore_statements(&self) -> Vec<String> {
        Vec::new()
    }

    /// Read. The vector stored for `node_id`, closed nodes included, or `None`
    /// when there is none. `dims` is the width the store was created with, and
    /// a stored vector of another width is an error. Does not serialize with
    /// writes or with other reads; see the trait's concurrency contract above.
    fn vector_get(
        &self,
        node_id: &str,
        dims: usize,
    ) -> impl Future<Output = Result<Option<Vec<f32>>>> + Send;

    /// Read. The vectors stored for `node_ids`, keyed by node id, with no entry
    /// for an id that has none. The default reads them one at a time; a backend
    /// overrides it to read them in batches.
    fn vector_get_many(
        &self,
        node_ids: &[&str],
        dims: usize,
    ) -> impl Future<Output = Result<HashMap<String, Vec<f32>>>> + Send {
        async move {
            let mut found = HashMap::new();
            for id in node_ids {
                if let Some(vector) = self.vector_get(id, dims).await? {
                    found.insert((*id).to_string(), vector);
                }
            }
            Ok(found)
        }
    }

    /// Read. Nearest node ids to `query`, each with its cosine similarity
    /// (1 minus the distance), restricted to the live set at `as_of` and,
    /// when given, to `kind` and `scope`. Inferred nodes are left
    /// out unless `include_inferred`, so a strict read never ranks them. Each
    /// backend applies the filter in its own layout. Does not serialize with
    /// writes or with other reads; see the trait's concurrency contract above.
    fn vector_search(
        &self,
        query: &[f32],
        k: usize,
        kind: Option<&str>,
        scope: Option<&str>,
        as_of: Millis,
        include_inferred: bool,
    ) -> impl Future<Output = Result<Vec<ScoredId>>> + Send;

    /// Read. Ids of the live nodes (not superseded or closed) that have no
    /// stored vector, in id order. A node whose content is empty or only
    /// whitespace is left out, and so is an inferred row: an entity page has
    /// nothing to embed. Does not serialize with writes or with other reads;
    /// see the trait's concurrency contract above.
    fn nodes_missing_vectors(&self) -> impl Future<Output = Result<Vec<NodeId>>> + Send;

    /// Write. Remove stored vectors whose node no longer exists (post-GC
    /// cleanup). Serializes with every other write; see the trait's
    /// concurrency contract above.
    fn vector_sweep_orphans(&self) -> impl Future<Output = Result<u64>> + Send;

    /// Write. Checkpoints the write-ahead log on the write connection, because a
    /// read connection cannot. A reader that still needs the frames makes the
    /// checkpoint report `busy` rather than fail, after waiting up to `wait`
    /// for it. Serializes with every other write.
    fn wal_checkpoint(
        &self,
        mode: CheckpointMode,
        wait: Duration,
    ) -> impl Future<Output = Result<CheckpointResult>> + Send;

    /// Write. Turns `secure_delete` on or off for the write connection, so the
    /// pages a delete frees are zeroed or left as they were, and returns the
    /// value the connection reports back.
    fn set_secure_delete(&self, on: bool) -> impl Future<Output = Result<bool>> + Send;

    /// Open a transaction. Write. Serializes with every other write, but
    /// for as long as the returned `BackendTx` stays open, not for one
    /// statement; see the trait's concurrency contract above.
    fn begin(&self) -> impl Future<Output = Result<Self::Tx<'_>>> + Send;
}

/// An open transaction on a `Backend`. Holds whatever lock or connection
/// state its backend needs for the duration between `begin()` and this
/// being consumed by `commit()`/`rollback()` (or dropped without either,
/// which each implementor must define a safe fallback for).
pub trait BackendTx: Send + Sized {
    /// Write, inside this transaction. Not yet durable until `commit()`.
    fn execute(&mut self, sql: &str, params: &[Value]) -> impl Future<Output = Result<u64>> + Send;
    /// Read, inside this transaction: sees this transaction's own writes so
    /// far, not yet visible to any other connection.
    fn query(
        &mut self,
        sql: &str,
        params: &[Value],
    ) -> impl Future<Output = Result<Vec<Row>>> + Send;
    /// Consume this transaction, making its writes durable.
    fn commit(self) -> impl Future<Output = Result<()>> + Send;
    /// Consume this transaction, discarding its writes.
    fn rollback(self) -> impl Future<Output = Result<()>> + Send;
}

/// How much of the log a checkpoint must move into the database file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointMode {
    /// As many frames as no reader needs; never waits.
    Passive,
    /// Every frame, then empties the log file.
    Truncate,
}

impl CheckpointMode {
    pub fn pragma(self) -> &'static str {
        match self {
            CheckpointMode::Passive => "PRAGMA wal_checkpoint(PASSIVE)",
            CheckpointMode::Truncate => "PRAGMA wal_checkpoint(TRUNCATE)",
        }
    }
}

/// What a checkpoint reports. It is complete when it was not `busy` and every
/// frame of the log is in the database file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckpointResult {
    pub busy: bool,
    pub log_frames: i64,
    pub checkpointed: i64,
}

impl CheckpointResult {
    pub fn is_complete(&self) -> bool {
        !self.busy && self.log_frames == self.checkpointed
    }
}
