// SPDX-License-Identifier: Apache-2.0
//! The store handle a run and its clients share. A restore must own the store
//! to close it before the snapshot replaces its file. The slot owns the store
//! outright, so no client can keep a handle past its guard. Every user takes a
//! read guard for the span of one request or one run step, and a rollback takes
//! the write guard: it waits for the requests in flight, holds new ones back for
//! the length of the restore, then puts the reopened store in the slot.
//!
//! A run holds no guard between its steps, so clients are never stopped while
//! it works. Only the rollback's restore and replay pause them.

use liam_store::DefaultGraph;
use tokio::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

const STORE_UNAVAILABLE: &str = "the store is unavailable: a rollback could not reopen it";

pub struct SharedStore {
    slot: RwLock<Option<DefaultGraph>>,
}

impl SharedStore {
    pub fn new(store: DefaultGraph) -> Self {
        Self {
            slot: RwLock::new(Some(store)),
        }
    }

    /// The store, for as long as the guard lives. Hold it for one request,
    /// never across requests: a rollback waits for it.
    ///
    /// # Errors
    ///
    /// Fails when a rollback could not reopen the store, so the slot is empty.
    pub async fn get(&self) -> anyhow::Result<RwLockReadGuard<'_, DefaultGraph>> {
        RwLockReadGuard::try_map(self.slot.read().await, Option::as_ref)
            .map_err(|_| anyhow::anyhow!(STORE_UNAVAILABLE))
    }

    /// Checks, under the write guard, that the store is in the slot, so a
    /// restore can take it out.
    ///
    /// # Errors
    ///
    /// Fails when the slot is empty.
    pub(super) async fn ensure_restorable(&self) -> anyhow::Result<()> {
        match self.slot.write().await.as_ref() {
            Some(_) => Ok(()),
            None => anyhow::bail!("the store is not in its slot"),
        }
    }

    /// True while a restore holds the slot or waits for it, so a new read would
    /// have to wait too.
    pub fn is_contended(&self) -> bool {
        self.slot.try_read().is_err()
    }

    /// Exclusive access to the slot, for a restore that replaces the store.
    pub async fn exclusive(&self) -> RwLockWriteGuard<'_, Option<DefaultGraph>> {
        self.slot.write().await
    }
}

#[cfg(test)]
mod tests {
    use liam_store::{GraphConfig, NewNode, BEGINNING};

    use super::*;

    const DIMS: usize = 8;

    async fn slot_holding(notes: usize) -> SharedStore {
        let store = DefaultGraph::open(":memory:", GraphConfig::new(DIMS))
            .await
            .unwrap();
        for index in 0..notes {
            store
                .insert(NewNode::now("fact", format!("note {index}"), "content"))
                .await
                .unwrap();
        }
        SharedStore::new(store)
    }

    async fn live_count(slot: &SharedStore) -> usize {
        slot.get()
            .await
            .unwrap()
            .changes_since(BEGINNING)
            .await
            .unwrap()
            .len()
    }

    #[tokio::test]
    async fn several_slots_in_one_process_each_keep_their_own_store() {
        // Arrange
        let first = slot_holding(1).await;
        let second = slot_holding(2).await;

        // Act
        drop(first.exclusive().await.take());

        // Assert
        assert!(first.get().await.is_err());
        assert_eq!(live_count(&second).await, 2);
    }
}
