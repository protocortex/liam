// SPDX-License-Identifier: Apache-2.0
//! Gives the rows written while the embedder was loading their vectors.

use std::sync::Arc;

use async_trait::async_trait;
use liam_daemon::consolidation::shared_store::SharedStore;
use liam_daemon::models::{AfterLoad, FetchOutcome};
use liam_store::ReembedReport;
use tokio::task::JoinHandle;

/// Waits for `fetch`, and when it loaded the embedder runs one
/// `reembed_missing` pass over the store. Returns `None` when the fetch gave
/// up or the pass failed.
pub fn spawn_backfill_after_fetch(
    fetch: JoinHandle<FetchOutcome>,
    store: Arc<SharedStore>,
) -> JoinHandle<Option<ReembedReport>> {
    tokio::spawn(async move {
        match fetch.await {
            Ok(FetchOutcome::Loaded) => {}
            Ok(FetchOutcome::GaveUp { .. }) => return None,
            Err(error) => {
                tracing::warn!(%error, "the embedder fetch task ended abnormally, no backfill");
                return None;
            }
        }
        backfill(&store).await
    })
}

/// Runs the backfill after each load of an adaptive slot.
pub struct BackfillAfterLoad(Arc<SharedStore>);

impl BackfillAfterLoad {
    pub fn new(store: Arc<SharedStore>) -> Self {
        Self(store)
    }
}

#[async_trait]
impl AfterLoad for BackfillAfterLoad {
    async fn loaded(&self) {
        backfill(&self.0).await;
    }
}

async fn backfill(store: &SharedStore) -> Option<ReembedReport> {
    let report = match store.get().await {
        Ok(store) => store.reembed_missing().await,
        Err(error) => {
            tracing::warn!(%error, "the backfill could not reach the store");
            return None;
        }
    };
    match report {
        Ok(report) => {
            tracing::info!(
                re_embedded = report.re_embedded,
                failed = report.failed,
                "backfilled vectors after the embedder loaded"
            );
            Some(report)
        }
        Err(error) => {
            tracing::warn!(%error, "the backfill could not list the rows without vectors");
            None
        }
    }
}
