// SPDX-License-Identifier: Apache-2.0
//! Allocations per `recall` on the store the retrieval eval seeds, and the
//! proof that cutting them leaves the replies as they were.

use std::sync::Arc;

use liam_daemon::retrieval_eval::{golden_query_texts, open_golden_store};
use liam_model::MockEmbedder;
use rmcp::handler::server::wrapper::Parameters;
use sha2::{Digest, Sha256};

use super::{MemoryServer, RecallArgs};
use crate::alloc_count::allocations;

const DIMS: usize = 8;
const SYNTHESIS_TIMEOUT_SECS: u64 = 30;
const RECALL_K: usize = 8;
/// Allocations on the calling thread per recall, measured at 703 with a little
/// room; reads run on blocking threads and are not counted here.
const RECALL_ALLOCATION_BUDGET: usize = 715;
/// SHA-256 of every reply to the golden queries with minted ids hidden.
const GOLDEN_REPLY_DIGEST: &str =
    "3a26519592d9cd504ca0cf8a3fc5113fd23b1ab989401e63e68fe6e1efe0bad3";

fn recall_args(query: &str) -> RecallArgs {
    RecallArgs {
        query: query.to_string(),
        kind: None,
        scope: None,
        k: Some(RECALL_K),
        as_of: None,
        mode: None,
    }
}

/// Hides the hit handles and event ids, which are minted per run, so replies
/// compare across runs.
fn without_minted_ids(reply: &str) -> String {
    reply
        .lines()
        .map(|line| {
            if let Some((head, _)) = line.split_once("; events: ") {
                return format!("{head}; events: ...");
            }
            match (line.starts_with('['), line.find(' '), line.find(']')) {
                (true, Some(space), Some(close)) if space < close => {
                    format!("{}{}", &line[..space], &line[close..])
                }
                _ => line.to_string(),
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Recalls every golden query twice: once to warm caches, once counted.
/// Returns the replies of the counted pass and the allocations per recall.
async fn recall_golden() -> (Vec<String>, usize) {
    let embedder = Arc::new(MockEmbedder::new(DIMS));
    let store = open_golden_store(embedder.as_ref())
        .await
        .expect("open golden store");
    let server = MemoryServer::new(Arc::new(store), embedder, SYNTHESIS_TIMEOUT_SECS);
    let queries: Vec<&str> = golden_query_texts().collect();
    for query in &queries {
        server.recall(Parameters(recall_args(query))).await;
    }
    let before = allocations();
    let mut replies = Vec::new();
    for query in &queries {
        replies.push(server.recall(Parameters(recall_args(query))).await);
    }
    let per_recall = (allocations() - before) / queries.len();
    (replies, per_recall)
}

#[tokio::test]
async fn recall_allocations_on_the_golden_store_stay_within_budget() {
    // Arrange / Act
    let (replies, per_recall) = recall_golden().await;

    // Assert
    assert!(!replies.is_empty());
    assert!(
        per_recall <= RECALL_ALLOCATION_BUDGET,
        "a recall made {per_recall} allocations on the calling thread"
    );
}

#[tokio::test]
async fn recall_replies_on_the_golden_store_are_unchanged() {
    // Arrange
    let (replies, _) = recall_golden().await;
    let text = replies
        .iter()
        .map(|reply| without_minted_ids(reply))
        .collect::<Vec<_>>()
        .join("\n---\n");

    // Act
    let digest: String = Sha256::digest(text.as_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();

    // Assert
    assert_eq!(digest, GOLDEN_REPLY_DIGEST, "replies:\n{text}");
}
