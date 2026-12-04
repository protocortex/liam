// SPDX-License-Identifier: Apache-2.0
//! `isError` on the read tools: set when a call fails, clear when it succeeds.

use super::*;
use crate::mcp::summaries::SummariesArgs;

const UNKNOWN_HANDLE: &str = "zzzzzzzzzzzzz";
const INVALID_SCOPE: &str = "bad scope!";

#[tokio::test]
async fn the_clusters_tool_sets_is_error_only_when_the_call_fails() {
    // Arrange
    let server = plain_server().await;
    let args = |mode| ClustersArgs {
        k: None,
        members: None,
        mode,
    };

    // Act
    let succeeded = server.clusters_tool(Parameters(args(None))).await;
    let failed = server
        .clusters_tool(Parameters(args(Some(Mode::Infer))))
        .await;

    // Assert
    assert_eq!(succeeded.is_error, Some(false));
    assert_eq!(failed.is_error, Some(true));
}

#[tokio::test]
async fn the_timeline_tool_sets_is_error_only_when_the_call_fails() {
    // Arrange
    let server = plain_server().await;
    let entity = seed(&server, "fact", "Rollout plan", "x").await;
    let args = |entity: String| TimelineArgs {
        entity,
        limit: None,
        mode: None,
    };

    // Act
    let succeeded = server.timeline_tool(Parameters(args(entity))).await;
    let failed = server
        .timeline_tool(Parameters(args(UNKNOWN_HANDLE.to_owned())))
        .await;

    // Assert
    assert_eq!(succeeded.is_error, Some(false));
    assert_eq!(failed.is_error, Some(true));
}

#[tokio::test]
async fn the_facts_tool_sets_is_error_only_when_the_call_fails() {
    // Arrange
    let server = plain_server().await;
    let args = |subject: &str| FactsArgs {
        subject: subject.to_owned(),
        scope: None,
        as_of: None,
        believed_at: None,
        limit: None,
    };

    // Act
    let succeeded = server.facts_tool(Parameters(args("alice"))).await;
    let failed = server.facts_tool(Parameters(args("  "))).await;

    // Assert
    assert_eq!(succeeded.is_error, Some(false));
    assert_eq!(failed.is_error, Some(true));
}

#[tokio::test]
async fn the_summaries_tool_sets_is_error_only_when_the_call_fails() {
    // Arrange
    let server = plain_server().await;
    let args = |scope: Option<&str>| SummariesArgs {
        query: None,
        level: None,
        scope: scope.map(str::to_owned),
        id: None,
        limit: None,
    };

    // Act
    let succeeded = server.summaries_tool(Parameters(args(None))).await;
    let failed = server
        .summaries_tool(Parameters(args(Some(INVALID_SCOPE))))
        .await;

    // Assert
    assert_eq!(succeeded.is_error, Some(false));
    assert_eq!(failed.is_error, Some(true));
}
