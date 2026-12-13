// SPDX-License-Identifier: Apache-2.0
//! A tool call marks the daemon's activity, so the idle release can tell a
//! burst of requests from silence.

use super::*;
use liam_daemon::idle_release::Activity;
use rmcp::ServiceExt;

const ELAPSED_BEFORE_CALL_MS: u64 = 12_345;

#[tokio::test(start_paused = true)]
async fn a_tool_call_touches_the_activity() {
    // Arrange
    let activity = Arc::new(Activity::new());
    let server = plain_server().await.with_activity(activity.clone());
    let (server_io, client_io) = tokio::io::duplex(64 * 1024);
    let _running = tokio::spawn(async move { server.serve(server_io).await });
    let client = ().serve(client_io).await.expect("client handshake");
    tokio::time::advance(Duration::from_millis(ELAPSED_BEFORE_CALL_MS)).await;
    let arguments = json!({"query": "anything"})
        .as_object()
        .cloned()
        .expect("an object");

    // Act
    client
        .peer()
        .call_tool(rmcp::model::CallToolRequestParams::new("recall").with_arguments(arguments))
        .await
        .expect("the call is answered");

    // Assert
    assert_eq!(activity.request_count(), 1);
    assert_eq!(activity.last_request_ms(), ELAPSED_BEFORE_CALL_MS);
}
