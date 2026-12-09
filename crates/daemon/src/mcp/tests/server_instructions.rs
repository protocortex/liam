// SPDX-License-Identifier: Apache-2.0
//! The server tells a connecting client how to use its tools.

use super::*;
use rmcp::ServiceExt;

#[tokio::test]
async fn initialize_returns_the_server_instructions() {
    // Arrange
    let server = plain_server().await;
    let (server_io, client_io) = tokio::io::duplex(64 * 1024);
    let _running = tokio::spawn(async move { server.serve(server_io).await });

    // Act
    let client = ().serve(client_io).await.expect("client handshake");
    let info = client.peer_info().expect("server info after initialize");

    // Assert
    assert_eq!(
        info.instructions.as_deref(),
        Some(SERVER_INSTRUCTIONS),
        "{info:?}"
    );
}
