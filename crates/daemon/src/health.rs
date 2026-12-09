// SPDX-License-Identifier: Apache-2.0
//! Asks whether the daemon at a socket path is answering.

use std::path::Path;
use std::time::Duration;

use rmcp::model::ProtocolVersion;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::net::unix::{OwnedReadHalf, OwnedWriteHalf};
use tokio::net::UnixStream;

/// What a health probe learned about a running listener.
#[derive(Debug, PartialEq, Eq)]
pub enum Health {
    /// The daemon answered an MCP request on a free session slot.
    Ready,
    /// The listener accepted the probe but gave no valid MCP answer.
    NotReady,
    /// The listener answered, but every session slot is taken.
    AtCapacity,
}

/// JSON-RPC server error code the listener's over-cap rejection carries.
pub const OVER_CAP_ERROR_CODE: i64 = -32000;

const INITIALIZE_ID: u64 = 1;
const TOOLS_LIST_ID: u64 = 2;

/// Checks that the daemon at `path` completes an MCP handshake and lists its
/// tools within `wait` in total. It never needs a session slot: at the cap the
/// listener's rejection counts as an answer.
pub async fn probe_health(path: &Path, wait: Duration) -> anyhow::Result<Health> {
    let stream = UnixStream::connect(path).await?;
    match tokio::time::timeout(wait, exchange(stream)).await {
        Ok(result) => result,
        Err(_elapsed) => {
            tracing::debug!("the health probe timed out before the daemon answered");
            Ok(Health::NotReady)
        }
    }
}

async fn exchange(stream: UnixStream) -> anyhow::Result<Health> {
    let (read, mut write) = stream.into_split();
    let mut lines = BufReader::new(read).lines();

    // A listener at its cap rejects before reading, so a failed write is not
    // fatal: the rejection is still waiting to be read.
    let initialize = json!({
        "jsonrpc": "2.0",
        "id": INITIALIZE_ID,
        "method": "initialize",
        "params": {
            "protocolVersion": ProtocolVersion::LATEST,
            "capabilities": {},
            "clientInfo": {"name": "liam-probe", "version": env!("CARGO_PKG_VERSION")},
        },
    });
    if send(&mut write, &initialize).await.is_err() {
        tracing::debug!("the probe could not send initialize");
    }
    match next_response(&mut lines).await? {
        Reply::Result(INITIALIZE_ID) => {}
        Reply::Rejected => return Ok(Health::AtCapacity),
        _ => return Ok(Health::NotReady),
    }

    let initialized = json!({"jsonrpc": "2.0", "method": "notifications/initialized"});
    let tools_list = json!({"jsonrpc": "2.0", "id": TOOLS_LIST_ID, "method": "tools/list"});
    if send(&mut write, &initialized).await.is_err() || send(&mut write, &tools_list).await.is_err()
    {
        return Ok(Health::NotReady);
    }
    match next_response(&mut lines).await? {
        Reply::Result(TOOLS_LIST_ID) => Ok(Health::Ready),
        _ => Ok(Health::NotReady),
    }
}

enum Reply {
    Result(u64),
    /// The listener's at-capacity rejection: an over-cap error with a null id.
    Rejected,
    Other,
    Closed,
}

async fn send(write: &mut OwnedWriteHalf, message: &Value) -> std::io::Result<()> {
    let mut line = message.to_string();
    line.push('\n');
    write.write_all(line.as_bytes()).await
}

async fn next_response(lines: &mut Lines<BufReader<OwnedReadHalf>>) -> anyhow::Result<Reply> {
    loop {
        let Some(line) = lines.next_line().await? else {
            return Ok(Reply::Closed);
        };
        let Ok(frame) = serde_json::from_str::<Value>(&line) else {
            tracing::debug!("the probe ignored a line that is not JSON");
            return Ok(Reply::Other);
        };
        if frame.get("method").is_some() {
            // A server-initiated request or notification, not our answer.
            continue;
        }
        if let Some(error) = frame.get("error") {
            let null_id = frame.get("id").is_some_and(Value::is_null);
            let over_cap = error.get("code").and_then(Value::as_i64) == Some(OVER_CAP_ERROR_CODE);
            if null_id && over_cap {
                return Ok(Reply::Rejected);
            }
            tracing::debug!(%error, "the daemon answered the probe with an error");
            return Ok(Reply::Other);
        }
        return Ok(
            match (frame.get("id").and_then(Value::as_u64), frame.get("result")) {
                (Some(id), Some(_)) => Reply::Result(id),
                _ => Reply::Other,
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::UnixListener;

    const PARSE_ERROR_CODE: i64 = -32700;
    const PROBE_WAIT: Duration = Duration::from_secs(5);

    async fn probe_against_error(code: i64) -> Health {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("probe.sock");
        let listener = UnixListener::bind(&path).unwrap();
        tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let frame = json!({
                "jsonrpc": "2.0",
                "id": null,
                "error": {"code": code, "message": "refused"},
            });
            stream
                .write_all(format!("{frame}\n").as_bytes())
                .await
                .unwrap();
            stream.shutdown().await.unwrap();
        });
        probe_health(&path, PROBE_WAIT).await.unwrap()
    }

    #[tokio::test]
    async fn a_null_id_error_with_the_over_cap_code_means_at_capacity() {
        // Arrange
        // Act
        let health = probe_against_error(OVER_CAP_ERROR_CODE).await;

        // Assert
        assert_eq!(health, Health::AtCapacity);
    }

    #[tokio::test]
    async fn a_null_id_error_with_another_code_is_not_ready() {
        // Arrange
        // Act
        let health = probe_against_error(PARSE_ERROR_CODE).await;

        // Assert
        assert_eq!(health, Health::NotReady);
    }

    /// Serves `lines` to the first client, then holds the connection open
    /// until the client hangs up.
    async fn probe_against_script(lines: Vec<Value>) -> Health {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("probe.sock");
        let listener = UnixListener::bind(&path).unwrap();
        tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let (read, mut write) = stream.into_split();
            for line in lines {
                write
                    .write_all(format!("{line}\n").as_bytes())
                    .await
                    .unwrap();
            }
            let mut requests = BufReader::new(read).lines();
            while let Ok(Some(_)) = requests.next_line().await {}
        });
        probe_health(&path, PROBE_WAIT).await.unwrap()
    }

    #[tokio::test]
    async fn a_daemon_that_answers_both_requests_is_ready() {
        // Arrange
        let script = vec![
            json!({"jsonrpc": "2.0", "method": "notifications/message"}),
            json!({"jsonrpc": "2.0", "id": INITIALIZE_ID, "result": {}}),
            json!({"jsonrpc": "2.0", "id": TOOLS_LIST_ID, "result": {"tools": []}}),
        ];

        // Act
        let health = probe_against_script(script).await;

        // Assert
        assert_eq!(health, Health::Ready);
    }

    #[tokio::test]
    async fn a_reply_that_is_not_json_is_not_ready() {
        // Arrange
        let script = vec![Value::String("not a frame".to_owned())];

        // Act
        let health = probe_against_script(script).await;

        // Assert
        assert_eq!(health, Health::NotReady);
    }

    #[tokio::test]
    async fn a_reply_with_no_result_is_not_ready() {
        // Arrange
        let script = vec![json!({"jsonrpc": "2.0", "id": INITIALIZE_ID})];

        // Act
        let health = probe_against_script(script).await;

        // Assert
        assert_eq!(health, Health::NotReady);
    }

    #[tokio::test]
    async fn a_tool_listing_that_fails_is_not_ready() {
        // Arrange
        let script = vec![
            json!({"jsonrpc": "2.0", "id": INITIALIZE_ID, "result": {}}),
            json!({"jsonrpc": "2.0", "id": TOOLS_LIST_ID, "error": {"code": 1, "message": "no"}}),
        ];

        // Act
        let health = probe_against_script(script).await;

        // Assert
        assert_eq!(health, Health::NotReady);
    }
}
