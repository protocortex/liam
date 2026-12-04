// SPDX-License-Identifier: Apache-2.0
//! Asks whether the daemon at a socket path is answering.

use std::path::Path;
use std::time::Duration;

use tokio::net::UnixStream;

/// What a health probe learned about a running listener.
#[derive(Debug, PartialEq, Eq)]
pub enum Health {
    /// The listener accepted the probe and the daemon has a free session slot.
    Serving,
    /// The listener answered, but every session slot is taken.
    AtCapacity,
}

/// Checks that the daemon at `path` is accepting connections. It never needs
/// a session slot: at the cap the listener's rejection counts as an answer.
pub async fn probe_health(path: &Path, wait: Duration) -> anyhow::Result<Health> {
    use tokio::io::AsyncReadExt;
    let mut stream = UnixStream::connect(path).await?;
    let mut buf = [0u8; 1];
    match tokio::time::timeout(wait, stream.read(&mut buf)).await {
        Ok(Ok(n)) if n > 0 => Ok(Health::AtCapacity),
        Ok(Ok(_)) => anyhow::bail!("the listener closed the probe without answering"),
        Ok(Err(error)) => Err(error.into()),
        Err(_elapsed) => Ok(Health::Serving),
    }
}
