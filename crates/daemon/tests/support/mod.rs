// SPDX-License-Identifier: Apache-2.0
//! Fixtures the command-line tests share.

#![allow(dead_code)]

use liam_daemon::config::{EncryptionConfig, MasterKeySource};
use liam_daemon::event_log;
use liam_log::dedup::BloomConfig;
use liam_log::wal::WalConfig;
use liam_store::{DefaultGraph, GraphConfig, NewNode, NodeId};
use std::path::Path;
use std::process::{Command, Output, Stdio};
use std::sync::{PoisonError, RwLock, RwLockWriteGuard};

pub mod regen;

pub const DIMS: usize = 8;

/// A child shares every open file of this process until it execs, the log's
/// lock file included, so a child started while a test here has a log open
/// keeps that log locked after the test closes it. A child start takes this
/// gate shared, and a log opened here takes it exclusive.
static CHILD_START: RwLock<()> = RwLock::new(());

/// Runs `command` to completion like `Command::output`, starting it only while
/// no log is open in this process.
pub fn output(command: &mut Command) -> Output {
    let child = {
        let _gate = CHILD_START.read().unwrap_or_else(PoisonError::into_inner);
        command
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("start the child")
    };
    child.wait_with_output().expect("wait for the child")
}

/// Keeps every child start in this process waiting until the guard drops.
/// Take it before a log opens here and drop it after the log closes.
pub fn hold_child_starts() -> RwLockWriteGuard<'static, ()> {
    CHILD_START.write().unwrap_or_else(PoisonError::into_inner)
}

/// A directory holding a config file, a store and the log it was written
/// through, with the store and log named the way the flags default to.
pub async fn fixture(dir: &Path) -> NodeId {
    // The log below is sealed under the key file this config names.
    std::fs::write(
        dir.join("liam.toml"),
        format!(
            "embedding_dims = {DIMS}\n[encryption]\nmaster_key = \"file\"\nkey_file = \"{}/master.key\"\n",
            dir.display()
        ),
    )
    .unwrap();
    insert_logged(dir, "alpha").await
}

/// Inserts a memory through the store and the log in `dir`, as the daemon
/// would, and closes both again.
#[expect(
    clippy::await_holding_lock,
    reason = "the gate must stay held until the log closes, and only child starts wait on it"
)]
pub async fn insert_logged(dir: &Path, text: &str) -> NodeId {
    let _child_starts = hold_child_starts();
    let log_dir = dir.join("liam.log");
    let writer = event_log::open_writer(
        &log_dir,
        WalConfig {
            segment_max_bytes: 1 << 20,
            rotate_interval_secs: 3600,
        },
    )
    .unwrap();
    let encryption = EncryptionConfig {
        master_key: Some(MasterKeySource::File),
        key_file: Some(format!("{}/master.key", dir.display())),
    };
    let keys = event_log::open_key_registry(&log_dir, &encryption).unwrap();
    let log = event_log::shared_log(writer, &log_dir, BloomConfig::default(), None, keys).unwrap();
    DefaultGraph::open(
        dir.join("liam.db").to_str().unwrap(),
        GraphConfig::new(DIMS),
    )
    .await
    .unwrap()
    .with_log(log)
    .await
    .unwrap()
    .insert(NewNode::now("fact", "label", text))
    .await
    .unwrap()
}
