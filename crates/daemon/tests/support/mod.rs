// SPDX-License-Identifier: Apache-2.0
//! Fixtures the command-line tests share.

#![allow(dead_code)]

pub mod v011;

use liam_daemon::config::{EncryptionConfig, MasterKeySource};
use liam_daemon::event_log;
use liam_log::dedup::BloomConfig;
use liam_log::wal::WalConfig;
use liam_store::{DefaultGraph, GraphConfig, NewNode};
use std::path::Path;

pub const DIMS: usize = 8;

/// A directory holding a config file, a store and the log it was written
/// through, with the store and log named the way the flags default to.
pub async fn fixture(dir: &Path) {
    // The log below is sealed under the key file this config names.
    std::fs::write(
        dir.join("liam.toml"),
        format!(
            "embedding_dims = {DIMS}\n[encryption]\nmaster_key = \"file\"\nkey_file = \"{}/master.key\"\n",
            dir.display()
        ),
    )
    .unwrap();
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
    .insert(NewNode::now("fact", "label", "alpha"))
    .await
    .unwrap();
}
