// SPDX-License-Identifier: Apache-2.0
//! Builds a store in the shape liam v0.1.1 left on disk: a plaintext event log,
//! the database projected from it, and a config that still sets the keys v0.2
//! removed. Every call makes a fresh store, so no case sees another's files.

#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use liam_log::dedup::{BloomConfig, HashBloom};
use liam_log::reader::SequentialScanReader;
use liam_log::wal::{WalConfig, WalWriter};
use liam_store::{DefaultGraph, EventLog, GraphConfig, NewNode};

use super::DIMS;

/// What the old config looked like, comment and removed keys included.
pub const OLD_CONFIG_COMMENT: &str = "# my v0.1.1 settings";

/// The text every plaintext record carries, so a test can look for it in the
/// raw log bytes.
pub const SECRET_PREFIX: &str = "plaintext-secret";

pub struct V011Store {
    pub dir: PathBuf,
    pub config_path: PathBuf,
    pub database: PathBuf,
    pub log_dir: PathBuf,
}

impl V011Store {
    /// A store of `nodes` remembered facts. With none, only the config exists,
    /// which is what a v0.1.1 install that never ran leaves.
    pub async fn build(dir: &Path, nodes: usize, key_lines: &str) -> Self {
        let store = Self {
            dir: dir.to_path_buf(),
            config_path: dir.join("liam.toml"),
            database: dir.join("liam.db"),
            log_dir: dir.join("liam.log"),
        };
        std::fs::write(&store.config_path, old_config(dir, key_lines)).unwrap();
        if nodes > 0 {
            store.write_nodes(nodes).await;
        }
        store
    }

    #[expect(
        clippy::await_holding_lock,
        reason = "the gate must stay held until the log closes, and only child starts wait on it"
    )]
    async fn write_nodes(&self, nodes: usize) {
        let _child_starts = super::hold_child_starts();
        let writer = WalWriter::open_with_system_clock(
            &self.log_dir,
            WalConfig {
                segment_max_bytes: 1 << 20,
                rotate_interval_secs: 3600,
            },
        )
        .unwrap();
        let reader = SequentialScanReader::local(&self.log_dir).unwrap();
        let log = Arc::new(tokio::sync::Mutex::new(EventLog::new(
            Box::new(writer),
            Arc::new(reader),
            HashBloom::new(BloomConfig::default()),
        )));
        let graph = DefaultGraph::open(self.database.to_str().unwrap(), GraphConfig::new(DIMS))
            .await
            .unwrap()
            .with_log(log)
            .await
            .unwrap();
        for index in 0..nodes {
            graph
                .insert(NewNode::now(
                    "fact",
                    "label",
                    format!("{SECRET_PREFIX}-{index}"),
                ))
                .await
                .unwrap();
        }
    }

    /// Every segment file of the log, as raw bytes, in name order.
    pub fn raw_log(&self) -> Vec<u8> {
        let mut paths: Vec<_> = std::fs::read_dir(&self.log_dir)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "wal"))
            .collect();
        paths.sort();
        paths
            .iter()
            .flat_map(|path| std::fs::read(path).unwrap())
            .collect()
    }
}

/// The keys a v0.1.1 config set that v0.2 removed.
pub const REMOVED_KEYS: &str = "[extraction]\nprovider = \"local\"\nport = 8089\n\
     [summary]\nprovider = \"local\"\n[metrics]\nmodel_calls_per_hour = 5\n";

fn old_config(dir: &Path, key_lines: &str) -> String {
    format!(
        "{OLD_CONFIG_COMMENT}\nembedding_dims = {DIMS}\ndatabase_path = \"{}\"\n\
         socket_path = \"{}\"\n{key_lines}",
        dir.join("liam.db").display(),
        dir.join("liamd.sock").display(),
    )
}
