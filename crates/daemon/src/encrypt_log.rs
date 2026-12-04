// SPDX-License-Identifier: Apache-2.0
//! Seals a log written before encryption was the default. Shared by `liamd
//! encrypt-log` and `liam upgrade`.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::Context;
use liam_log::crypto::KeychainItems;
use liam_log::envelope::Sealer;
use liam_log::migrate::{seal_log, MigrateReport, NoFault, NodeKeyHints};
use liam_store::{DefaultGraph, GraphConfig};

use crate::config::Config;
use crate::event_log;
use crate::store_open::open_database;

/// Seals every plaintext event of the log in `log_dir`. The caller holds the
/// store lock.
pub async fn encrypt_log(
    config: &Config,
    database_path: &Path,
    log_dir: &Path,
    keychain: &Arc<dyn KeychainItems>,
) -> anyhow::Result<MigrateReport> {
    let registry = event_log::open_key_registry_for_sealing(log_dir, &config.encryption, keychain)?;
    let lineage_nodes = lineage_nodes(config, database_path).await?;
    let sealed_dir = log_dir.to_path_buf();
    let sealer = Sealer::new(Arc::clone(&registry));
    let report = tokio::task::spawn_blocking(move || {
        seal_log(
            &sealed_dir,
            &sealer,
            &registry,
            &mut NodeKeyHints::new(lineage_nodes),
            &NoFault,
        )
    })
    .await
    .context("the migration task failed")?
    .context("the log could not be sealed")?;
    backfill_node_keys(config, database_path, log_dir, keychain).await?;
    Ok(report)
}

/// Records which key group sealed each row, for a store that was built before
/// the log was sealed. An absent store has nothing to fill.
async fn backfill_node_keys(
    config: &Config,
    database_path: &Path,
    log_dir: &Path,
    keychain: &Arc<dyn KeychainItems>,
) -> anyhow::Result<()> {
    if !database_path.exists() {
        return Ok(());
    }
    let store = open_database(config, database_path).await?;
    let writer = event_log::open_writer(log_dir, config.log.wal())?;
    let keys = event_log::open_key_registry_with(log_dir, &config.encryption, keychain)?;
    let log = event_log::shared_log(writer, log_dir, config.log.bloom()?, None, keys)?;
    let store = store
        .with_log(log)
        .await
        .context("the sealed log cannot be used with the database")?;
    let sealed = store.backfill_node_keys().await?;
    tracing::info!(sealed, "key groups recorded for the sealed log");
    Ok(())
}

/// A node of every lineage the store knows, so tier, usage and feedback entries
/// are sealed under their subject's key. An absent store has none.
async fn lineage_nodes(
    config: &Config,
    database_path: &Path,
) -> anyhow::Result<HashMap<String, String>> {
    if !database_path.exists() {
        return Ok(HashMap::new());
    }
    let path = database_path
        .to_str()
        .context("the database path is not valid text")?;
    let store = DefaultGraph::open(path, GraphConfig::new(config.embedding_dims))
        .await
        .context("could not read the lineages from the database")?;
    let nodes = store.one_node_per_lineage().await?;
    Ok(nodes
        .into_iter()
        .map(|(lineage, node)| (lineage.as_str().to_owned(), node.as_str().to_owned()))
        .collect())
}
