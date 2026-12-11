// SPDX-License-Identifier: Apache-2.0
//! `liam doctor` over scratch stores, with the keychain injected.

mod support;

use std::path::Path;
use std::sync::Arc;

use liam_daemon::config::Config;
use liam_daemon::doctor::{run, DaemonCheck, Report};
use liam_daemon::event_log;
use liam_log::crypto::{KeychainItems, LockedKeychain, MemoryKeychain};
use liam_log::dedup::BloomConfig;
use liam_log::wal::WalConfig;
use liam_store::{DefaultGraph, GraphConfig, NewNode};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixListener;

const KEYCHAIN_SOURCE: &str = "[encryption]\nmaster_key = \"keychain\"\n";

fn memory_keychain() -> Arc<dyn KeychainItems> {
    Arc::new(MemoryKeychain::default())
}

/// A store on disk: a config, and optionally a database and a log.
struct Store {
    config_path: std::path::PathBuf,
    database: std::path::PathBuf,
    log_dir: std::path::PathBuf,
}

impl Store {
    /// A store of `nodes` remembered facts, logged in plaintext when `keychain`
    /// is `None` and sealed under it otherwise. With no nodes only the config
    /// exists. `config_extra` is appended to the config.
    #[expect(
        clippy::await_holding_lock,
        reason = "the gate must stay held until the log closes, and only child starts wait on it"
    )]
    async fn build(
        dir: &Path,
        nodes: usize,
        config_extra: &str,
        keychain: Option<&Arc<dyn KeychainItems>>,
    ) -> Self {
        let store = Self {
            config_path: dir.join("liam.toml"),
            database: dir.join("liam.db"),
            log_dir: dir.join("liam.log"),
        };
        std::fs::write(
            &store.config_path,
            format!(
                "embedding_dims = {dims}\ndatabase_path = \"{db}\"\nsocket_path = \"{sock}\"\n\
                 {config_extra}",
                dims = support::DIMS,
                db = store.database.display(),
                sock = dir.join("liamd.sock").display(),
            ),
        )
        .unwrap();
        if nodes == 0 {
            return store;
        }
        let _child_starts = support::hold_child_starts();
        let config = Config::load(&store.config_path).unwrap();
        let writer = event_log::open_writer(
            &store.log_dir,
            WalConfig {
                segment_max_bytes: 1 << 20,
                rotate_interval_secs: 3600,
            },
        )
        .unwrap();
        let keys = keychain.map(|keychain| {
            event_log::open_key_registry_for_sealing(&store.log_dir, &config.encryption, keychain)
                .unwrap()
        });
        let log = event_log::shared_log(writer, &store.log_dir, BloomConfig::default(), None, keys)
            .unwrap();
        let graph = DefaultGraph::open(
            store.database.to_str().unwrap(),
            GraphConfig::new(support::DIMS),
        )
        .await
        .unwrap()
        .with_log(log)
        .await
        .unwrap();
        for index in 0..nodes {
            graph
                .insert(NewNode::now("fact", "label", format!("fact-{index}")))
                .await
                .unwrap();
        }
        store
    }
}

/// A store sealed under `keychain`, as `liam setup` leaves it.
async fn sealed_store(dir: &Path, keychain: &Arc<dyn KeychainItems>) -> Store {
    Store::build(dir, 2, KEYCHAIN_SOURCE, Some(keychain)).await
}

fn failed(report: &Report) -> Vec<&'static str> {
    report
        .checks
        .iter()
        .filter(|check| check.result.is_err())
        .map(|check| check.name)
        .collect()
}

#[tokio::test]
async fn a_sealed_store_passes_every_check() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let keychain = memory_keychain();
    let store = sealed_store(dir.path(), &keychain).await;

    // Act
    let report = run(&store.config_path, &keychain, DaemonCheck::Skip).await;

    // Assert
    assert!(report.passed(), "{}", report.render());
    let names: Vec<_> = report.checks.iter().map(|check| check.name).collect();
    assert_eq!(names, ["config", "embedder", "store", "key", "log"]);
}

#[tokio::test]
async fn a_config_that_does_not_load_stops_the_other_checks() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("liam.toml");
    std::fs::write(&path, "[extraction]\nprovider = \"local\"\n").unwrap();

    // Act
    let report = run(&path, &memory_keychain(), DaemonCheck::Skip).await;

    // Assert
    assert_eq!(failed(&report), ["config"]);
    assert_eq!(report.checks.len(), 1);
}

#[tokio::test]
async fn a_plaintext_log_fails_and_names_the_encrypt_command() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let store = Store::build(dir.path(), 1, "", None).await;

    // Act
    let report = run(&store.config_path, &memory_keychain(), DaemonCheck::Skip).await;

    // Assert
    assert_eq!(failed(&report), ["log"]);
    assert!(
        report.render().contains("liamd encrypt-log"),
        "{}",
        report.render()
    );
}

#[tokio::test]
async fn a_locked_keychain_fails_the_log_check() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let store = sealed_store(dir.path(), &memory_keychain()).await;
    let locked: Arc<dyn KeychainItems> = Arc::new(LockedKeychain::default());

    // Act
    let report = run(&store.config_path, &locked, DaemonCheck::Skip).await;

    // Assert
    assert_eq!(failed(&report), ["log"]);
    assert!(
        report.render().contains("keychain is locked"),
        "{}",
        report.render()
    );
}

#[tokio::test]
async fn a_missing_store_is_reported_as_new_not_created() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let store = Store::build(dir.path(), 0, "", None).await;

    // Act
    let report = run(&store.config_path, &memory_keychain(), DaemonCheck::Skip).await;

    // Assert
    assert!(report.passed(), "{}", report.render());
    assert!(!store.database.exists());
    assert!(!store.log_dir.exists());
}

/// A listener that accepts connections and holds them without ever answering.
fn silent_listener(socket: &Path) -> tokio::task::JoinHandle<()> {
    let listener = UnixListener::bind(socket).unwrap();
    tokio::spawn(async move {
        let mut held = Vec::new();
        while let Ok((stream, _)) = listener.accept().await {
            held.push(stream);
        }
    })
}

/// A listener that answers every request that carries an id with an empty
/// result, which is all the health probe's handshake needs.
fn ready_listener(socket: &Path) -> tokio::task::JoinHandle<()> {
    let listener = UnixListener::bind(socket).unwrap();
    tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            tokio::spawn(async move {
                let (read, mut write) = stream.into_split();
                let mut lines = BufReader::new(read).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    let request: serde_json::Value = serde_json::from_str(&line).unwrap();
                    if let Some(id) = request.get("id") {
                        let reply = serde_json::json!({"jsonrpc": "2.0", "id": id, "result": {}});
                        let _ = write.write_all(format!("{reply}\n").as_bytes()).await;
                    }
                }
            });
        }
    })
}

#[tokio::test]
async fn the_daemon_check_fails_without_a_socket() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let store = Store::build(dir.path(), 0, "", None).await;

    // Act
    let report = run(&store.config_path, &memory_keychain(), DaemonCheck::Probe).await;

    // Assert
    assert_eq!(failed(&report), ["daemon"]);
}

#[tokio::test]
async fn the_daemon_check_fails_against_a_listener_that_never_answers() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let store = Store::build(dir.path(), 0, "", None).await;
    let _listener = silent_listener(&dir.path().join("liamd.sock"));

    // Act
    let report = run(&store.config_path, &memory_keychain(), DaemonCheck::Probe).await;

    // Assert
    assert_eq!(failed(&report), ["daemon"], "{}", report.render());
}

#[tokio::test]
async fn the_daemon_check_reports_ready_against_a_server_that_answers() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let store = Store::build(dir.path(), 0, "", None).await;
    let _listener = ready_listener(&dir.path().join("liamd.sock"));

    // Act
    let report = run(&store.config_path, &memory_keychain(), DaemonCheck::Probe).await;

    // Assert
    assert!(report.passed(), "{}", report.render());
    assert!(
        report.render().contains("daemon: ready"),
        "{}",
        report.render()
    );
}

#[tokio::test]
async fn a_plaintext_log_fails_the_check_and_the_check_writes_nothing() {
    // Arrange: a plaintext log, with a key source named in the config
    let dir = tempfile::tempdir().unwrap();
    let keychain = memory_keychain();
    let store = Store::build(dir.path(), 1, KEYCHAIN_SOURCE, None).await;

    // Act
    let report = run(&store.config_path, &keychain, DaemonCheck::Skip).await;

    // Assert
    assert_eq!(failed(&report), ["log"], "{}", report.render());
    assert!(!store.log_dir.join(liam_log::crypto::REGISTRY_FILE).exists());
}

#[tokio::test]
async fn a_passing_check_writes_no_stamp() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let keychain = memory_keychain();
    let store = sealed_store(dir.path(), &keychain).await;

    // Act
    let report = run(&store.config_path, &keychain, DaemonCheck::Skip).await;

    // Assert
    assert!(report.passed(), "{}", report.render());
    assert!(!store
        .log_dir
        .join(liam_daemon::event_log::SEALED_STAMP_FILE)
        .exists());
}

#[cfg(feature = "onnx")]
const PINNED_COMMIT: &str = "0123456789abcdef";

/// A store whose config selects the local embedder with `cache` as its cache.
async fn store_with_local_embedder(dir: &Path, cache: &Path) -> Store {
    let source = format!(
        "[embedder]\nprovider = \"local\"\ncache_dir = \"{}\"\n",
        cache.display()
    );
    Store::build(dir, 0, &source, None).await
}

#[cfg(feature = "onnx")]
/// Lays out every pinned arctic file the way hf-hub caches it, with no download.
fn cache_the_pinned_files(cache: &Path) {
    let pinned = &liam_model::ARCTIC_EMBED_M_V2;
    let repo = cache.join(format!("models--{}", pinned.repo.replace('/', "--")));
    std::fs::create_dir_all(repo.join("refs")).unwrap();
    std::fs::write(repo.join("refs").join(pinned.revision), PINNED_COMMIT).unwrap();
    for file in pinned.files() {
        let path = repo
            .join("snapshots")
            .join(PINNED_COMMIT)
            .join(file.remote_path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, b"x").unwrap();
    }
}

#[cfg(feature = "onnx")]
fn warning_texts(report: &Report) -> Vec<String> {
    report
        .warnings
        .iter()
        .map(|warning| format!("{}: {}", warning.name, warning.found))
        .collect()
}

#[cfg(feature = "onnx")]
#[tokio::test]
async fn an_empty_arctic_cache_warns_and_the_doctor_still_passes() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let cache = tempfile::tempdir().unwrap();
    let store = store_with_local_embedder(dir.path(), cache.path()).await;

    // Act
    let report = run(&store.config_path, &memory_keychain(), DaemonCheck::Skip).await;

    // Assert
    assert!(report.passed(), "{}", report.render());
    assert_eq!(warning_texts(&report).len(), 1, "{}", report.render());
    assert!(
        warning_texts(&report)[0].starts_with("arctic: missing"),
        "{}",
        report.render()
    );
    assert!(
        warning_texts(&report)[0].contains("restart liamd if it stays missing"),
        "{}",
        report.render()
    );
    assert!(
        report.render().contains("warn  arctic: missing"),
        "{}",
        report.render()
    );
}

#[cfg(feature = "onnx")]
#[tokio::test]
async fn a_download_under_way_is_reported_as_downloading() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let cache = tempfile::tempdir().unwrap();
    let blobs = cache
        .path()
        .join("models--Snowflake--snowflake-arctic-embed-m-v2.0")
        .join("blobs");
    std::fs::create_dir_all(&blobs).unwrap();
    std::fs::write(blobs.join("abc123.part"), b"x").unwrap();
    let store = store_with_local_embedder(dir.path(), cache.path()).await;

    // Act
    let report = run(&store.config_path, &memory_keychain(), DaemonCheck::Skip).await;

    // Assert
    assert!(report.passed(), "{}", report.render());
    assert!(
        warning_texts(&report)[0].starts_with("arctic: downloading"),
        "{}",
        report.render()
    );
}

#[cfg(feature = "onnx")]
#[tokio::test]
async fn cached_arctic_files_give_no_warning() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let cache = tempfile::tempdir().unwrap();
    cache_the_pinned_files(cache.path());
    let store = store_with_local_embedder(dir.path(), cache.path()).await;

    // Act
    let report = run(&store.config_path, &memory_keychain(), DaemonCheck::Skip).await;

    // Assert
    assert!(report.passed(), "{}", report.render());
    assert!(report.warnings.is_empty(), "{}", report.render());
}

#[tokio::test]
async fn the_mock_provider_shows_no_arctic_warning() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let cache = tempfile::tempdir().unwrap();
    let source = format!(
        "[embedder]\nprovider = \"mock\"\ncache_dir = \"{}\"\n",
        cache.path().display()
    );
    let store = Store::build(dir.path(), 0, &source, None).await;

    // Act
    let report = run(&store.config_path, &memory_keychain(), DaemonCheck::Skip).await;

    // Assert
    assert!(report.passed(), "{}", report.render());
    assert!(report.warnings.is_empty(), "{}", report.render());
}

fn embedder_line(report: &Report) -> String {
    let check = report
        .checks
        .iter()
        .find(|check| check.name == "embedder")
        .expect("the report has an embedder check");
    check.result.clone().expect("the embedder check passes")
}

#[tokio::test]
async fn the_embedder_check_reports_each_profile() {
    let hybrid = format!(
        "profile hybrid (provider mock, model {})",
        liam_model::EMBEDDER_MODEL_ID
    );
    let adaptive = format!(
        "profile adaptive (provider mock, model {})",
        liam_model::EMBEDDER_MODEL_ID
    );
    let cases = [
        (
            "[embedder]\nprofile = \"model-free\"\n",
            "profile model-free (provider none, no model)".to_owned(),
        ),
        (
            "[embedder]\nprofile = \"hybrid\"\nprovider = \"mock\"\n",
            hybrid,
        ),
        (
            "[embedder]\nprofile = \"adaptive\"\nprovider = \"mock\"\n",
            adaptive,
        ),
    ];
    for (source, expected) in cases {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let store = Store::build(dir.path(), 0, source, None).await;

        // Act
        let report = run(&store.config_path, &memory_keychain(), DaemonCheck::Skip).await;

        // Assert
        assert!(report.passed(), "{}", report.render());
        assert_eq!(embedder_line(&report), expected);
    }
}

#[cfg(not(feature = "onnx"))]
#[tokio::test]
async fn the_embedder_check_fails_naming_the_feature_when_local_is_selected_without_it() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let cache = tempfile::tempdir().unwrap();
    let store = store_with_local_embedder(dir.path(), cache.path()).await;

    // Act
    let report = run(&store.config_path, &memory_keychain(), DaemonCheck::Skip).await;

    // Assert
    let check = report
        .checks
        .iter()
        .find(|check| check.name == "embedder")
        .expect("the report has an embedder check");
    let why = check.result.as_ref().expect_err("the embedder check fails");
    assert!(why.contains(liam_daemon::models::ONNX_FEATURE), "{why}");
    assert!(why.contains("none"), "{why}");
    assert!(report.warnings.is_empty(), "{}", report.render());
}

/// Records `provider` as the embedder that wrote the store's vectors.
fn record_provider(store: &Store, provider: &str) {
    let fingerprint = liam_daemon::embedder_fingerprint::EmbedderFingerprint {
        provider: provider.to_owned(),
        model: liam_model::EMBEDDER_MODEL_ID.to_owned(),
        dims: support::DIMS,
        prompt_scheme: liam_daemon::embedder_fingerprint::PROMPT_SCHEME,
    };
    liam_daemon::embedder_fingerprint::record(&store.database, &fingerprint).unwrap();
}

#[tokio::test]
async fn a_local_record_under_the_default_provider_warns_with_the_start_text() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let keychain = memory_keychain();
    let store = sealed_store(dir.path(), &keychain).await;
    record_provider(&store, "local");

    // Act
    let report = run(&store.config_path, &keychain, DaemonCheck::Skip).await;

    // Assert
    assert!(report.passed(), "{}", report.render());
    let line = format!(
        "warn  embedder: {}\n",
        liam_daemon::embedder_start::LOCAL_VECTORS_WARNING
    );
    assert_eq!(
        report.render().matches(&line).count(),
        1,
        "{}",
        report.render()
    );
}

#[tokio::test]
async fn an_unreadable_record_under_the_default_provider_gets_its_own_warning() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let keychain = memory_keychain();
    let store = sealed_store(dir.path(), &keychain).await;
    std::fs::create_dir(liam_daemon::embedder_fingerprint::fingerprint_path_for(
        &store.database,
    ))
    .unwrap();

    // Act
    let report = run(&store.config_path, &keychain, DaemonCheck::Skip).await;

    // Assert
    assert!(report.passed(), "{}", report.render());
    assert_eq!(report.warnings.len(), 1, "{}", report.render());
    let found = &report.warnings[0].found;
    assert_ne!(found, liam_daemon::embedder_start::LOCAL_VECTORS_WARNING);
    assert!(found.contains("could not be read"), "{found}");
}
