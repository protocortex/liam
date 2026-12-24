// SPDX-License-Identifier: Apache-2.0
use std::collections::BTreeMap;
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use liam_log::crypto::{CryptoError, KeychainItems, MemoryKeychain};
use liam_model::{Embedder, MockEmbedder};
use zeroize::Zeroizing;

use super::*;
use crate::claude_plugin::fake_runner::{Behavior, FakeClaude};
use crate::event_log::{KEYCHAIN_ACCOUNT, KEYCHAIN_SERVICE};
use crate::service::Plist;

#[derive(Default)]
struct FakeService {
    loaded: Mutex<bool>,
    installs: AtomicUsize,
    removes: AtomicUsize,
    fail_install: bool,
}

impl ServiceManager for FakeService {
    fn install(&self, _plist: &Plist) -> anyhow::Result<()> {
        anyhow::ensure!(!self.fail_install, "launchctl refused the job");
        self.installs.fetch_add(1, Ordering::SeqCst);
        *self.loaded.lock().unwrap() = true;
        Ok(())
    }
    fn remove(&self) -> anyhow::Result<()> {
        self.removes.fetch_add(1, Ordering::SeqCst);
        *self.loaded.lock().unwrap() = false;
        Ok(())
    }
    fn is_loaded(&self) -> anyhow::Result<bool> {
        Ok(*self.loaded.lock().unwrap())
    }
    fn stop(&self) -> anyhow::Result<()> {
        Ok(())
    }
    fn start(&self) -> anyhow::Result<()> {
        Ok(())
    }
}

#[derive(Default)]
struct FakeKeychain {
    inner: MemoryKeychain,
    adds: AtomicUsize,
    fail_add: bool,
}

impl KeychainItems for FakeKeychain {
    fn read(&self, s: &str, a: &str) -> Result<Option<Zeroizing<Vec<u8>>>, CryptoError> {
        self.inner.read(s, a)
    }
    fn add(&self, s: &str, a: &str, secret: &[u8]) -> Result<(), CryptoError> {
        if self.fail_add {
            return Err(CryptoError::KeychainLocked);
        }
        self.adds.fetch_add(1, Ordering::SeqCst);
        self.inner.add(s, a, secret)
    }
    fn remove(&self, s: &str, a: &str) -> Result<(), CryptoError> {
        self.inner.remove(s, a)
    }
}

#[derive(Default)]
struct FakeLoader {
    calls: AtomicUsize,
    fail: bool,
    /// A registry file to create before failing, as a daemon that started
    /// while setup was still running would.
    plant_registry: Option<PathBuf>,
    /// A folder to make read-only before failing, so removing what setup
    /// made there fails too.
    lock_folder: Option<PathBuf>,
}

impl EmbedderLoader for FakeLoader {
    fn load(&self) -> anyhow::Result<Arc<dyn Embedder>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if let Some(registry) = &self.plant_registry {
            std::fs::create_dir_all(registry.parent().unwrap()).unwrap();
            std::fs::write(registry, "").unwrap();
        }
        if let Some(folder) = &self.lock_folder {
            std::fs::set_permissions(folder, std::fs::Permissions::from_mode(0o500)).unwrap();
        }
        anyhow::ensure!(!self.fail, "the model download failed");
        Ok(Arc::new(MockEmbedder::new(8)))
    }
}

#[derive(Default)]
struct FakeReadiness {
    calls: AtomicUsize,
    fail: bool,
}

impl Readiness for FakeReadiness {
    fn wait_ready(&self, _socket: &Path, _timeout: Duration) -> anyhow::Result<()> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        anyhow::ensure!(!self.fail, "the daemon did not answer in time");
        Ok(())
    }
}

#[derive(Default)]
struct FakeRecovery {
    calls: AtomicUsize,
    /// Whether the setup lock was already held when recovery ran.
    lock_was_held: AtomicBool,
    fail: bool,
    /// Fails as a recovery does that went back to the old version.
    rolled_back: bool,
}

impl InterruptedUpgrade for FakeRecovery {
    fn recover(&self, home: &Path) -> anyhow::Result<()> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let held = SetupLock::acquire(home, Duration::ZERO).is_err();
        self.lock_was_held.store(held, Ordering::SeqCst);
        anyhow::ensure!(!self.fail, "the snapshot could not be restored");
        if self.rolled_back {
            return Err(UpgradeFailed::for_test(true).into());
        }
        Ok(())
    }
}

/// What the fake build says when the local embedder is not in it.
const NEEDS_ONNX: &str = "embedder.provider = \"local\" needs the \"onnx\" cargo feature";

#[derive(Default)]
struct Fakes {
    recovery: FakeRecovery,
    service: FakeService,
    keychain: Arc<FakeKeychain>,
    loader: FakeLoader,
    readiness: FakeReadiness,
    model_cached: AtomicBool,
    local_unavailable: bool,
    claude: FakeClaude,
    out: Mutex<Vec<u8>>,
}

fn run(home: &Path, fakes: &Fakes, options: &SetupOptions) -> Result<SetupReport, SetupError> {
    run_waiting(home, fakes, options, Duration::from_secs(20))
}

fn run_waiting(
    home: &Path,
    fakes: &Fakes,
    options: &SetupOptions,
    lock_wait: Duration,
) -> Result<SetupReport, SetupError> {
    run_as(
        home,
        Path::new("/home/ada/.local/bin/liam"),
        fakes,
        options,
        lock_wait,
    )
}

fn run_as(
    home: &Path,
    exe: &Path,
    fakes: &Fakes,
    options: &SetupOptions,
    lock_wait: Duration,
) -> Result<SetupReport, SetupError> {
    let keychain: Arc<dyn KeychainItems> = fakes.keychain.clone();
    let out: &Mutex<dyn Write + Send> = &fakes.out;
    let model_cached = |_: &str| fakes.model_cached.load(Ordering::SeqCst);
    let local_available = || {
        anyhow::ensure!(!fakes.local_unavailable, "{NEEDS_ONNX}");
        Ok(())
    };
    let env = SetupEnv {
        home,
        exe,
        version: "0.4.0",
        service: &fakes.service,
        keychain: &keychain,
        loader: &fakes.loader,
        readiness: &fakes.readiness,
        model_cached: &model_cached,
        local_available: &local_available,
        claude: &fakes.claude,
        recovery: &fakes.recovery,
        out,
        lock_wait,
    };
    setup(&env, options)
}

fn options() -> SetupOptions {
    SetupOptions {
        model: ModelChoice::Fetch,
        explicit: true,
        key_source: MasterKeySource::Keychain,
        receipt: Some((InstallMethod::Script, PathBuf::from("/home/ada/.local/bin"))),
    }
}

fn snapshot(root: &Path) -> BTreeMap<PathBuf, (Vec<u8>, SystemTime)> {
    let mut files = BTreeMap::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(dir) = pending.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else {
                let modified = std::fs::metadata(&path).unwrap().modified().unwrap();
                files.insert(path.clone(), (std::fs::read(&path).unwrap(), modified));
            }
        }
    }
    files
}

#[test]
fn a_fresh_run_creates_the_folder_config_key_receipt_and_job() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes::default();

    // Act
    let report = run(home.path(), &fakes, &options()).unwrap();

    // Assert
    let liam = home.path().join(".liam");
    assert_eq!(
        std::fs::metadata(&liam).unwrap().permissions().mode() & 0o777,
        0o700
    );
    let config = std::fs::read_to_string(liam.join("liam.toml")).unwrap();
    assert!(config.contains("master_key = \"keychain\""), "{config}");
    assert!(fakes
        .keychain
        .read(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT)
        .unwrap()
        .is_some());
    assert!(liam.join("install.toml").is_file());
    assert_eq!(fakes.service.installs.load(Ordering::SeqCst), 1);
    assert_eq!(fakes.loader.calls.load(Ordering::SeqCst), 1);
    assert_eq!(fakes.readiness.calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        report.created,
        vec![
            Step::Folder,
            Step::Config,
            Step::Key,
            Step::Receipt,
            Step::JobInstall
        ]
    );
}

#[test]
fn a_second_run_changes_nothing() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes::default();
    run(home.path(), &fakes, &options()).unwrap();
    fakes.model_cached.store(true, Ordering::SeqCst);
    let before = snapshot(&home.path().join(".liam"));

    // Act
    let report = run(home.path(), &fakes, &options()).unwrap();

    // Assert
    assert_eq!(snapshot(&home.path().join(".liam")), before);
    assert_eq!(fakes.keychain.adds.load(Ordering::SeqCst), 1);
    assert_eq!(fakes.loader.calls.load(Ordering::SeqCst), 1);
    assert!(!report.created.contains(&Step::Config));
    assert!(!report.created.contains(&Step::Key));
    assert!(!report.created.contains(&Step::JobInstall));
}

#[test]
fn an_explicit_rerun_restarts_the_loaded_job() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes::default();
    run(home.path(), &fakes, &options()).unwrap();

    // Act
    run(home.path(), &fakes, &options()).unwrap();

    // Assert
    assert_eq!(fakes.service.installs.load(Ordering::SeqCst), 2);
    assert!(output(&fakes).contains("Restarted liamd."));
}

#[test]
fn a_rerun_that_fails_after_the_restart_keeps_the_job() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let mut fakes = Fakes::default();
    run(home.path(), &fakes, &options()).unwrap();
    fakes.readiness.fail = true;

    // Act
    let result = run(home.path(), &fakes, &options());

    // Assert
    assert!(result.is_err());
    assert_eq!(fakes.service.removes.load(Ordering::SeqCst), 0);
}

#[test]
fn without_a_model_fetch_the_loader_is_never_called() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes::default();
    let options = SetupOptions {
        model: ModelChoice::Skip,
        ..options()
    };

    // Act
    run(home.path(), &fakes, &options).unwrap();

    // Assert
    assert_eq!(fakes.loader.calls.load(Ordering::SeqCst), 0);
}

/// The provider the config under `home` resolves to.
fn provider_of(home: &Path) -> String {
    let text = std::fs::read_to_string(home.join(".liam/liam.toml")).unwrap();
    let config =
        crate::config::Config::from_value(toml::from_str(&text).unwrap(), home.to_str().unwrap())
            .unwrap();
    config.embedder.provider
}

fn with_model(model: ModelChoice) -> SetupOptions {
    SetupOptions { model, ..options() }
}

fn write_existing_config(home: &Path, embedder: &str) {
    let liam = home.join(".liam");
    std::fs::create_dir_all(&liam).unwrap();
    std::fs::write(liam.join("liam.toml"), embedder).unwrap();
}

#[test]
fn a_new_home_with_the_default_choice_is_model_free_and_fetches_nothing() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes::default();

    // Act
    run(home.path(), &fakes, &with_model(ModelChoice::IfConfigured)).unwrap();

    // Assert
    assert_eq!(provider_of(home.path()), "none");
    assert_eq!(fakes.loader.calls.load(Ordering::SeqCst), 0);
}

#[test]
fn a_new_home_with_the_model_requested_selects_local_and_fetches_exactly_once() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes::default();

    // Act
    run(home.path(), &fakes, &with_model(ModelChoice::Fetch)).unwrap();

    // Assert
    assert_eq!(provider_of(home.path()), "local");
    assert_eq!(fakes.loader.calls.load(Ordering::SeqCst), 1);
}

#[test]
fn a_new_home_with_the_model_skipped_stays_model_free() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes::default();

    // Act
    run(home.path(), &fakes, &with_model(ModelChoice::Skip)).unwrap();

    // Assert
    assert_eq!(provider_of(home.path()), "none");
    assert_eq!(fakes.loader.calls.load(Ordering::SeqCst), 0);
}

#[test]
fn an_existing_config_decides_the_fetch_when_the_choice_is_the_default() {
    for (embedder, fetches) in [
        ("[embedder]\nprovider = \"local\"\n", 1),
        ("[embedder]\nprofile = \"adaptive\"\n", 1),
        ("[embedder]\nprovider = \"none\"\n", 0),
        ("[gc]\n", 0),
    ] {
        // Arrange
        let home = tempfile::tempdir().unwrap();
        write_existing_config(home.path(), embedder);
        let fakes = Fakes::default();

        // Act
        run(home.path(), &fakes, &with_model(ModelChoice::IfConfigured)).unwrap();

        // Assert
        assert_eq!(
            fakes.loader.calls.load(Ordering::SeqCst),
            fetches,
            "{embedder}"
        );
    }
}

#[test]
fn skipping_the_model_fetches_nothing_even_when_the_config_is_local() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    write_existing_config(home.path(), "[embedder]\nprovider = \"local\"\n");
    let fakes = Fakes::default();

    // Act
    run(home.path(), &fakes, &with_model(ModelChoice::Skip)).unwrap();

    // Assert
    assert_eq!(fakes.loader.calls.load(Ordering::SeqCst), 0);
}

#[test]
fn a_build_without_the_local_embedder_fails_naming_the_feature_and_fetches_nothing() {
    for (choice, embedder) in [
        (ModelChoice::Fetch, "[gc]\n"),
        (
            ModelChoice::IfConfigured,
            "[embedder]\nprovider = \"local\"\n",
        ),
    ] {
        // Arrange
        let home = tempfile::tempdir().unwrap();
        write_existing_config(home.path(), embedder);
        let fakes = Fakes {
            local_unavailable: true,
            ..Fakes::default()
        };

        // Act
        let error = run(home.path(), &fakes, &with_model(choice)).unwrap_err();

        // Assert
        assert_eq!(error.step, Step::ModelFetch, "{choice:?}");
        assert!(error.to_string().contains(NEEDS_ONNX), "{error}");
        assert_eq!(fakes.loader.calls.load(Ordering::SeqCst), 0, "{choice:?}");
    }
}

#[test]
fn a_build_without_the_local_embedder_still_sets_up_a_model_free_config() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes {
        local_unavailable: true,
        ..Fakes::default()
    };

    // Act
    let result = run(home.path(), &fakes, &with_model(ModelChoice::IfConfigured));

    // Assert
    result.unwrap();
    assert_eq!(fakes.loader.calls.load(Ordering::SeqCst), 0);
}

#[test]
fn each_failing_step_undoes_what_earlier_steps_created_in_reverse_order() {
    // Arrange
    let cases = [
        Step::Folder,
        Step::Config,
        Step::Key,
        Step::ModelFetch,
        Step::Receipt,
        Step::JobInstall,
        Step::ReadyWait,
    ];
    let undoable = [Step::Config, Step::Key, Step::Receipt, Step::JobInstall];
    for failing in cases {
        for preexisting_config in [false, true] {
            if preexisting_config && matches!(failing, Step::Folder | Step::Config) {
                continue;
            }
            let home = tempfile::tempdir().unwrap();
            let liam = home.path().join(".liam");
            let config = liam.join("liam.toml");
            let original = "# mine\n[embedder]\nprovider = \"local\"\n";
            let mut fakes = Fakes::default();
            match failing {
                Step::Folder => std::fs::write(&liam, "in the way").unwrap(),
                Step::Config => {
                    std::fs::create_dir(&liam).unwrap();
                    std::fs::write(liam.join("setup.lock"), "").unwrap();
                    std::fs::set_permissions(&liam, std::fs::Permissions::from_mode(0o500))
                        .unwrap();
                }
                Step::Key => {
                    fakes.keychain = Arc::new(FakeKeychain {
                        fail_add: true,
                        ..FakeKeychain::default()
                    })
                }
                Step::ModelFetch => fakes.loader.fail = true,
                Step::Receipt => std::fs::create_dir_all(liam.join("install.toml")).unwrap(),
                Step::JobInstall => fakes.service.fail_install = true,
                Step::ReadyWait => fakes.readiness.fail = true,
            }
            if preexisting_config {
                std::fs::create_dir_all(&liam).unwrap();
                std::fs::write(&config, original).unwrap();
            }
            let would_create: Vec<Step> = undoable
                .iter()
                .copied()
                .filter(|step| !(preexisting_config && *step == Step::Config))
                .collect();
            let order = [
                Step::Folder,
                Step::Config,
                Step::Key,
                Step::ModelFetch,
                Step::Receipt,
                Step::JobInstall,
                Step::ReadyWait,
            ];
            let failing_at = order.iter().position(|step| *step == failing).unwrap();
            let mut expected: Vec<Step> = would_create
                .iter()
                .copied()
                .filter(|step| order.iter().position(|s| s == step).unwrap() < failing_at)
                .collect();
            expected.reverse();

            // Act
            let options = SetupOptions {
                explicit: failing != Step::Key,
                ..options()
            };
            let error = run(home.path(), &fakes, &options).unwrap_err();

            // Assert
            let label = format!("{failing:?}, preexisting config: {preexisting_config}");
            assert_eq!(error.step, failing, "{label}");
            assert!(
                error.to_string().contains(&format!("{failing:?}")),
                "{label}"
            );
            assert_eq!(error.rolled_back, expected, "{label}");
            if failing != Step::Folder {
                assert!(liam.is_dir(), "{label}");
            }
            if failing == Step::Config {
                std::fs::set_permissions(&liam, std::fs::Permissions::from_mode(0o700)).unwrap();
            }
            if failing != Step::Folder {
                assert!(!liam.join("install.toml").is_file(), "{label}");
                assert!(
                    fakes
                        .keychain
                        .read(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT)
                        .unwrap()
                        .is_none(),
                    "{label}"
                );
                assert!(!*fakes.service.loaded.lock().unwrap(), "{label}");
                assert_eq!(config.exists(), preexisting_config, "{label}");
            }
            if preexisting_config {
                assert_eq!(
                    std::fs::read_to_string(&config).unwrap(),
                    original,
                    "{label}"
                );
            }
        }
    }
}

fn output(fakes: &Fakes) -> String {
    String::from_utf8(fakes.out.lock().unwrap().clone()).unwrap()
}

fn failing_keychain() -> Arc<FakeKeychain> {
    Arc::new(FakeKeychain {
        fail_add: true,
        ..FakeKeychain::default()
    })
}

/// Seeds the registry in `data/log` with the key in `keychain`, as a daemon
/// that ran earlier would have.
fn seed_registry(home: &Path, keychain: &Arc<dyn KeychainItems>) {
    seed_registry_in(&home.join(".liam/data/log"), keychain);
}

fn seed_registry_in(log_dir: &Path, keychain: &Arc<dyn KeychainItems>) {
    std::fs::create_dir_all(log_dir).unwrap();
    let master =
        KeychainMaster::open_or_create(keychain, KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT).unwrap();
    liam_log::crypto::KeyRegistry::open(log_dir, Arc::new(master)).unwrap();
}

fn stored_key(fakes: &Fakes) -> Option<Vec<u8>> {
    fakes
        .keychain
        .read(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT)
        .unwrap()
        .map(|key| key.to_vec())
}

#[test]
fn an_existing_keychain_item_that_matches_the_registry_is_adopted() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes::default();
    let keychain: Arc<dyn KeychainItems> = fakes.keychain.clone();
    seed_registry(home.path(), &keychain);
    let before = stored_key(&fakes);
    let adds = fakes.keychain.adds.load(Ordering::SeqCst);

    // Act
    run(home.path(), &fakes, &options()).unwrap();

    // Assert
    assert_eq!(stored_key(&fakes), before);
    assert_eq!(fakes.keychain.adds.load(Ordering::SeqCst), adds);
    let config = std::fs::read_to_string(home.path().join(".liam/liam.toml")).unwrap();
    assert!(config.contains("master_key = \"keychain\""), "{config}");
}

/// Configs that move the log, each with where it then lives under the home.
const MOVED_LOGS: [(&str, &str); 4] = [
    ("[log]\ndir = \"~/custom-log\"\n", "custom-log"),
    ("[log]\ndir = \"wal\"\n", ".liam/data/wal"),
    ("database_path = \"store/a.db\"\n", ".liam/store/a.log"),
    ("", ".liam/data/liam.log"),
];

#[test]
fn a_key_that_matches_the_log_where_the_config_puts_it_is_adopted() {
    for (config, log_dir) in MOVED_LOGS {
        // Arrange
        let home = tempfile::tempdir().unwrap();
        let fakes = Fakes::default();
        let keychain: Arc<dyn KeychainItems> = fakes.keychain.clone();
        write_config(home.path(), config);
        seed_registry_in(&home.path().join(log_dir), &keychain);
        let before = stored_key(&fakes);

        // Act
        let result = run(home.path(), &fakes, &options());

        // Assert
        assert!(result.is_ok(), "{config:?}: {result:?}");
        assert_eq!(stored_key(&fakes), before, "{config:?}");
    }
}

#[test]
fn a_moved_log_with_no_key_is_refused_and_no_new_key_is_made() {
    for (config, log_dir) in MOVED_LOGS {
        // Arrange
        let home = tempfile::tempdir().unwrap();
        let fakes = Fakes::default();
        write_config(home.path(), config);
        let log_dir = home.path().join(log_dir);
        std::fs::create_dir_all(&log_dir).unwrap();
        std::fs::write(log_dir.join(REGISTRY_FILE), "").unwrap();

        // Act
        let result = run(home.path(), &fakes, &options());

        // Assert
        assert!(result.is_err(), "{config:?}");
        assert!(stored_key(&fakes).is_none(), "{config:?}");
    }
}

#[test]
fn an_existing_keychain_item_that_does_not_match_the_registry_is_refused() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes::default();
    let other: Arc<dyn KeychainItems> = Arc::new(MemoryKeychain::default());
    seed_registry(home.path(), &other);
    let own: Arc<dyn KeychainItems> = fakes.keychain.clone();
    KeychainMaster::open_or_create(&own, KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT).unwrap();
    let before = stored_key(&fakes);

    // Act
    let error = run(home.path(), &fakes, &options()).unwrap_err();

    // Assert
    assert_eq!(error.step, Step::Key);
    assert_eq!(stored_key(&fakes), before);
    assert_eq!(fakes.service.installs.load(Ordering::SeqCst), 0);
    assert!(!home.path().join(".liam/liam.toml").exists());
}

#[test]
fn a_key_file_that_matches_the_registry_is_adopted_and_one_that_does_not_is_refused() {
    // Arrange
    let file_options = SetupOptions {
        key_source: MasterKeySource::File,
        ..options()
    };
    for matching in [true, false] {
        let home = tempfile::tempdir().unwrap();
        let fakes = Fakes::default();
        let liam = home.path().join(".liam");
        let log_dir = liam.join("data/log");
        std::fs::create_dir_all(&log_dir).unwrap();
        let key_path = liam.join("liam.key");
        FileMaster::generate(&key_path).unwrap();
        let sealed_with = if matching {
            key_path.clone()
        } else {
            let other = home.path().join("other.key");
            FileMaster::generate(&other).unwrap();
            other
        };
        liam_log::crypto::KeyRegistry::open(
            &log_dir,
            Arc::new(FileMaster::open(&sealed_with).unwrap()),
        )
        .unwrap();
        let before = std::fs::read(&key_path).unwrap();

        // Act
        let result = run(home.path(), &fakes, &file_options);

        // Assert
        assert_eq!(result.is_ok(), matching);
        assert_eq!(std::fs::read(&key_path).unwrap(), before);
        assert_eq!(fakes.keychain.adds.load(Ordering::SeqCst), 0);
        let config = std::fs::read_to_string(liam.join("liam.toml")).ok();
        assert_eq!(
            config.is_some_and(|text| text.contains("master_key = \"file\"")),
            matching
        );
    }
}

#[test]
fn a_leftover_key_with_no_store_is_refused_and_nothing_is_written() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes::default();
    let own: Arc<dyn KeychainItems> = fakes.keychain.clone();
    KeychainMaster::open_or_create(&own, KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT).unwrap();
    let before = stored_key(&fakes);

    // Act
    let error = run(home.path(), &fakes, &options()).unwrap_err();

    // Assert
    assert_eq!(error.step, Step::Key);
    assert!(
        format!("{:#}", error.source).contains("liam uninstall --purge"),
        "{:#}",
        error.source
    );
    assert_eq!(stored_key(&fakes), before);
    assert!(!home.path().join(".liam/liam.toml").exists());
    assert!(!home.path().join(".liam/install.toml").exists());
    assert_eq!(fakes.service.installs.load(Ordering::SeqCst), 0);
}

#[test]
fn an_explicit_setup_with_a_failing_keychain_falls_back_to_the_key_file() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes {
        keychain: failing_keychain(),
        ..Fakes::default()
    };

    // Act
    run(home.path(), &fakes, &options()).unwrap();

    // Assert
    let liam = home.path().join(".liam");
    let config = std::fs::read_to_string(liam.join("liam.toml")).unwrap();
    assert!(config.contains("master_key = \"file\""), "{config}");
    assert!(liam.join("liam.key").is_file());
    assert!(output(&fakes).contains("falling back to the key file"));
}

#[test]
fn an_automatic_setup_with_a_failing_keychain_fails_and_writes_no_key() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes {
        keychain: failing_keychain(),
        ..Fakes::default()
    };
    let options = SetupOptions {
        explicit: false,
        ..options()
    };

    // Act
    let error = run(home.path(), &fakes, &options).unwrap_err();

    // Assert
    assert_eq!(error.step, Step::Key);
    assert!(
        format!("{:#}", error.source).contains("liam setup"),
        "{:#}",
        error.source
    );
    assert!(!home.path().join(".liam/liam.key").exists());
    assert!(stored_key(&fakes).is_none());
}

#[test]
fn setup_says_that_any_process_of_the_user_can_read_the_key_in_both_sources() {
    // Arrange
    let sources = [MasterKeySource::Keychain, MasterKeySource::File];
    for key_source in sources {
        let home = tempfile::tempdir().unwrap();
        let fakes = Fakes::default();
        let options = SetupOptions {
            key_source,
            ..options()
        };

        // Act
        run(home.path(), &fakes, &options).unwrap();

        // Assert
        assert!(
            output(&fakes).contains("Any process running as your user can read the master key"),
            "{key_source:?}"
        );
    }
}

#[test]
fn two_threads_setting_up_at_once_make_one_key_and_one_config() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes::default();
    let barrier = std::sync::Barrier::new(2);

    // Act
    let results: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..2)
            .map(|_| {
                scope.spawn(|| {
                    barrier.wait();
                    run(home.path(), &fakes, &options())
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    // Assert
    assert!(results.iter().all(Result::is_ok), "{results:?}");
    assert_eq!(fakes.keychain.adds.load(Ordering::SeqCst), 1);
    // The second run restarts the job the first one installed.
    assert_eq!(fakes.service.installs.load(Ordering::SeqCst), 2);
    let created_jobs = results
        .iter()
        .filter(|r| r.as_ref().unwrap().created.contains(&Step::JobInstall))
        .count();
    assert_eq!(created_jobs, 1);
    let created_configs = results
        .iter()
        .filter(|r| r.as_ref().unwrap().created.contains(&Step::Config))
        .count();
    let created_keys = results
        .iter()
        .filter(|r| r.as_ref().unwrap().created.contains(&Step::Key))
        .count();
    assert_eq!((created_configs, created_keys), (1, 1));
}

#[test]
fn a_lock_held_past_the_wait_fails_the_waiter_and_writes_nothing() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes::default();
    let held = SetupLock::acquire(home.path(), Duration::from_secs(5)).unwrap();
    let before = snapshot(&home.path().join(".liam"));

    // Act
    let error =
        run_waiting(home.path(), &fakes, &options(), Duration::from_millis(150)).unwrap_err();

    // Assert
    assert!(error.to_string().contains("setup in progress"), "{error}");
    assert_eq!(snapshot(&home.path().join(".liam")), before);
    assert_eq!(fakes.keychain.adds.load(Ordering::SeqCst), 0);
    assert_eq!(fakes.service.installs.load(Ordering::SeqCst), 0);
    drop(held);
}

#[test]
fn a_lock_file_replaced_while_waiting_is_detected_and_the_lock_retaken() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let lock_path = home.path().join(".liam").join("setup.lock");
    let held = SetupLock::acquire(home.path(), Duration::from_secs(5)).unwrap();

    // Act
    let (waiter, second) = std::thread::scope(|scope| {
        let waiter =
            scope.spawn(|| SetupLock::acquire(home.path(), Duration::from_secs(10)).unwrap());
        std::thread::sleep(Duration::from_millis(300));
        std::fs::remove_file(&lock_path).unwrap();
        std::fs::write(&lock_path, "").unwrap();
        drop(held);
        let waiter = waiter.join().unwrap();
        // The waiter must hold the new file, so a third taker has to wait.
        let second = SetupLock::acquire(home.path(), Duration::from_millis(150));
        (waiter, second)
    });

    // Assert
    let error = second.unwrap_err();
    assert!(error.to_string().contains("setup in progress"), "{error}");
    drop(waiter);
}

fn automatic(
    home: &Path,
    fakes: &Fakes,
    service: &dyn ServiceManager,
    err: &Mutex<Vec<u8>>,
) -> anyhow::Result<Option<SetupReport>> {
    automatic_for(Need::Daemon, home, fakes, service, err)
}

fn automatic_for(
    need: Need,
    home: &Path,
    fakes: &Fakes,
    service: &dyn ServiceManager,
    err: &Mutex<Vec<u8>>,
) -> anyhow::Result<Option<SetupReport>> {
    let keychain: Arc<dyn KeychainItems> = fakes.keychain.clone();
    let exe = PathBuf::from("/home/ada/.local/bin/liam");
    let out: &Mutex<dyn Write + Send> = &fakes.out;
    let err: &Mutex<dyn Write + Send> = err;
    let model_cached = |_: &str| fakes.model_cached.load(Ordering::SeqCst);
    let local_available = || {
        anyhow::ensure!(!fakes.local_unavailable, "{NEEDS_ONNX}");
        Ok(())
    };
    let env = SetupEnv {
        home,
        exe: &exe,
        version: "0.4.0",
        service,
        keychain: &keychain,
        loader: &fakes.loader,
        readiness: &fakes.readiness,
        model_cached: &model_cached,
        local_available: &local_available,
        claude: &fakes.claude,
        recovery: &fakes.recovery,
        out,
        lock_wait: Duration::from_secs(20),
    };
    ensure_set_up(&env, need, err)
}

fn text(buffer: &Mutex<Vec<u8>>) -> String {
    String::from_utf8_lossy(&buffer.lock().unwrap()).into_owned()
}

#[test]
fn a_set_up_environment_triggers_nothing() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes::default();
    run(home.path(), &fakes, &options()).unwrap();
    let err = Mutex::new(Vec::new());
    let before = snapshot(&home.path().join(".liam"));

    // Act
    let report = automatic(home.path(), &fakes, &fakes.service, &err).unwrap();

    // Assert
    assert!(report.is_none());
    assert_eq!(text(&err), "");
    assert_eq!(fakes.service.installs.load(Ordering::SeqCst), 1);
    assert_eq!(snapshot(&home.path().join(".liam")), before);
}

#[test]
fn a_missing_config_triggers_setup_once() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes::default();
    let err = Mutex::new(Vec::new());

    // Act
    let first = automatic(home.path(), &fakes, &fakes.service, &err).unwrap();
    let second = automatic(home.path(), &fakes, &fakes.service, &err).unwrap();

    // Assert
    assert!(first.is_some());
    assert!(second.is_none());
    assert_eq!(fakes.service.installs.load(Ordering::SeqCst), 1);
    assert_eq!(text(&err).matches(NOT_SET_UP_NOTICE).count(), 1);
    assert!(home.path().join(".liam/liam.toml").is_file());
}

#[test]
fn a_job_that_is_not_loaded_triggers_setup() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes::default();
    run(home.path(), &fakes, &options()).unwrap();
    *fakes.service.loaded.lock().unwrap() = false;
    let err = Mutex::new(Vec::new());

    // Act
    let report = automatic(home.path(), &fakes, &fakes.service, &err).unwrap();

    // Assert
    assert!(report.is_some());
    assert_eq!(fakes.service.installs.load(Ordering::SeqCst), 2);
    assert!(text(&err).contains(NOT_SET_UP_NOTICE));
}

#[test]
fn a_command_that_needs_only_the_install_leaves_a_stopped_job_stopped() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes::default();
    run(home.path(), &fakes, &options()).unwrap();
    *fakes.service.loaded.lock().unwrap() = false;
    let err = Mutex::new(Vec::new());

    // Act
    let report = automatic_for(Need::Install, home.path(), &fakes, &fakes.service, &err).unwrap();

    // Assert
    assert!(report.is_none());
    assert_eq!(fakes.service.installs.load(Ordering::SeqCst), 1);
    assert_eq!(text(&err), "");
}

#[test]
fn a_command_that_needs_only_the_install_sets_up_a_missing_config() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes::default();
    let err = Mutex::new(Vec::new());

    // Act
    let report = automatic_for(Need::Install, home.path(), &fakes, &fakes.service, &err).unwrap();

    // Assert
    assert!(report.is_some());
    assert_eq!(fakes.service.installs.load(Ordering::SeqCst), 1);
}

#[test]
fn automatic_setup_writes_nothing_to_stdout() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes::default();
    let err = Mutex::new(Vec::new());

    // Act
    automatic(home.path(), &fakes, &fakes.service, &err).unwrap();

    // Assert
    assert!(fakes.out.lock().unwrap().is_empty());
    assert!(text(&err).starts_with(NOT_SET_UP_NOTICE));
}

#[test]
fn automatic_setup_fetches_no_model_and_starts_nothing_else() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes::default();
    let err = Mutex::new(Vec::new());

    // Act
    let options = automatic_options();
    automatic(home.path(), &fakes, &fakes.service, &err).unwrap();

    // Assert
    assert_eq!(options.model, ModelChoice::Skip);
    assert!(!options.explicit);
    assert!(options.receipt.is_none());
    assert_eq!(fakes.loader.calls.load(Ordering::SeqCst), 0);
}

/// A launchctl that never answers until its deadline, then reports a timeout.
struct HangingRunner {
    timeouts: Arc<Mutex<Vec<Duration>>>,
}

impl crate::service::launchd::CommandRunner for HangingRunner {
    fn run(&self, _program: &str, _args: &[&str], timeout: Duration) -> std::io::Result<bool> {
        self.timeouts.lock().unwrap().push(timeout);
        std::thread::sleep(Duration::from_millis(20));
        Err(std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            "launchctl did not finish in time",
        ))
    }
}

#[test]
fn a_hanging_launchctl_fails_automatic_setup_within_its_timeout() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes::default();
    run(home.path(), &fakes, &options()).unwrap();
    let timeouts = Arc::new(Mutex::new(Vec::new()));
    let runner = HangingRunner {
        timeouts: timeouts.clone(),
    };
    let service = crate::service::launchd::Launchd::new(
        runner,
        "gui/501".to_owned(),
        home.path().join("agents"),
    );
    let err = Mutex::new(Vec::new());

    // Act
    let result = automatic(home.path(), &fakes, &service, &err);

    // Assert
    let error = format!("{:#}", result.unwrap_err());
    assert!(error.contains("launchctl"), "{error}");
    assert_eq!(
        *timeouts.lock().unwrap(),
        [crate::service::launchd::LAUNCHCTL_TIMEOUT]
    );
}

#[test]
fn only_the_default_config_path_gets_automatic_setup() {
    // Arrange
    let flag = Path::new("/tmp/other.toml");

    // Act
    let results = [
        uses_default_config(None, None),
        uses_default_config(None, Some("")),
        uses_default_config(Some(flag), None),
        uses_default_config(None, Some("/tmp/other.toml")),
    ];

    // Assert
    assert_eq!(results, [true, true, false, false]);
}

#[test]
fn a_home_equal_to_the_password_database_home_is_the_real_home() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let link = dir.path().join("link");
    std::os::unix::fs::symlink(dir.path(), &link).unwrap();

    // Act
    let same = home_is_real_home(dir.path(), dir.path());
    let through_a_link = home_is_real_home(&link, dir.path());

    // Assert
    assert!(same);
    assert!(through_a_link);
}

#[test]
fn a_home_in_another_folder_is_not_the_real_home() {
    // Arrange
    let one = tempfile::tempdir().unwrap();
    let other = tempfile::tempdir().unwrap();

    // Act
    let different = home_is_real_home(one.path(), other.path());
    let missing = home_is_real_home(&one.path().join("gone"), one.path());

    // Assert
    assert!(!different);
    assert!(!missing);
}

#[test]
fn an_explicit_setup_adds_the_marketplace_then_installs_the_plugin_last() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes::default();

    // Act
    run(home.path(), &fakes, &options()).unwrap();

    // Assert
    assert_eq!(
        fakes.claude.lines(),
        [
            "claude plugin marketplace add protocortex/liam",
            "claude plugin install liam@protocortex"
        ]
    );
}

#[test]
fn a_failing_claude_does_not_fail_or_undo_setup() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes {
        claude: FakeClaude::with(Behavior::Fail),
        ..Fakes::default()
    };

    // Act
    let report = run(home.path(), &fakes, &options()).unwrap();

    // Assert
    assert!(report.created.contains(&Step::JobInstall));
    assert!(text(&fakes.out).contains("warning"));
    assert_eq!(fakes.service.removes.load(Ordering::SeqCst), 0);
}

#[test]
fn a_failed_setup_never_reaches_the_plugin_step() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes {
        readiness: FakeReadiness {
            fail: true,
            ..FakeReadiness::default()
        },
        ..Fakes::default()
    };

    // Act
    let result = run(home.path(), &fakes, &options());

    // Assert
    assert!(result.is_err());
    assert!(fakes.claude.lines().is_empty());
}

#[test]
fn an_automatic_setup_never_runs_claude() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes::default();
    let err = Mutex::new(Vec::new());

    // Act
    automatic(home.path(), &fakes, &fakes.service, &err).unwrap();

    // Assert
    assert!(fakes.claude.lines().is_empty());
}

#[test]
fn setup_recovers_an_interrupted_upgrade_once_with_the_lock_held() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes::default();

    // Act
    run(home.path(), &fakes, &options()).unwrap();

    // Assert
    assert_eq!(fakes.recovery.calls.load(Ordering::SeqCst), 1);
    assert!(fakes.recovery.lock_was_held.load(Ordering::SeqCst));
}

#[test]
fn a_failed_recovery_is_reported_and_setup_carries_on() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes {
        recovery: FakeRecovery {
            fail: true,
            ..FakeRecovery::default()
        },
        ..Fakes::default()
    };

    // Act
    let report = run(home.path(), &fakes, &options());

    // Assert
    assert!(report.is_ok());
    let printed = text(&fakes.out);
    assert!(printed.contains("interrupted upgrade"), "{printed}");
    assert!(printed.contains("could not be restored"), "{printed}");
}

#[test]
fn a_recovery_that_went_back_to_the_old_version_stops_setup() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes {
        recovery: FakeRecovery {
            rolled_back: true,
            ..FakeRecovery::default()
        },
        ..Fakes::default()
    };

    // Act
    let error = run(home.path(), &fakes, &options()).unwrap_err();

    // Assert
    assert_eq!(error.step, Step::Folder);
    assert!(error.source.is::<UpgradeFailed>());
    assert!(!receipt::receipt_path(home.path()).exists());
}

#[test]
fn a_rollback_keeps_a_key_the_daemon_already_registered() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes {
        loader: FakeLoader {
            fail: true,
            plant_registry: Some(home.path().join(".liam/data/log").join(REGISTRY_FILE)),
            ..FakeLoader::default()
        },
        ..Fakes::default()
    };

    // Act
    let error = run(home.path(), &fakes, &options()).unwrap_err();

    // Assert
    assert_eq!(error.step, Step::ModelFetch);
    assert!(stored_key(&fakes).is_some());
    assert!(output(&fakes).contains("keeping the master key in the keychain"));
}

#[test]
fn a_fallback_key_file_does_not_duplicate_a_configured_key_file() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let liam = home.path().join(".liam");
    std::fs::create_dir_all(&liam).unwrap();
    let key_path = home.path().join("keys/mine.key");
    std::fs::write(
        liam.join("liam.toml"),
        format!("[encryption]\nkey_file = \"{}\"\n", key_path.display()),
    )
    .unwrap();
    let fakes = Fakes {
        keychain: failing_keychain(),
        ..Fakes::default()
    };
    std::fs::create_dir_all(key_path.parent().unwrap()).unwrap();

    // Act
    run(home.path(), &fakes, &options()).unwrap();

    // Assert
    let text = std::fs::read_to_string(liam.join("liam.toml")).unwrap();
    let table: toml::Table = toml::from_str(&text).expect(&text);
    let encryption = table["encryption"].as_table().unwrap();
    assert_eq!(encryption["master_key"].as_str(), Some("file"));
    assert_eq!(
        encryption["key_file"].as_str(),
        Some(key_path.to_str().unwrap())
    );
    assert!(key_path.is_file());
    assert!(!liam.join("liam.key").exists());
}

#[test]
fn a_step_is_named_in_plain_words() {
    // Arrange / Act
    let names: Vec<String> = STEPS.iter().map(ToString::to_string).collect();

    // Assert
    assert_eq!(
        names,
        [
            "folder",
            "config",
            "key",
            "model download",
            "install receipt",
            "launchd job",
            "daemon start"
        ]
    );
}

fn write_config(home: &Path, text: &str) -> PathBuf {
    let liam = home.join(".liam");
    std::fs::create_dir_all(&liam).unwrap();
    let path = liam.join("liam.toml");
    std::fs::write(&path, text).unwrap();
    path
}

#[test]
fn the_probe_gives_up_with_the_socket_named_when_nothing_listens() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("liamd.sock");

    // Act
    let error = ProbeReadiness
        .wait_ready(&socket, PROBE_INTERVAL + Duration::from_millis(50))
        .unwrap_err();

    // Assert
    assert!(
        error.to_string().contains("no ready answer from"),
        "{error}"
    );
    assert!(error.to_string().contains("liamd.sock"), "{error}");
}

#[test]
fn a_daemon_with_every_session_slot_taken_counts_as_ready() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("liamd.sock");
    let listener = std::os::unix::net::UnixListener::bind(&socket).unwrap();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let _ = writeln!(
                stream.unwrap(),
                r#"{{"jsonrpc":"2.0","id":null,"error":{{"code":{},"message":"at capacity"}}}}"#,
                crate::health::OVER_CAP_ERROR_CODE
            );
        }
    });

    // Act
    let ready = ProbeReadiness.wait_ready(&socket, PROBE_INTERVAL);

    // Assert
    assert!(ready.is_ok(), "{ready:?}");
}

#[test]
fn a_log_with_no_key_anywhere_is_refused_and_no_new_key_is_made() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes::default();
    let log_dir = home.path().join(".liam/data/log");
    std::fs::create_dir_all(&log_dir).unwrap();
    std::fs::write(log_dir.join(REGISTRY_FILE), "").unwrap();

    // Act
    let error = run(home.path(), &fakes, &options()).unwrap_err();

    // Assert
    assert_eq!(error.step, Step::Key);
    assert!(
        format!("{:#}", error.source).contains("its key is missing"),
        "{:#}",
        error.source
    );
    assert_eq!(stored_key(&fakes), None);
}

#[test]
fn a_key_file_that_cannot_be_read_is_refused_when_a_log_exists() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes::default();
    let liam = home.path().join(".liam");
    std::fs::create_dir_all(liam.join("data/log")).unwrap();
    std::fs::write(liam.join("data/log").join(REGISTRY_FILE), "").unwrap();
    std::fs::write(liam.join("liam.key"), "too short").unwrap();
    let file_options = SetupOptions {
        key_source: MasterKeySource::File,
        ..options()
    };

    // Act
    let error = run(home.path(), &fakes, &file_options).unwrap_err();

    // Assert
    assert_eq!(error.step, Step::Key);
    assert!(
        format!("{error:#}").contains("could not read the key file"),
        "{error:#}"
    );
}

#[test]
fn a_keychain_the_config_chose_does_not_fall_back_to_a_file() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes {
        keychain: failing_keychain(),
        ..Fakes::default()
    };
    write_config(home.path(), "[encryption]\nmaster_key = \"keychain\"\n");

    // Act
    let error = run(home.path(), &fakes, &options()).unwrap_err();

    // Assert
    assert_eq!(error.step, Step::Key);
    assert!(!home.path().join(".liam/liam.key").exists());
    assert!(
        format!("{:#}", error.source).contains("could not store the master key"),
        "{:#}",
        error.source
    );
}

#[test]
fn a_key_file_that_cannot_be_written_fails_the_key_step() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes::default();
    write_config(
        home.path(),
        "[encryption]\nmaster_key = \"file\"\nkey_file = \"~/missing/liam.key\"\n",
    );

    // Act
    let error = run(home.path(), &fakes, &options()).unwrap_err();

    // Assert
    assert_eq!(error.step, Step::Key);
    assert!(
        format!("{:#}", error.source).contains("could not write the key file"),
        "{:#}",
        error.source
    );
}

#[test]
fn a_config_that_cannot_be_rewritten_removes_the_key_made_for_it() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes::default();
    let config = write_config(home.path(), "[embedder]\nprovider = \"local\"\n");
    std::fs::set_permissions(&config, std::fs::Permissions::from_mode(0o444)).unwrap();

    // Act
    let error = run(home.path(), &fakes, &options()).unwrap_err();

    // Assert
    assert_eq!(error.step, Step::Key);
    assert!(
        format!("{:#}", error.source).contains("could not write"),
        "{:#}",
        error.source
    );
    assert_eq!(stored_key(&fakes), None);
}

#[test]
fn an_adopted_key_that_rewrote_the_config_restores_it_on_rollback() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let mut fakes = Fakes::default();
    let keychain: Arc<dyn KeychainItems> = fakes.keychain.clone();
    seed_registry(home.path(), &keychain);
    let config = write_config(
        home.path(),
        "[embedder]\nprovider = \"local\"\n[log]\ndir = \"~/.liam/data/log\"\n",
    );
    fakes.readiness.fail = true;

    // Act
    let error = run(home.path(), &fakes, &options()).unwrap_err();

    // Assert
    assert_eq!(error.step, Step::ReadyWait);
    assert_eq!(
        error.rolled_back,
        [Step::JobInstall, Step::Receipt, Step::Key]
    );
    assert_eq!(
        std::fs::read_to_string(config).unwrap(),
        "[embedder]\nprovider = \"local\"\n[log]\ndir = \"~/.liam/data/log\"\n"
    );
}

#[test]
fn a_rollback_restores_the_receipt_that_was_there_before() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let mut fakes = Fakes::default();
    fakes.service.fail_install = true;
    let old = Receipt {
        method: InstallMethod::Script,
        bin_dir: PathBuf::from("/home/ada/old/bin"),
        version: "0.1.0".to_owned(),
    };
    std::fs::create_dir_all(home.path().join(".liam")).unwrap();
    receipt::write(home.path(), &old).unwrap();

    // Act
    let error = run(home.path(), &fakes, &options()).unwrap_err();

    // Assert
    assert_eq!(error.step, Step::JobInstall);
    assert_eq!(receipt::read(home.path()).unwrap().receipt, Some(old));
}

#[test]
fn a_cellar_install_writes_a_homebrew_receipt_without_an_override() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes::default();
    let exe = Path::new("/opt/homebrew/Cellar/liam/0.4.0/bin/liam");
    let detected = SetupOptions {
        receipt: None,
        ..options()
    };

    // Act
    run_as(home.path(), exe, &fakes, &detected, Duration::from_secs(20)).unwrap();

    // Assert
    let written = receipt::read(home.path()).unwrap().receipt.unwrap();
    assert_eq!(written.method, InstallMethod::Homebrew);
    assert_eq!(written.bin_dir, PathBuf::from(HOMEBREW_BIN_DIR));
    assert_eq!(fakes.service.installs.load(Ordering::SeqCst), 1);
}

#[test]
fn an_unmanaged_binary_writes_no_receipt_and_installs_the_job_beside_it() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let fakes = Fakes::default();
    let unmanaged = SetupOptions {
        receipt: None,
        ..options()
    };

    // Act
    let report = run(home.path(), &fakes, &unmanaged).unwrap();

    // Assert
    assert!(!report.created.contains(&Step::Receipt));
    assert!(!home.path().join(".liam/install.toml").exists());
    assert_eq!(fakes.service.installs.load(Ordering::SeqCst), 1);
}

#[test]
fn a_line_the_output_cannot_take_is_dropped() {
    // Arrange
    struct Broken;
    impl Write for Broken {
        fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
            Err(std::io::ErrorKind::BrokenPipe.into())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let out: Mutex<Broken> = Mutex::new(Broken);

    // Act
    say(&out, "hello");

    // Assert
    assert!(out.lock().is_ok());
}

#[test]
fn removing_a_path_that_cannot_be_removed_names_it() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();

    // Act
    let missing = remove_file(&dir.path().join("absent"));
    let error = remove_file(dir.path()).unwrap_err();

    // Assert
    assert!(missing.is_ok());
    assert!(error.to_string().contains("could not remove"), "{error}");
}

#[test]
fn a_config_without_a_final_newline_gets_the_encryption_section_on_its_own_line() {
    // Arrange / Act
    let text = with_master_key("[gc]", MasterKeySource::Keychain);

    // Assert
    assert_eq!(text, "[gc]\n[encryption]\nmaster_key = \"keychain\"\n");
}

#[test]
fn a_tilde_key_file_needs_a_home_to_expand_against() {
    // Arrange
    let text = "[encryption]\nkey_file = \"~/liam.key\"\n";

    // Act
    let error = encryption_of(text, Path::new("liam.toml"), "").unwrap_err();

    // Assert
    assert!(error.to_string().contains("HOME is not set"), "{error}");
}

#[test]
fn a_rollback_that_cannot_remove_a_file_says_so_and_goes_on() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let liam = home.path().join(".liam");
    let mut fakes = Fakes::default();
    fakes.loader.fail = true;
    fakes.loader.lock_folder = Some(liam.clone());

    // Act
    let error = run(home.path(), &fakes, &options()).unwrap_err();
    std::fs::set_permissions(&liam, std::fs::Permissions::from_mode(0o700)).unwrap();

    // Assert
    assert_eq!(error.step, Step::ModelFetch);
    assert_eq!(error.rolled_back, [Step::Key]);
    assert!(
        output(&fakes).contains("could not undo the config step, remove it by hand"),
        "{}",
        output(&fakes)
    );
}

/// A store under `home` whose record says it was built with the local embedder.
fn write_local_store(home: &Path) {
    let database = home.join(".liam/data/liam.db");
    std::fs::create_dir_all(database.parent().unwrap()).unwrap();
    std::fs::write(&database, b"existing rows").unwrap();
    let fingerprint = crate::embedder_fingerprint::EmbedderFingerprint {
        provider: LOCAL_PROVIDER.to_string(),
        ..crate::embedder_fingerprint::EmbedderFingerprint::from_config(
            &Config::with_mock_embedder(),
        )
    };
    crate::embedder_fingerprint::record(&database, &fingerprint).unwrap();
}

#[test]
fn a_config_without_a_provider_over_a_local_store_is_pinned_so_the_default_fetches_nothing_new() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    write_existing_config(home.path(), "[gc]\n");
    write_local_store(home.path());
    let fakes = Fakes::default();
    fakes.model_cached.store(true, Ordering::SeqCst);

    // Act
    run(home.path(), &fakes, &with_model(ModelChoice::IfConfigured)).unwrap();

    // Assert
    assert_eq!(provider_of(home.path()), LOCAL_PROVIDER);
    assert_eq!(fakes.loader.calls.load(Ordering::SeqCst), 0);
}

#[test]
fn a_config_without_a_provider_over_a_store_with_no_vectors_stays_model_free() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    write_existing_config(home.path(), "[gc]\n");
    let fakes = Fakes::default();

    // Act
    run(home.path(), &fakes, &with_model(ModelChoice::IfConfigured)).unwrap();

    // Assert
    assert_eq!(provider_of(home.path()), "none");
}

#[test]
fn asking_for_the_model_on_a_config_without_a_provider_selects_local() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    write_existing_config(home.path(), "[gc]\n");
    let fakes = Fakes::default();

    // Act
    run(home.path(), &fakes, &with_model(ModelChoice::Fetch)).unwrap();

    // Assert
    assert_eq!(provider_of(home.path()), LOCAL_PROVIDER);
    assert_eq!(fakes.loader.calls.load(Ordering::SeqCst), 1);
}

#[test]
fn asking_for_the_model_on_a_config_that_says_none_keeps_it_and_says_so() {
    // Arrange
    let home = tempfile::tempdir().unwrap();
    let embedder = "[embedder]\nprovider = \"none\"\n";
    write_existing_config(home.path(), embedder);
    let fakes = Fakes::default();

    // Act
    run(home.path(), &fakes, &with_model(ModelChoice::Fetch)).unwrap();

    // Assert
    let text = std::fs::read_to_string(home.path().join(".liam/liam.toml")).unwrap();
    assert!(text.starts_with(embedder), "{text}");
    assert!(
        output(&fakes).contains("still selects"),
        "{}",
        output(&fakes)
    );
}
