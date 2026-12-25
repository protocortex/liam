// SPDX-License-Identifier: Apache-2.0
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};

use liam_log::crypto::MemoryKeychain;

use super::*;
use crate::claude_plugin::fake_runner::{Behavior, FakeClaude};
use crate::event_log::{KEYCHAIN_ACCOUNT, KEYCHAIN_SERVICE};
use crate::receipt::{self, InstallMethod, Receipt};
use crate::service::Plist;
use crate::setup::SetupLock;

#[derive(Default)]
struct FakeService {
    removes: AtomicUsize,
    loaded: bool,
    is_loaded_fails: bool,
    remove_fails: bool,
}

impl ServiceManager for FakeService {
    fn install(&self, _plist: &Plist) -> anyhow::Result<()> {
        Ok(())
    }
    fn remove(&self) -> anyhow::Result<()> {
        self.removes.fetch_add(1, Ordering::SeqCst);
        anyhow::ensure!(!self.remove_fails, "the job is still loaded");
        Ok(())
    }
    fn is_loaded(&self) -> anyhow::Result<bool> {
        anyhow::ensure!(!self.is_loaded_fails, "launchctl print failed");
        Ok(self.loaded)
    }
    fn stop(&self) -> anyhow::Result<()> {
        Ok(())
    }
    fn start(&self) -> anyhow::Result<()> {
        Ok(())
    }
}

struct World {
    home: tempfile::TempDir,
    service: FakeService,
    keychain: Arc<dyn KeychainItems>,
    out: Mutex<Vec<u8>>,
    claude: FakeClaude,
}

impl World {
    fn new() -> Self {
        Self {
            home: tempfile::tempdir().unwrap(),
            service: FakeService::default(),
            keychain: Arc::new(MemoryKeychain::default()),
            out: Mutex::new(Vec::new()),
            claude: FakeClaude::default(),
        }
    }

    /// A script install: every item uninstall knows about, plus data and a key.
    fn installed() -> Self {
        let world = Self::new();
        let liam = world.liam();
        for dir in ["models", "logs", "data/log"] {
            std::fs::create_dir_all(liam.join(dir)).unwrap();
            std::fs::write(liam.join(dir).join("file"), "x").unwrap();
        }
        for file in ["liamd.sock", "data/store.db", "setup.lock"] {
            std::fs::write(liam.join(file), "x").unwrap();
        }
        std::fs::write(
            liam.join("liam.toml"),
            "[encryption]\nmaster_key = \"keychain\"\n",
        )
        .unwrap();
        let bin = world.bin();
        std::fs::create_dir_all(&bin).unwrap();
        for name in ["liam", "liamd"] {
            std::fs::write(bin.join(name), "binary").unwrap();
        }
        world.write_receipt(InstallMethod::Script);
        world
            .keychain
            .add(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT, b"secret")
            .unwrap();
        world
    }

    fn liam(&self) -> PathBuf {
        self.home.path().join(".liam")
    }

    fn bin(&self) -> PathBuf {
        self.home.path().join("bin")
    }

    fn write_receipt(&self, method: InstallMethod) {
        let receipt = Receipt {
            method,
            bin_dir: self.bin(),
            version: "0.4.0".into(),
        };
        receipt::write(self.home.path(), &receipt).unwrap();
    }

    fn run(&self, options: UninstallOptions, terminal: bool, input: &str) -> anyhow::Result<()> {
        self.run_waiting(options, terminal, input, Duration::from_secs(5))
    }

    fn run_waiting(
        &self,
        options: UninstallOptions,
        terminal: bool,
        input: &str,
        lock_wait: Duration,
    ) -> anyhow::Result<()> {
        let input = Mutex::new(Cursor::new(input.as_bytes().to_vec()));
        let env = UninstallEnv {
            home: self.home.path(),
            service: &self.service,
            keychain: &self.keychain,
            stdin_is_terminal: terminal,
            input: &input,
            out: &self.out,
            claude: &self.claude,
            lock_wait,
        };
        uninstall(&env, options)
    }

    fn said(&self) -> String {
        String::from_utf8(self.out.lock().unwrap().clone()).unwrap()
    }

    fn key(&self) -> Option<Vec<u8>> {
        self.keychain
            .read(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT)
            .unwrap()
            .map(|key| key.to_vec())
    }
}

/// A keychain whose reads fail and whose other calls reach a real in-memory one.
struct UnreadableKeychain(MemoryKeychain);

impl KeychainItems for UnreadableKeychain {
    fn read(
        &self,
        _service: &str,
        _account: &str,
    ) -> Result<Option<zeroize::Zeroizing<Vec<u8>>>, liam_log::crypto::CryptoError> {
        Err(liam_log::crypto::CryptoError::Keychain(
            "keychain locked".to_owned(),
        ))
    }
    fn add(
        &self,
        service: &str,
        account: &str,
        secret: &[u8],
    ) -> Result<(), liam_log::crypto::CryptoError> {
        self.0.add(service, account, secret)
    }
    fn remove(&self, service: &str, account: &str) -> Result<(), liam_log::crypto::CryptoError> {
        self.0.remove(service, account)
    }
}

struct BrokenPipe;

impl Write for BrokenPipe {
    fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
        Err(std::io::ErrorKind::BrokenPipe.into())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Err(std::io::ErrorKind::BrokenPipe.into())
    }
}

const PURGE: UninstallOptions = UninstallOptions { purge: true };
const KEEP: UninstallOptions = UninstallOptions { purge: false };

fn exists(path: impl AsRef<Path>) -> bool {
    path.as_ref().exists()
}

#[test]
fn a_plain_uninstall_removes_what_liam_made_and_keeps_data_config_key_and_lock() {
    // Arrange
    let world = World::installed();

    // Act
    world.run(KEEP, false, "").unwrap();

    // Assert
    let liam = world.liam();
    assert_eq!(world.service.removes.load(Ordering::SeqCst), 1);
    assert!(!exists(world.bin().join("liam")));
    assert!(!exists(world.bin().join("liamd")));
    for gone in ["models", "logs", "liamd.sock", "install.toml"] {
        assert!(!exists(liam.join(gone)), "{gone} should be removed");
    }
    for kept in ["liam.toml", "data/store.db", "data/log/file", "setup.lock"] {
        assert!(exists(liam.join(kept)), "{kept} should stay");
    }
    assert_eq!(world.key(), Some(b"secret".to_vec()));
}

#[test]
fn a_purge_also_removes_the_key_the_data_and_the_whole_folder() {
    // Arrange
    let world = World::installed();

    // Act
    world.run(PURGE, false, "").unwrap();

    // Assert
    assert_eq!(world.service.removes.load(Ordering::SeqCst), 1);
    assert!(!exists(world.bin().join("liam")));
    assert!(!exists(world.bin().join("liamd")));
    assert_eq!(world.key(), None);
    assert!(!exists(world.liam()), "~/.liam should be gone");
}

#[test]
fn a_purge_removes_a_key_file_wherever_the_config_puts_it() {
    // Arrange
    let world = World::installed();
    let key_file = world.home.path().join("keys/liam.key");
    std::fs::create_dir_all(key_file.parent().unwrap()).unwrap();
    std::fs::write(&key_file, "secret").unwrap();
    std::fs::write(
        world.liam().join("liam.toml"),
        "[encryption]\nmaster_key = \"file\"\nkey_file = \"~/keys/liam.key\"\n",
    )
    .unwrap();

    // Act
    world.run(PURGE, false, "").unwrap();

    // Assert
    assert!(!exists(&key_file));
    assert!(!exists(world.liam()));
    assert_eq!(
        world.key(),
        Some(b"secret".to_vec()),
        "a file source never touches the keychain"
    );
}

#[test]
fn a_purge_with_an_unreadable_config_fails_before_removing_anything() {
    // Arrange
    let world = World::installed();
    std::fs::write(world.liam().join("liam.toml"), "[encryption").unwrap();

    // Act
    let result = world.run(PURGE, false, "");

    // Assert
    assert!(result.is_err());
    assert_eq!(world.service.removes.load(Ordering::SeqCst), 0);
    assert!(exists(world.bin().join("liam")));
    assert!(exists(world.liam().join("models")));
    assert_eq!(world.key(), Some(b"secret".to_vec()));
}

#[test]
fn the_purge_question_follows_the_warning_and_yes_purges() {
    for answer in ["y\n", "Y\n", "yes\n"] {
        // Arrange
        let world = World::installed();

        // Act
        world.run(KEEP, true, answer).unwrap();

        // Assert
        let said = world.said();
        let warning = said.find("cannot be undone").expect("a warning");
        let question = said
            .find("Also purge your data? [y/N]")
            .expect("a question");
        assert!(warning < question, "{said}");
        assert!(!exists(world.liam()), "answer {answer:?} should purge");
        assert_eq!(world.key(), None);
    }
}

#[test]
fn no_and_an_empty_answer_keep_the_data() {
    for answer in ["n\n", "\n", "", "maybe\n"] {
        // Arrange
        let world = World::installed();

        // Act
        world.run(KEEP, true, answer).unwrap();

        // Assert
        assert!(world.said().contains("Also purge your data? [y/N]"));
        assert!(
            exists(world.liam().join("data/store.db")),
            "answer {answer:?} should keep the data"
        );
        assert_eq!(world.key(), Some(b"secret".to_vec()));
        assert!(!exists(world.liam().join("models")));
    }
}

#[test]
fn without_a_terminal_the_answer_is_no_and_nothing_is_asked() {
    // Arrange
    let world = World::installed();

    // Act
    world.run(KEEP, false, "y\n").unwrap();

    // Assert
    assert!(!world.said().contains("Also purge your data?"));
    assert!(exists(world.liam().join("data/store.db")));
    assert_eq!(world.key(), Some(b"secret".to_vec()));
}

#[test]
fn the_purge_flag_never_asks() {
    // Arrange
    let world = World::installed();

    // Act
    world.run(PURGE, true, "n\n").unwrap();

    // Assert
    assert!(!world.said().contains("Also purge your data?"));
    assert!(!exists(world.liam()));
}

#[test]
fn binaries_outside_the_receipts_bin_dir_are_never_deleted() {
    // Arrange
    let world = World::installed();
    let elsewhere = world.home.path().join("elsewhere");
    std::fs::create_dir_all(&elsewhere).unwrap();
    std::fs::write(elsewhere.join("liam"), "binary").unwrap();
    std::fs::write(elsewhere.join("liamd"), "binary").unwrap();

    // Act
    world.run(PURGE, false, "").unwrap();

    // Assert
    assert!(exists(elsewhere.join("liam")));
    assert!(exists(elsewhere.join("liamd")));
    assert!(!exists(world.bin().join("liam")));
}

#[test]
fn a_corrupt_receipt_deletes_no_binaries_and_warns() {
    // Arrange
    let world = World::installed();
    std::fs::write(world.liam().join("install.toml"), "method = [").unwrap();

    // Act
    world.run(KEEP, false, "").unwrap();

    // Assert
    assert!(exists(world.bin().join("liam")));
    assert!(exists(world.bin().join("liamd")));
    assert!(world.said().contains("install.toml"), "{}", world.said());
    assert!(!exists(world.liam().join("models")));
    assert_eq!(world.service.removes.load(Ordering::SeqCst), 1);
}

#[test]
fn no_receipt_deletes_no_binaries_and_says_so() {
    // Arrange
    let world = World::installed();
    std::fs::remove_file(world.liam().join("install.toml")).unwrap();

    // Act
    world.run(KEEP, false, "").unwrap();

    // Assert
    assert!(exists(world.bin().join("liam")));
    assert!(
        world.said().contains("no install receipt"),
        "{}",
        world.said()
    );
}

#[test]
fn a_homebrew_install_keeps_its_binaries_and_points_at_brew() {
    // Arrange
    let world = World::installed();
    world.write_receipt(InstallMethod::Homebrew);

    // Act
    world.run(PURGE, false, "").unwrap();

    // Assert
    assert!(exists(world.bin().join("liam")));
    assert!(exists(world.bin().join("liamd")));
    assert!(
        world.said().contains("brew uninstall liam"),
        "{}",
        world.said()
    );
}

#[test]
fn a_second_run_succeeds_with_nothing_left_to_remove() {
    // Arrange
    let world = World::installed();
    world.run(KEEP, false, "").unwrap();

    // Act
    let again = world.run(KEEP, false, "");
    let purged = world.run(PURGE, false, "");
    let after_purge = world.run(PURGE, false, "");

    // Assert
    again.unwrap();
    purged.unwrap();
    after_purge.unwrap();
    assert!(!exists(world.liam()));
}

#[test]
fn an_empty_home_uninstalls_cleanly() {
    // Arrange
    let world = World::new();

    // Act
    let result = world.run(KEEP, false, "");

    // Assert
    result.unwrap();
    assert!(world.said().contains("not installed"));
    assert_eq!(world.service.removes.load(Ordering::SeqCst), 1);
    assert!(!exists(world.liam()));
}

#[test]
fn without_a_liam_folder_the_loaded_job_is_still_removed_and_nothing_is_created() {
    // Arrange
    let mut world = World::new();
    world.service.loaded = true;

    // Act
    world.run(KEEP, false, "").unwrap();

    // Assert
    assert_eq!(world.service.removes.load(Ordering::SeqCst), 1);
    assert_eq!(world.claude.lines(), ["claude plugin uninstall liam"]);
    assert!(world.said().contains("removed the liam job"));
    assert!(!world.said().contains("not installed"));
    assert!(!exists(world.liam()));
}

#[test]
fn without_a_liam_folder_a_purge_removes_the_keychain_key() {
    // Arrange
    let world = World::new();
    world
        .keychain
        .add(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT, b"secret")
        .unwrap();

    // Act
    world.run(PURGE, false, "").unwrap();

    // Assert
    assert_eq!(world.key(), None);
    assert!(world.said().contains("removed the liam key"));
    assert!(!exists(world.liam()));
}

#[test]
fn without_a_liam_folder_a_plain_uninstall_keeps_the_key() {
    // Arrange
    let world = World::new();
    world
        .keychain
        .add(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT, b"secret")
        .unwrap();

    // Act
    world.run(KEEP, false, "").unwrap();

    // Assert
    assert_eq!(world.key(), Some(b"secret".to_vec()));
}

#[test]
fn a_purge_of_a_symlinked_liam_folder_names_the_target_it_kept() {
    // Arrange
    let world = World::installed();
    let target = world.home.path().join("elsewhere/liam-data");
    std::fs::create_dir_all(target.parent().unwrap()).unwrap();
    std::fs::rename(world.liam(), &target).unwrap();
    std::os::unix::fs::symlink(&target, world.liam()).unwrap();

    // Act
    world.run(PURGE, false, "").unwrap();

    // Assert
    let said = world.said();
    assert!(said.contains(&target.display().to_string()), "{said}");
    assert!(!said.contains("your data and key are deleted"), "{said}");
    assert!(exists(target.join("data/store.db")));
    assert!(!exists(world.liam()));
    assert_eq!(world.key(), None);
}

#[test]
fn a_purge_names_a_database_outside_the_liam_folder_as_kept() {
    // Arrange
    let world = World::installed();
    let database = world.home.path().join("elsewhere/liam.db");
    std::fs::create_dir_all(database.parent().unwrap()).unwrap();
    std::fs::write(&database, "x").unwrap();
    std::fs::write(
        world.liam().join("liam.toml"),
        format!(
            "database_path = \"{}\"\n[encryption]\nmaster_key = \"keychain\"\n",
            database.display()
        ),
    )
    .unwrap();

    // Act
    world.run(PURGE, false, "").unwrap();

    // Assert
    let said = world.said();
    assert!(said.contains(&database.display().to_string()), "{said}");
    assert!(!said.contains("your data and key are deleted"), "{said}");
    assert!(exists(&database));
}

#[test]
fn a_borrowed_home_is_refused_naming_both_paths() {
    // Arrange
    let borrowed = tempfile::tempdir().unwrap();
    let real = tempfile::tempdir().unwrap();

    // Act
    let result = ensure_real_home(borrowed.path(), Some(real.path()));

    // Assert
    let error = result.unwrap_err().to_string();
    assert!(
        error.contains(&borrowed.path().display().to_string()),
        "{error}"
    );
    assert!(
        error.contains(&real.path().display().to_string()),
        "{error}"
    );
}

#[test]
fn the_real_home_and_an_unknown_passwd_home_are_decided_safely() {
    // Arrange
    let home = tempfile::tempdir().unwrap();

    // Act
    let same = ensure_real_home(home.path(), Some(home.path()));
    let unknown = ensure_real_home(home.path(), None);

    // Assert
    same.unwrap();
    assert!(unknown.is_err());
}

#[test]
fn uninstalling_again_after_a_purge_leaves_no_liam_folder() {
    // Arrange
    let world = World::installed();
    world.run(PURGE, false, "").unwrap();

    // Act
    let result = world.run(KEEP, false, "");

    // Assert
    result.unwrap();
    assert!(!exists(world.liam()));
}

fn hold_lock(home: &Path, hold: Duration) -> std::thread::JoinHandle<()> {
    let home = home.to_path_buf();
    let (held, wait_for_held) = mpsc::channel();
    let handle = std::thread::spawn(move || {
        let lock = SetupLock::acquire(&home, Duration::from_secs(5)).unwrap();
        held.send(()).unwrap();
        std::thread::sleep(hold);
        drop(lock);
    });
    wait_for_held.recv().unwrap();
    handle
}

#[test]
fn uninstall_waits_for_a_held_setup_lock_and_then_proceeds() {
    // Arrange
    let world = World::installed();
    let holder = hold_lock(world.home.path(), Duration::from_millis(300));

    // Act
    let result = world.run(KEEP, false, "");
    holder.join().unwrap();

    // Assert
    result.unwrap();
    assert!(!exists(world.liam().join("models")));
    assert!(!exists(world.bin().join("liam")));
}

#[test]
fn a_lock_held_past_the_wait_fails_with_setup_in_progress_and_removes_nothing() {
    // Arrange
    let world = World::installed();
    let holder = hold_lock(world.home.path(), Duration::from_millis(600));

    // Act
    let result = world.run_waiting(PURGE, false, "", Duration::from_millis(100));
    holder.join().unwrap();

    // Assert
    let error = format!("{:#}", result.unwrap_err());
    assert!(error.contains("setup in progress"), "{error}");
    assert_eq!(world.service.removes.load(Ordering::SeqCst), 0);
    assert!(exists(world.bin().join("liam")));
    assert!(exists(world.liam().join("models")));
    assert!(exists(world.liam().join("install.toml")));
    assert_eq!(world.key(), Some(b"secret".to_vec()));
}

#[test]
fn a_job_that_cannot_be_stopped_fails_uninstall_and_leaves_every_file_alone() {
    // Arrange
    let mut world = World::installed();
    world.service.remove_fails = true;

    // Act
    let result = world.run(PURGE, false, "");

    // Assert
    let error = format!("{:#}", result.unwrap_err());
    assert!(error.contains("could not remove the liam job"), "{error}");
    assert!(error.contains("still loaded"), "{error}");
    assert!(exists(world.liam().join("data/store.db")));
    assert!(exists(world.liam().join("models")));
    assert!(exists(world.bin().join("liamd")));
    assert_eq!(world.key(), Some(b"secret".to_vec()));
}

#[test]
fn the_setup_lock_stays_held_while_the_folder_is_removed() {
    // Arrange
    let world = World::installed();
    let lock = SetupLock::acquire(world.home.path(), Duration::from_secs(1)).unwrap();
    let mut lock_was_held = false;

    // Act
    remove_folder_holding(lock, &world.liam(), |path| {
        lock_was_held = SetupLock::acquire(world.home.path(), Duration::ZERO).is_err();
        remove_path(path)
    })
    .unwrap();

    // Assert
    assert!(lock_was_held);
    assert!(!exists(world.liam()));
}

#[test]
fn uninstall_removes_the_claude_plugin() {
    // Arrange
    let world = World::installed();

    // Act
    world.run(KEEP, false, "").unwrap();

    // Assert
    assert_eq!(world.claude.lines(), ["claude plugin uninstall liam"]);
}

#[test]
fn a_failing_claude_only_warns_and_the_rest_of_uninstall_completes() {
    // Arrange
    let mut world = World::installed();
    world.claude = FakeClaude::with(Behavior::Fail);

    // Act
    world.run(PURGE, false, "").unwrap();

    // Assert
    assert!(world.said().contains("warning"), "{}", world.said());
    assert!(!exists(world.bin().join("liamd")));
    assert_eq!(world.key(), None);
    assert!(!exists(world.liam()));
}

#[test]
fn a_job_state_that_cannot_be_read_still_removes_the_job_and_reports_nothing_found() {
    // Arrange
    let mut world = World::new();
    world.service.is_loaded_fails = true;

    // Act
    world.run(KEEP, false, "").unwrap();

    // Assert
    assert_eq!(world.service.removes.load(Ordering::SeqCst), 1);
    assert!(world.said().contains("not installed"), "{}", world.said());
}

#[test]
fn a_keychain_that_cannot_be_read_is_reported_as_no_key_found_on_a_purge() {
    // Arrange
    let mut world = World::new();
    world.keychain = Arc::new(UnreadableKeychain(MemoryKeychain::default()));

    // Act
    world.run(PURGE, false, "").unwrap();

    // Assert
    assert!(world.said().contains("not installed"), "{}", world.said());
}

#[test]
fn an_output_that_cannot_be_written_does_not_stop_the_uninstall() {
    // Arrange
    let world = World::installed();
    let input = Mutex::new(Cursor::new(b"n\n".to_vec()));
    let out: Mutex<BrokenPipe> = Mutex::new(BrokenPipe);
    let env = UninstallEnv {
        home: world.home.path(),
        service: &world.service,
        keychain: &world.keychain,
        stdin_is_terminal: true,
        input: &input,
        out: &out,
        claude: &world.claude,
        lock_wait: Duration::from_secs(5),
    };

    // Act
    let result = uninstall(&env, KEEP);

    // Assert
    assert!(result.is_ok(), "{result:?}");
    assert!(!exists(world.bin().join("liam")));
}

#[test]
fn a_purge_whose_config_path_cannot_be_read_fails_naming_it() {
    // Arrange
    let world = World::installed();
    std::fs::remove_file(world.liam().join("liam.toml")).unwrap();
    std::fs::create_dir(world.liam().join("liam.toml")).unwrap();

    // Act
    let error = world.run(PURGE, false, "").unwrap_err();

    // Assert
    assert!(format!("{error:#}").contains("could not read"), "{error:#}");
    assert_eq!(world.service.removes.load(Ordering::SeqCst), 0);
}

#[test]
fn a_receipt_naming_a_relative_bin_dir_removes_no_binary() {
    // Arrange
    let world = World::installed();
    receipt::write(
        world.home.path(),
        &Receipt {
            method: InstallMethod::Script,
            bin_dir: PathBuf::from("relative/bin"),
            version: "0.4.0".into(),
        },
    )
    .unwrap();

    // Act
    let error = world.run(KEEP, false, "").unwrap_err();

    // Assert
    assert!(
        format!("{error:#}").contains("relative folder"),
        "{error:#}"
    );
    assert!(exists(world.bin().join("liam")));
}

#[test]
fn a_binary_that_cannot_be_removed_fails_naming_its_path() {
    use std::os::unix::fs::PermissionsExt;

    // Arrange
    let world = World::installed();
    std::fs::set_permissions(world.bin(), std::fs::Permissions::from_mode(0o555)).unwrap();

    // Act
    let result = world.run(KEEP, false, "");

    // Assert
    std::fs::set_permissions(world.bin(), std::fs::Permissions::from_mode(0o755)).unwrap();
    let error = result.unwrap_err();
    assert!(
        format!("{error:#}").contains("could not remove"),
        "{error:#}"
    );
    assert!(exists(world.bin().join("liam")));
}
