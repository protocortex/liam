// SPDX-License-Identifier: Apache-2.0
//! `liam setup`: makes a machine ready to run liam, and undoes what a failed
//! run created.
//!
//! Every dependency arrives through [`SetupEnv`], so the steps run against a
//! temporary home and fakes in tests.

use std::fs::{File, TryLockError};
use std::io::Write;
use std::os::unix::fs::{DirBuilderExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use anyhow::Context;
use liam_log::crypto::{
    FileMaster, KeychainItems, KeychainMaster, MasterKeyProvider, REGISTRY_FILE,
};
use liam_log::private_fs::private_file_options;

use crate::claude_plugin;
use crate::config::{
    Config, EncryptionConfig, MasterKeySource, DEFAULT_CONFIG, DEFAULT_CONFIG_TOML, LIAM_DIR,
};
use crate::event_log::{check_master_key, KEYCHAIN_ACCOUNT, KEYCHAIN_SERVICE};
use crate::health::{probe_health, Health};
use crate::models::{
    resolve_log_dir_with_home, resolve_path_with_home, EmbedderLoader, LOCAL_PROVIDER,
};
use crate::receipt::{self, detect_method, InstallMethod, Receipt};
use crate::service::launchd::{CommandRunner, Launchd, SystemRunner, HOMEBREW_BIN_DIR};
use crate::service::{Plist, ServiceManager};
use crate::upgrade::config_pin::{
    names_embedder_choice, pin_local_provider, with_pin, write_atomically,
};
use crate::upgrade::{InterruptedUpgrade, SystemRecovery, UpgradeFailed};

const KEY_FILE: &str = "liam.key";
/// The model cache when the config does not name one.
const DEFAULT_CACHE_DIR: &str = "~/.liam/models";
/// The provider line the shipped config carries, and what setup writes in its place
/// for a new config that asked for the model.
const DEFAULT_PROVIDER_LINE: &str = "provider  = \"none\"";
const LOCAL_PROVIDER_LINE: &str = "provider  = \"local\"";
pub(crate) const SOCKET_FILE: &str = "liamd.sock";

/// How long setup waits for the daemon to answer after the job is installed.
pub const READY_TIMEOUT: Duration = Duration::from_secs(30);

/// One step of setup, in the order they run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    Folder,
    Config,
    Key,
    ModelFetch,
    Receipt,
    JobInstall,
    ReadyWait,
}

impl std::fmt::Display for Step {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Folder => "folder",
            Self::Config => "config",
            Self::Key => "key",
            Self::ModelFetch => "model download",
            Self::Receipt => "install receipt",
            Self::JobInstall => "launchd job",
            Self::ReadyWait => "daemon start",
        })
    }
}

/// Waits until the daemon answers on its socket.
pub trait Readiness {
    fn wait_ready(&self, socket: &Path, timeout: Duration) -> anyhow::Result<()>;
}

/// Polls the real daemon socket with a health probe until it answers.
pub struct ProbeReadiness;

/// The wait between two probes, and the longest one probe gets.
const PROBE_INTERVAL: Duration = Duration::from_millis(250);
const PROBE_WAIT: Duration = Duration::from_secs(2);

impl Readiness for ProbeReadiness {
    fn wait_ready(&self, socket: &Path, timeout: Duration) -> anyhow::Result<()> {
        // A runtime of its own on its own thread, so this works whether or not
        // the caller is already inside one.
        std::thread::scope(|scope| {
            scope
                .spawn(|| -> anyhow::Result<()> {
                    let runtime = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .context("could not start the readiness runtime")?;
                    runtime.block_on(async {
                        let deadline = tokio::time::Instant::now() + timeout;
                        loop {
                            if let Ok(Health::Ready | Health::AtCapacity) =
                                probe_health(socket, PROBE_WAIT).await
                            {
                                return Ok(());
                            }
                            anyhow::ensure!(
                                tokio::time::Instant::now() < deadline,
                                "no ready answer from {}",
                                socket.display()
                            );
                            tokio::time::sleep(PROBE_INTERVAL).await;
                        }
                    })
                })
                .join()
                .unwrap_or_else(|_| Err(anyhow::anyhow!("the readiness check panicked")))
        })
    }
}

/// How long a real run waits for another setup to finish.
pub const LOCK_WAIT: Duration = Duration::from_secs(60);

const LOCK_FILE: &str = "setup.lock";
/// The gap between two tries at a held lock.
const LOCK_POLL: Duration = Duration::from_millis(20);
/// How many times the lock is retaken when its file was replaced meanwhile.
const LOCK_RETAKES: usize = 5;

/// The exclusive lock on `~/.liam/setup.lock` that keeps two setups, or a
/// setup and an uninstall, from running at once. It is released when dropped.
/// The lock file and the folder are never removed.
#[derive(Debug)]
pub struct SetupLock(
    // Held only so the OS lock lasts until the guard is dropped.
    #[allow(dead_code)] File,
);

impl SetupLock {
    /// Creates `~/.liam` (0700) if missing, then waits up to `wait` for the
    /// lock. Fails with "setup in progress" when the wait runs out.
    pub fn acquire(home: &Path, wait: Duration) -> anyhow::Result<Self> {
        let dir = home.join(LIAM_DIR);
        match std::fs::DirBuilder::new().mode(0o700).create(&dir) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists && dir.is_dir() => {}
            Err(error) => {
                return Err(error).with_context(|| format!("could not create {}", dir.display()))
            }
        }
        let path = dir.join(LOCK_FILE);
        let deadline = Instant::now() + wait;
        for _ in 0..LOCK_RETAKES {
            let file = private_file_options()
                .create(true)
                .truncate(false)
                .write(true)
                .open(&path)
                .with_context(|| format!("could not open {}", path.display()))?;
            lock_before(&file, &path, deadline)?;
            if names_same_file(&file, &path) {
                return Ok(Self(file));
            }
            tracing::debug!("the setup lock file was replaced while waiting, taking it again");
        }
        anyhow::bail!(
            "the setup lock file {} kept being replaced, try again",
            path.display()
        )
    }
}

fn lock_before(file: &File, path: &Path, deadline: Instant) -> anyhow::Result<()> {
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(()),
            Err(TryLockError::WouldBlock) => {
                anyhow::ensure!(
                    Instant::now() < deadline,
                    "setup in progress: another liam setup or uninstall holds {}",
                    path.display()
                );
                std::thread::sleep(LOCK_POLL);
            }
            Err(TryLockError::Error(source)) => {
                return Err(source).with_context(|| format!("could not lock {}", path.display()));
            }
        }
    }
}

/// Whether `path` still names the file `held` is open on. A purge that removed
/// and recreated the file leaves a lock on an inode nobody else will see.
fn names_same_file(held: &File, path: &Path) -> bool {
    match (held.metadata(), std::fs::metadata(path)) {
        (Ok(held), Ok(named)) => held.dev() == named.dev() && held.ino() == named.ino(),
        _ => false,
    }
}

/// Everything setup touches, so a test can replace each of them.
pub struct SetupEnv<'a> {
    pub home: &'a Path,
    /// The canonical path of the running `liam` binary.
    pub exe: &'a Path,
    pub version: &'a str,
    pub service: &'a dyn ServiceManager,
    pub keychain: &'a Arc<dyn KeychainItems>,
    pub loader: &'a dyn EmbedderLoader,
    pub readiness: &'a dyn Readiness,
    /// Says whether the pinned model files are in the given cache directory.
    pub model_cached: &'a dyn Fn(&str) -> bool,
    /// Fails, naming the cargo feature, when this build cannot run the local embedder.
    pub local_available: &'a dyn Fn() -> anyhow::Result<()>,
    /// Runs the `claude` CLI for the plugin step.
    pub claude: &'a dyn CommandRunner,
    /// Finishes an upgrade a crash interrupted, before setup changes anything.
    pub recovery: &'a dyn InterruptedUpgrade,
    pub out: &'a Mutex<dyn Write + Send>,
    /// The longest setup waits for the setup lock.
    pub lock_wait: Duration,
}

/// Whether setup fetches the arctic embedder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelChoice {
    /// Never, and a new config stays model-free.
    Skip,
    /// Only when the config already selects the local embedder.
    IfConfigured,
    /// Always, and a new config selects the local embedder.
    Fetch,
}

#[derive(Debug, Clone)]
pub struct SetupOptions {
    /// Whether the arctic embedder is fetched as a step.
    pub model: ModelChoice,
    /// A person ran `liam setup`, as opposed to an automatic setup.
    pub explicit: bool,
    /// Where a new key goes when the config does not choose.
    pub key_source: MasterKeySource,
    /// A receipt to write instead of detecting the install method.
    pub receipt: Option<(InstallMethod, PathBuf)>,
}

/// What a successful run changed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SetupReport {
    pub created: Vec<Step>,
}

/// A failed run: the step that failed and the steps it then undid, in order.
#[derive(Debug)]
pub struct SetupError {
    pub step: Step,
    pub source: anyhow::Error,
    pub rolled_back: Vec<Step>,
}

impl std::fmt::Display for SetupError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "setup failed at the {:?} step: {:#}",
            self.step, self.source
        )
    }
}

impl std::error::Error for SetupError {}

/// The line printed to stderr before an automatic setup.
pub const NOT_SET_UP_NOTICE: &str = "liam is not set up, running liam setup";

/// The options an automatic setup runs with. No model fetch, no key file
/// fallback and no receipt: nothing here can start `claude` or download.
pub fn automatic_options() -> SetupOptions {
    SetupOptions {
        model: ModelChoice::Skip,
        explicit: false,
        key_source: MasterKeySource::Keychain,
        receipt: None,
    }
}

/// Whether the config path is the default one, so automatic setup applies.
/// A blank `LIAM_CONFIG` counts as unset, as it does when the path resolves.
pub fn uses_default_config(flag: Option<&Path>, env_config: Option<&str>) -> bool {
    flag.is_none() && env_config.is_none_or(str::is_empty)
}

/// The line printed to stderr when automatic setup is skipped because `HOME`
/// is not the current user's home folder.
pub const FOREIGN_HOME_NOTICE: &str = "liam is not set up and HOME is not your home folder, so automatic setup is skipped; run liam setup";

/// Whether `home` and the password database's home are the same folder once
/// symlinks are resolved. A path that cannot be resolved is never the same.
pub fn home_is_real_home(home: &Path, passwd_home: &Path) -> bool {
    match (home.canonicalize(), passwd_home.canonicalize()) {
        (Ok(home), Ok(passwd_home)) => home == passwd_home,
        _ => false,
    }
}

/// The current user's home folder from the password database.
pub fn passwd_home() -> Option<PathBuf> {
    use std::os::unix::ffi::OsStringExt;

    let mut buf = vec![0u8; 4096];
    // SAFETY: an all-zero `passwd` is a valid out-parameter for `getpwuid_r`.
    let mut entry: libc::passwd = unsafe { std::mem::zeroed() };
    let mut found: *mut libc::passwd = std::ptr::null_mut();
    // SAFETY: `entry` and `buf` outlive the call, and `buf.len()` is its size.
    let status = unsafe {
        libc::getpwuid_r(
            libc::getuid(),
            &raw mut entry,
            buf.as_mut_ptr().cast(),
            buf.len(),
            &raw mut found,
        )
    };
    if status != 0 || found.is_null() || entry.pw_dir.is_null() {
        return None;
    }
    // SAFETY: on success `pw_dir` points to a NUL-terminated string inside `buf`.
    let dir = unsafe { std::ffi::CStr::from_ptr(entry.pw_dir) };
    Some(PathBuf::from(std::ffi::OsString::from_vec(
        dir.to_bytes().to_vec(),
    )))
}

/// What the calling command needs before it can run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Need {
    /// The config and key only, so a job the user stopped stays stopped.
    Install,
    /// A loaded job too, because the command talks to the daemon.
    Daemon,
}

/// Runs setup when `~/.liam/liam.toml` is missing, or when `need` is the daemon
/// and the job is not loaded,
/// after printing the notice to `err`. Everything setup prints goes to `err`,
/// never to `env.out`, so a caller whose stdout is a data stream stays clean.
/// Returns `None` when nothing was needed.
pub fn ensure_set_up(
    env: &SetupEnv<'_>,
    need: Need,
    err: &Mutex<dyn Write + Send>,
) -> anyhow::Result<Option<SetupReport>> {
    let config = env.home.join(LIAM_DIR).join(DEFAULT_CONFIG);
    let config_exists = config
        .try_exists()
        .with_context(|| format!("could not check whether {} exists", config.display()))?;
    let ready = config_exists
        && match need {
            Need::Install => true,
            Need::Daemon => env
                .service
                .is_loaded()
                .context("could not ask whether the liam job is loaded")?,
        };
    if ready {
        return Ok(None);
    }
    tracing::info!(config_exists, "automatic setup starting");
    {
        let mut err = err.lock().unwrap_or_else(PoisonError::into_inner);
        let _ = writeln!(err, "{NOT_SET_UP_NOTICE}");
    }
    let quiet = SetupEnv {
        home: env.home,
        exe: env.exe,
        version: env.version,
        service: env.service,
        keychain: env.keychain,
        loader: env.loader,
        readiness: env.readiness,
        model_cached: env.model_cached,
        local_available: env.local_available,
        claude: env.claude,
        recovery: env.recovery,
        out: err,
        lock_wait: env.lock_wait,
    };
    let report = setup(&quiet, &automatic_options())?;
    Ok(Some(report))
}

/// Loads the arctic embedder from the config setup has just written, since the
/// config does not exist when the environment is built.
pub struct SetupLoader {
    pub config_path: PathBuf,
}

impl EmbedderLoader for SetupLoader {
    fn load(&self) -> anyhow::Result<Arc<dyn liam_model::Embedder>> {
        let config = crate::config::Config::load(&self.config_path)?;
        crate::models::ArcticLoader::from_config(&config)?.load()
    }
}

/// The launchd manager for `home`, in the GUI domain of the running user.
pub fn system_launchd(home: &Path) -> anyhow::Result<Launchd<SystemRunner>> {
    // SAFETY: getuid has no preconditions and cannot fail.
    let uid = unsafe { libc::getuid() };
    Ok(Launchd::new(
        SystemRunner,
        format!("gui/{uid}"),
        home.join("Library/LaunchAgents"),
    ))
}

/// Sets liam up on the real machine when it is not, as far as `need` asks. Does nothing when `--config` or `LIAM_CONFIG` names another config, and
/// skips with a notice when `HOME` is not the user's own home folder, so a
/// borrowed `HOME` never reaches the real Keychain or launchd.
/// Every external call has its own timeout, so a stuck `launchctl` or Keychain
/// fails this instead of blocking the caller.
pub fn automatic_setup(
    need: Need,
    flag: Option<&Path>,
    env_config: Option<&str>,
) -> anyhow::Result<()> {
    if !uses_default_config(flag, env_config) {
        return Ok(());
    }
    let home = PathBuf::from(std::env::var_os("HOME").context("HOME is not set")?);
    if !passwd_home().is_some_and(|real| home_is_real_home(&home, &real)) {
        eprintln!("{FOREIGN_HOME_NOTICE}");
        return Ok(());
    }
    let exe = std::env::current_exe()
        .and_then(std::fs::canonicalize)
        .context("could not find the path of this liam binary")?;
    let service = system_launchd(&home)?;
    let loader = SetupLoader {
        config_path: home.join(LIAM_DIR).join(DEFAULT_CONFIG),
    };
    let err = Mutex::new(std::io::stderr());
    let env = SetupEnv {
        home: &home,
        exe: &exe,
        version: env!("CARGO_PKG_VERSION"),
        service: &service,
        keychain: &crate::event_log::system_keychain(),
        loader: &loader,
        readiness: &ProbeReadiness,
        model_cached: &crate::models::arctic_files_cached,
        local_available: &crate::models::ensure_local_available,
        claude: &SystemRunner,
        recovery: &SystemRecovery,
        out: &err,
        lock_wait: LOCK_WAIT,
    };
    ensure_set_up(&env, need, &err)?;
    Ok(())
}

type Undo<'a> = Box<dyn FnOnce() -> anyhow::Result<()> + 'a>;

/// The steps in the order they run. Each checks first and does nothing when
/// its work is already done.
const STEPS: [Step; 7] = [
    Step::Folder,
    Step::Config,
    Step::Key,
    Step::ModelFetch,
    Step::Receipt,
    Step::JobInstall,
    Step::ReadyWait,
];

/// Runs every step. When one fails, the changes this run made are undone in
/// reverse order, except the `~/.liam` folder itself.
pub fn setup(env: &SetupEnv<'_>, options: &SetupOptions) -> Result<SetupReport, SetupError> {
    let mut run = Run {
        env,
        options,
        created: Vec::new(),
        undo: Vec::new(),
        receipt: None,
        lock: None,
    };
    for step in STEPS {
        tracing::info!(?step, "setup step starting");
        let mut performed = run.perform(step);
        if performed.is_ok() && step == Step::Folder {
            // The folder step took the setup lock, which an upgrade also holds.
            performed = run.recover_upgrade();
        }
        if let Err(source) = performed {
            tracing::warn!(?step, error = %format!("{source:#}"), "setup step failed");
            let rolled_back = run.roll_back();
            return Err(SetupError {
                step,
                source,
                rolled_back,
            });
        }
    }
    if options.explicit {
        // Last, and outside the rollback: it only ever warns.
        tracing::info!("setup step: claude plugin");
        claude_plugin::install(env.claude, env.out);
    }
    Ok(SetupReport {
        created: run.created,
    })
}

struct Run<'a> {
    env: &'a SetupEnv<'a>,
    options: &'a SetupOptions,
    created: Vec<Step>,
    undo: Vec<(Step, Undo<'a>)>,
    /// The receipt in force once the receipt step has run.
    receipt: Option<Receipt>,
    /// Held from the folder step to the end of the run.
    lock: Option<SetupLock>,
}

impl<'a> Run<'a> {
    fn liam_dir(&self) -> PathBuf {
        self.env.home.join(LIAM_DIR)
    }

    fn config_path(&self) -> PathBuf {
        self.liam_dir().join(DEFAULT_CONFIG)
    }

    fn record(&mut self, step: Step, undo: Undo<'a>) {
        self.created.push(step);
        self.undo.push((step, undo));
    }

    fn say(&self, line: &str) {
        say(self.env.out, line);
    }

    fn roll_back(&mut self) -> Vec<Step> {
        let mut rolled_back = Vec::new();
        while let Some((step, undo)) = self.undo.pop() {
            match undo() {
                Ok(()) => rolled_back.push(step),
                Err(error) => self.say(&format!(
                    "could not undo the {step} step, remove it by hand: {error:#}"
                )),
            }
        }
        rolled_back
    }

    fn perform(&mut self, step: Step) -> anyhow::Result<()> {
        match step {
            Step::Folder => self.folder(),
            Step::Config => self.config(),
            Step::Key => self.key(),
            Step::ModelFetch => self.model_fetch(),
            Step::Receipt => self.receipt(),
            Step::JobInstall => self.job_install(),
            Step::ReadyWait => self.ready_wait(),
        }
    }

    /// Makes `~/.liam` and takes the setup lock, which the rest of the run
    /// holds. Rollback keeps both.
    fn folder(&mut self) -> anyhow::Result<()> {
        let existed = self.liam_dir().is_dir();
        self.lock = Some(SetupLock::acquire(self.env.home, self.env.lock_wait)?);
        if !existed {
            self.created.push(Step::Folder);
        }
        Ok(())
    }

    /// Most failures only warn: setup's own steps do not depend on them, and
    /// `liam upgrade` retries the recovery. A rollback stops setup, which would
    /// otherwise record the version it ran from over the one that came back.
    fn recover_upgrade(&self) -> anyhow::Result<()> {
        tracing::info!("setup step: recover an interrupted upgrade");
        let Err(error) = self.env.recovery.recover(self.env.home) else {
            return Ok(());
        };
        if error
            .downcast_ref::<UpgradeFailed>()
            .is_some_and(|failed| failed.binaries_changed)
        {
            return Err(error);
        }
        self.say(&format!(
            "could not finish an interrupted upgrade: {error:#}; run liam upgrade"
        ));
        Ok(())
    }

    fn config(&mut self) -> anyhow::Result<()> {
        let path = self.config_path();
        if path.exists() {
            return self.keep_existing_config(&path);
        }
        std::fs::write(&path, self.new_config_text())
            .with_context(|| format!("could not write {}", path.display()))?;
        self.record(Step::Config, Box::new(move || remove_file(&path)));
        Ok(())
    }

    /// An existing config keeps its embedder choice across the change of the
    /// default: a store of arctic vectors pins local, and asking for the model
    /// on a config that names no embedder selects it. The pin stays on a
    /// rollback, because it only says what the store was built with.
    fn keep_existing_config(&mut self, path: &Path) -> anyhow::Result<()> {
        let original = std::fs::read_to_string(path)
            .with_context(|| format!("could not read {}", path.display()))?;
        if self.options.model == ModelChoice::Fetch {
            self.select_local_for_fetch(path, &original)?;
        } else {
            let home = self
                .env
                .home
                .to_str()
                .context("the home path is not UTF-8")?;
            let value = toml::from_str(&original)
                .with_context(|| format!("could not parse {}", path.display()))?;
            let config = Config::from_value(value, home)
                .with_context(|| format!("could not load {}", path.display()))?;
            let database = resolve_path_with_home("database_path", &config.database_path, home)?;
            pin_local_provider(path, Path::new(&database))?;
        }
        Ok(())
    }

    /// Pins local when the config names no embedder; says so when it names one
    /// that is not local, because the model is then fetched but unused.
    fn select_local_for_fetch(&self, path: &Path, text: &str) -> anyhow::Result<()> {
        let value: toml::Value =
            toml::from_str(text).with_context(|| format!("could not parse {}", path.display()))?;
        if !names_embedder_choice(&value) {
            let pinned = with_pin(text);
            if toml::from_str::<toml::Value>(&pinned).is_ok() {
                return write_atomically(path, &pinned);
            }
        }
        let home = self
            .env
            .home
            .to_str()
            .context("the home path is not UTF-8")?;
        let selects_local = Config::from_value(value, home)
            .with_context(|| format!("could not load {}", path.display()))?
            .embedder
            .provider
            == LOCAL_PROVIDER;
        if !selects_local {
            self.say(&format!(
                "The arctic embedder will be fetched, but {} still selects no model: set \
                 provider = \"local\" under [embedder] to use it.",
                path.display()
            ));
        }
        Ok(())
    }

    /// The shipped config, with the local embedder selected when the model was asked for.
    fn new_config_text(&self) -> String {
        if self.options.model == ModelChoice::Fetch {
            DEFAULT_CONFIG_TOML.replacen(DEFAULT_PROVIDER_LINE, LOCAL_PROVIDER_LINE, 1)
        } else {
            DEFAULT_CONFIG_TOML.to_owned()
        }
    }

    fn key(&mut self) -> anyhow::Result<()> {
        let config_path = self.config_path();
        let text = std::fs::read_to_string(&config_path)
            .with_context(|| format!("could not read {}", config_path.display()))?;
        let home = self
            .env
            .home
            .to_str()
            .context("the home path is not UTF-8")?;
        let encryption = encryption_of(&text, &config_path, home)?;
        let configured = encryption.master_key;
        let key_file = key_file_of(&encryption, self.env.home);
        let source = configured.unwrap_or(self.options.key_source);
        let log_dir = self.log_dir(&text, &config_path, home)?;

        if self.key_exists(source, &key_file)? {
            self.adopt_key(source, &key_file, &log_dir, configured.is_some())?;
            if configured.is_none() {
                self.write_config(&config_path, source)?;
                self.record_config_restore(&config_path, text);
            }
        } else {
            let registry = log_dir.join(REGISTRY_FILE);
            anyhow::ensure!(
                !registry.exists(),
                "a log already exists in {} but its key is missing, so no new key is made for it",
                log_dir.display()
            );
            self.create_key(source, &key_file, &registry, &config_path, text, configured)?;
        }
        self.say(&format!(
            "Any process running as your user can read the master key, in the keychain or in {}.",
            key_file.display()
        ));
        Ok(())
    }

    /// Where the daemon keeps the log, and so its key registry, under the
    /// config in `text`.
    fn log_dir(&self, text: &str, config_path: &Path, home: &str) -> anyhow::Result<PathBuf> {
        let mut table: toml::Table = toml::from_str(text)
            .with_context(|| format!("could not parse {}", config_path.display()))?;
        // The key step completes this section, so it may not load as it stands.
        table.remove("encryption");
        let config = Config::from_value(toml::Value::Table(table), home)
            .with_context(|| format!("could not load {}", config_path.display()))?;
        let database = resolve_path_with_home("database_path", &config.database_path, home)?;
        // A relative path is taken from the daemon's working directory.
        let database = self.liam_dir().join(database);
        resolve_log_dir_with_home(&config, &database, home)
    }

    fn key_exists(&self, source: MasterKeySource, key_file: &Path) -> anyhow::Result<bool> {
        Ok(match source {
            MasterKeySource::Keychain => self
                .env
                .keychain
                .read(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT)
                .context("could not read the keychain")?
                .is_some(),
            MasterKeySource::File => key_file.exists(),
        })
    }

    /// Accepts a key this run did not make when it opens the registry in
    /// `log_dir`. Without a store to match, a key is only trusted when the
    /// config already named its source, as an earlier setup leaves it.
    fn adopt_key(
        &self,
        source: MasterKeySource,
        key_file: &Path,
        log_dir: &Path,
        source_configured: bool,
    ) -> anyhow::Result<()> {
        if !log_dir.join(REGISTRY_FILE).is_file() {
            anyhow::ensure!(
                source_configured,
                "a master key already exists in the {} but there is no log to match it against; \
                 run `liam uninstall --purge` to clear it, then run `liam setup` again",
                source.describe()
            );
            return Ok(());
        }
        let master: Arc<dyn MasterKeyProvider> = match source {
            MasterKeySource::Keychain => Arc::new(
                KeychainMaster::open_existing(
                    self.env.keychain,
                    KEYCHAIN_SERVICE,
                    KEYCHAIN_ACCOUNT,
                )
                .context("could not read the master key from the keychain")?,
            ),
            MasterKeySource::File => {
                Arc::new(FileMaster::open(key_file).with_context(|| {
                    format!("could not read the key file {}", key_file.display())
                })?)
            }
        };
        check_master_key(log_dir, master)
    }

    /// Makes a key this run owns, and records the source in the config when it
    /// names none. A keychain failure falls back to a file only for an
    /// explicit `liam setup`, and only when the config did not choose it.
    fn create_key(
        &mut self,
        source: MasterKeySource,
        key_file: &Path,
        registry: &Path,
        config_path: &Path,
        text: String,
        configured: Option<MasterKeySource>,
    ) -> anyhow::Result<()> {
        let (source, remove_key) = match self.make_key(source, key_file) {
            Ok(remove_key) => (source, remove_key),
            Err(error) if source == MasterKeySource::Keychain && configured.is_none() => {
                anyhow::ensure!(
                    self.options.explicit,
                    "{error:#}; setup made no key, run `liam setup` to keep the key in a file instead"
                );
                self.say(&format!(
                    "The keychain could not store the key ({error:#}), falling back to the key file {}.",
                    key_file.display()
                ));
                (
                    MasterKeySource::File,
                    self.make_key(MasterKeySource::File, key_file)?,
                )
            }
            Err(error) => return Err(error),
        };
        let original = configured.is_none().then_some(text);
        if original.is_some() {
            if let Err(error) = self.write_config(config_path, source) {
                if let Err(undo_error) = remove_key() {
                    tracing::warn!(error = %format!("{undo_error:#}"), "could not undo the key");
                }
                return Err(error);
            }
        }
        let config_path = config_path.to_path_buf();
        let registry = registry.to_path_buf();
        let out = self.env.out;
        let location = match source {
            MasterKeySource::Keychain => source.describe().to_owned(),
            MasterKeySource::File => format!("{} {}", source.describe(), key_file.display()),
        };
        self.record(
            Step::Key,
            Box::new(move || {
                // A daemon that started during setup may already have sealed
                // its log under this key; deleting it would lock that log.
                if registry.exists() {
                    say(
                        out,
                        &format!(
                            "keeping the master key in the {location}: the log already uses it"
                        ),
                    );
                    return Ok(());
                }
                if let Some(original) = original {
                    std::fs::write(&config_path, original)
                        .with_context(|| format!("could not restore {}", config_path.display()))?;
                }
                remove_key()
            }),
        );
        Ok(())
    }

    fn make_key(&self, source: MasterKeySource, key_file: &Path) -> anyhow::Result<Undo<'a>> {
        Ok(match source {
            MasterKeySource::Keychain => {
                KeychainMaster::open_or_create(
                    self.env.keychain,
                    KEYCHAIN_SERVICE,
                    KEYCHAIN_ACCOUNT,
                )
                .context("could not store the master key in the keychain")?;
                let items = Arc::clone(self.env.keychain);
                Box::new(move || {
                    items
                        .remove(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT)
                        .context("could not remove the keychain item")
                })
            }
            MasterKeySource::File => {
                FileMaster::generate(key_file).with_context(|| {
                    format!("could not write the key file {}", key_file.display())
                })?;
                let key_file = key_file.to_path_buf();
                Box::new(move || remove_file(&key_file))
            }
        })
    }

    fn write_config(&self, config_path: &Path, source: MasterKeySource) -> anyhow::Result<()> {
        let text = std::fs::read_to_string(config_path)
            .with_context(|| format!("could not read {}", config_path.display()))?;
        std::fs::write(config_path, with_master_key(&text, source))
            .with_context(|| format!("could not write {}", config_path.display()))
    }

    /// Records that the config was rewritten, so a rollback restores
    /// `original`. No key is removed: this run did not make it.
    fn record_config_restore(&mut self, config_path: &Path, original: String) {
        let config_path = config_path.to_path_buf();
        self.record(
            Step::Key,
            Box::new(move || {
                std::fs::write(&config_path, original)
                    .with_context(|| format!("could not restore {}", config_path.display()))
            }),
        );
    }

    fn cache_dir(&self) -> anyhow::Result<String> {
        let path = self.config_path();
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("could not read {}", path.display()))?;
        let table: toml::Table =
            toml::from_str(&text).with_context(|| format!("could not parse {}", path.display()))?;
        let configured = table
            .get("embedder")
            .and_then(|section| section.get("cache_dir"))
            .and_then(toml::Value::as_str)
            .unwrap_or(DEFAULT_CACHE_DIR);
        let home = self
            .env
            .home
            .to_str()
            .context("the home path is not UTF-8")?;
        resolve_path_with_home("embedder.cache_dir", configured, home)
    }

    /// Whether the config on disk selects the local embedder, by provider or profile.
    fn config_selects_local(&self) -> anyhow::Result<bool> {
        let path = self.config_path();
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("could not read {}", path.display()))?;
        let home = self
            .env
            .home
            .to_str()
            .context("the home path is not UTF-8")?;
        let value =
            toml::from_str(&text).with_context(|| format!("could not parse {}", path.display()))?;
        let config = Config::from_value(value, home)
            .with_context(|| format!("could not load {}", path.display()))?;
        Ok(config.embedder.provider == LOCAL_PROVIDER)
    }

    fn model_fetch(&mut self) -> anyhow::Result<()> {
        let wanted = match self.options.model {
            ModelChoice::Skip => false,
            ModelChoice::Fetch => true,
            ModelChoice::IfConfigured => self.config_selects_local()?,
        };
        if !wanted {
            return Ok(());
        }
        (self.env.local_available)()?;
        if (self.env.model_cached)(&self.cache_dir()?) {
            self.say("The arctic embedder is already cached.");
            return Ok(());
        }
        self.say("Fetching the arctic embedder. This can take a few minutes.");
        self.env
            .loader
            .load()
            .context("could not fetch the arctic embedder")?;
        self.say("The arctic embedder is ready.");
        Ok(())
    }

    fn receipt(&mut self) -> anyhow::Result<()> {
        let home = self.env.home;
        let existing = receipt::read(home)?.receipt;
        let wanted = match &self.options.receipt {
            Some((method, bin_dir)) => Some(Receipt {
                method: *method,
                bin_dir: bin_dir.clone(),
                version: self.env.version.to_owned(),
            }),
            None => (detect_method(self.env.exe, existing.as_ref())
                == Some(InstallMethod::Homebrew))
            .then(|| Receipt {
                method: InstallMethod::Homebrew,
                bin_dir: PathBuf::from(HOMEBREW_BIN_DIR),
                version: self.env.version.to_owned(),
            }),
        };
        let Some(wanted) = wanted.filter(|wanted| Some(wanted) != existing.as_ref()) else {
            self.receipt = existing;
            return Ok(());
        };
        let path = receipt::receipt_path(home);
        let previous = std::fs::read(&path).ok();
        receipt::write(home, &wanted)?;
        self.receipt = Some(wanted);
        self.record(
            Step::Receipt,
            Box::new(move || match previous {
                Some(bytes) => std::fs::write(&path, bytes)
                    .with_context(|| format!("could not restore {}", path.display())),
                None => remove_file(&path),
            }),
        );
        Ok(())
    }

    /// An explicit run reinstalls a loaded job, so a daemon still running an
    /// older binary is replaced.
    fn job_install(&mut self) -> anyhow::Result<()> {
        let loaded = self.env.service.is_loaded()?;
        if loaded && !self.options.explicit {
            return Ok(());
        }
        let plist = match &self.receipt {
            Some(receipt) if receipt.method == InstallMethod::Homebrew => {
                Plist::homebrew(self.env.home)
            }
            Some(receipt) => Plist::for_home(self.env.home, &receipt.bin_dir),
            None => Plist::for_home(self.env.home, self.env.exe.parent().unwrap_or(self.env.exe)),
        };
        self.env.service.install(&plist)?;
        if loaded {
            // The job was there before this run, so a rollback keeps it.
            tracing::info!("setup step: restarted the loaded job");
            self.say("Restarted liamd.");
            return Ok(());
        }
        let service = self.env.service;
        self.record(Step::JobInstall, Box::new(move || service.remove()));
        Ok(())
    }

    fn ready_wait(&mut self) -> anyhow::Result<()> {
        let socket = self.liam_dir().join(SOCKET_FILE);
        self.env
            .readiness
            .wait_ready(&socket, READY_TIMEOUT)
            .with_context(|| {
                format!(
                    "the daemon did not answer within {} seconds",
                    READY_TIMEOUT.as_secs()
                )
            })
    }
}

fn say(out: &Mutex<dyn Write + Send>, line: &str) {
    let mut out = out.lock().unwrap_or_else(PoisonError::into_inner);
    if writeln!(out, "{line}").is_err() {
        tracing::debug!("setup output could not be written");
    }
}

fn remove_file(path: &Path) -> anyhow::Result<()> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error).with_context(|| format!("could not remove {}", path.display())),
    }
}

/// The `[encryption]` section of `text`, with `key_file` expanded.
pub(crate) fn encryption_of(
    text: &str,
    path: &Path,
    home: &str,
) -> anyhow::Result<EncryptionConfig> {
    let mut table: toml::Table =
        toml::from_str(text).with_context(|| format!("could not parse {}", path.display()))?;
    let section = table
        .remove("encryption")
        .unwrap_or_else(|| toml::Value::Table(toml::Table::new()));
    let mut encryption: EncryptionConfig = section
        .try_into()
        .with_context(|| format!("the [encryption] section of {} is invalid", path.display()))?;
    if let Some(key_file) = encryption.key_file.as_deref() {
        encryption.key_file = Some(resolve_path_with_home(
            "encryption.key_file",
            key_file,
            home,
        )?);
    }
    Ok(encryption)
}

pub(crate) fn key_file_of(encryption: &EncryptionConfig, home: &Path) -> PathBuf {
    match encryption.key_file.as_deref() {
        Some(configured) => PathBuf::from(configured),
        None => home.join(LIAM_DIR).join(KEY_FILE),
    }
}

/// `text` with `master_key` set under `[encryption]`, and the default key file
/// named when the source is a file and the section names none. Everything
/// else in it stays as written.
fn with_master_key(text: &str, source: MasterKeySource) -> String {
    let lines = match source {
        MasterKeySource::Keychain => "master_key = \"keychain\"\n".to_owned(),
        MasterKeySource::File if names_key_file(text) => "master_key = \"file\"\n".to_owned(),
        MasterKeySource::File => {
            format!("master_key = \"file\"\nkey_file = \"~/{LIAM_DIR}/{KEY_FILE}\"\n")
        }
    };
    let mut out = String::with_capacity(text.len() + lines.len() + 16);
    let mut placed = false;
    for line in text.split_inclusive('\n') {
        out.push_str(line);
        if !placed && line.trim_end() == "[encryption]" {
            out.push_str(&lines);
            placed = true;
        }
    }
    if !placed {
        if !out.is_empty() && !out.ends_with('\n') {
            out.push('\n');
        }
        out.push_str("[encryption]\n");
        out.push_str(&lines);
    }
    out
}

fn names_key_file(text: &str) -> bool {
    toml::from_str::<toml::Table>(text)
        .ok()
        .and_then(|table| table.get("encryption")?.get("key_file").cloned())
        .is_some()
}

#[cfg(test)]
mod tests;
