// SPDX-License-Identifier: Apache-2.0
//! `liam`: the command line tool a person runs.
//!
//! Split from `liamd` because the two serve different moments. `liamd` is
//! started by launchd or by an MCP client and speaks nothing but JSON-RPC on
//! its stdio, which is why it logs to stderr and never prints. `liam` is
//! typed at a prompt and writes for a human on stdout.
//!
//! Folding them into one binary would force a bad choice: either the daemon
//! grows human-readable output that corrupts the MCP stream an client is
//! parsing, or the CLI stays mute through a multi-gigabyte download that
//! looks indistinguishable from a hang.
//!
//! Both binaries come from the same crate so they cannot disagree about
//! config or model paths. See `lib.rs` for why that matters.

use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::Context;
use async_trait::async_trait;
use clap::{Args, Parser, Subcommand, ValueEnum};
use liam_log::crypto::KeychainItems;
use liam_log::wal::{WalConfig, MANIFEST_NAME, PARQUET_EXTENSION, SEGMENT_EXTENSION};
use liam_log::LogWriter;
use liam_store::{
    ContentEmbedder, DefaultGraph, EmbedError, Error as StoreError, GraphConfig, MismatchSource,
    RebuildMode, RebuildReport, RebuildVectors, SharedLog,
};

use liam_daemon::config::{resolve_config_source, Config, MasterKeySource};
use liam_daemon::consolidation::manifest::RunOutcome;
use liam_daemon::consolidation::offline::{print_status, run_offline};
use liam_daemon::doctor::{self, DaemonCheck};
use liam_daemon::embedder_fingerprint::{self, EmbedderFingerprint};
use liam_daemon::event_log;
use liam_daemon::models::{self, StoreEmbedder};
use liam_daemon::receipt::InstallMethod;
use liam_daemon::retrieval_eval::{
    run_embedder_bench, run_retrieval_eval, BenchReport, EvalReport,
};
use liam_daemon::service::launchd::SystemRunner;
use liam_daemon::setup::{
    self, ModelChoice, ProbeReadiness, SetupEnv, SetupOptions, SetupReport, LOCK_WAIT,
};
use liam_daemon::state_dir;
use liam_daemon::storelock::StoreLock;
use liam_daemon::telemetry;
use liam_daemon::uninstall::{self, UninstallEnv, UninstallOptions};
use liam_daemon::upgrade::{self, SystemRecovery, UpgradeOptions};

#[derive(Debug, Parser)]
#[command(
    name = "liam",
    version,
    about = "LIAM command line tool: prepares and inspects local memory state.",
    long_about = None,
    subcommand_required = true,
    arg_required_else_help = true
)]
struct Cli {
    /// Path to liam.toml. Overrides the LIAM_CONFIG environment variable.
    #[arg(long, value_name = "PATH", global = true)]
    config: Option<PathBuf>,

    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Clone, PartialEq, Eq, Subcommand)]
enum Command {
    /// Rebuild a store's nodes and edges from its event log, then check the
    /// result against the log row by row. Refuses while a daemon holds the
    /// store.
    Rebuild(RebuildArgs),
    /// Measure how well the local embedder retrieves, on a fixed synthetic
    /// question set.
    Eval(EvalArgs),
    /// Run the consolidation job once over a store no daemon holds: snapshot,
    /// merge near-duplicates, maintain, then commit or roll back. An unfinished
    /// run is resumed. Resynthesis is left to the daemon's scheduled runs.
    Consolidate(ConsolidateArgs),
    /// Print the on-disk size of the database, the log's WAL segments, its
    /// compacted segments and the archive. Works while a daemon runs.
    Stats(StatsArgs),
    /// Manage the master key that encrypts the log.
    Key(KeyArgs),
    /// Upgrade liam to the latest release: download, verify, swap the
    /// binaries, migrate the store and restart the job. Rolls back if a step
    /// fails.
    Upgrade(UpgradeArgs),
    /// Check that the config loads, the store opens, the key is reachable, the
    /// log decrypts and the daemon answers.
    Doctor,
    /// Make liam ready to use: create ~/.liam, the config and the master key,
    /// fetch the embedding model, and install and start the launchd job. Safe
    /// to rerun, and undoes what it created if a step fails.
    Setup(SetupArgs),
    /// Remove the launchd job, the liam binaries the install receipt names and
    /// what liam generated under ~/.liam. Keeps your data and key unless you
    /// purge them. Safe to rerun.
    Uninstall(UninstallArgs),
}

#[derive(Debug, Clone, PartialEq, Eq, Args)]
struct UninstallArgs {
    /// Also delete your data, the encryption key and ~/.liam, without asking.
    /// This cannot be undone.
    #[arg(long)]
    purge: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Args)]
struct UpgradeArgs {
    /// Do not ask before downloading the new release.
    #[arg(long)]
    yes: bool,

    /// Forget a failed upgrade that you have resolved, so `liam doctor` stops
    /// reporting it. Upgrades nothing and deletes no saved copy.
    #[arg(long, conflicts_with = "yes")]
    clear_failure: bool,

    /// Only open the store so it applies this release's schema changes. Run by
    /// `liam upgrade` on the new binary.
    #[arg(long, hide = true)]
    migrate_only: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Args)]
struct SetupArgs {
    /// Skip the embedding model download.
    #[arg(long, conflicts_with = "with_model")]
    no_model: bool,

    /// Download the embedding model and make a new config use it.
    #[arg(long)]
    with_model: bool,

    /// Record how liam was installed instead of detecting it. Used by install.sh.
    #[arg(long, value_enum, requires = "bin_dir")]
    receipt: Option<ReceiptKind>,

    /// The folder the liam binaries were installed to, for `--receipt`.
    #[arg(long, value_name = "DIR", requires = "receipt")]
    bin_dir: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ReceiptKind {
    Script,
}

#[derive(Debug, Clone, PartialEq, Eq, Args)]
struct KeyArgs {
    #[command(subcommand)]
    command: KeyCommand,
}

#[derive(Debug, Clone, PartialEq, Eq, Subcommand)]
enum KeyCommand {
    /// Write a recovery copy of the master key to a new file, readable by its
    /// owner only. Without the key the encrypted log cannot be read, so keep
    /// the copy somewhere safe and apart from the store. Refuses to replace an
    /// existing file and never makes a key.
    Export(KeyExportArgs),
    /// Move the master key between the key file and the login keychain, point
    /// liam.toml at the new place, then remove the old copy. Stop liamd first.
    Move(KeyMoveArgs),
}

#[derive(Debug, Clone, PartialEq, Eq, Args)]
struct KeyMoveArgs {
    /// Where the key should live.
    #[arg(long, value_enum)]
    to: KeyHome,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum KeyHome {
    /// The key file named by `key_file`, else the default one.
    File,
    /// The login keychain.
    Keychain,
}

#[derive(Debug, Clone, PartialEq, Eq, Args)]
struct KeyExportArgs {
    /// The file to write. It must not exist.
    #[arg(value_name = "PATH")]
    path: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq, Args)]
struct StatsArgs {
    /// The database. Defaults to `database_path` from the config.
    #[arg(long, value_name = "PATH")]
    database: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Eq, Args)]
struct ConsolidateArgs {
    /// The database. Defaults to `database_path` from the config.
    #[arg(long, value_name = "PATH", global = true)]
    database: Option<PathBuf>,

    #[command(subcommand)]
    command: Option<ConsolidateCommand>,
}

#[derive(Debug, Clone, PartialEq, Eq, Subcommand)]
enum ConsolidateCommand {
    /// Show the last run recorded for the database. Works while a daemon runs.
    Status,
}

#[derive(Debug, Clone, PartialEq, Eq, Args)]
struct EvalArgs {
    #[command(subcommand)]
    command: EvalCommand,
}

#[derive(Debug, Clone, PartialEq, Eq, Subcommand)]
enum EvalCommand {
    /// Score retrieval quality, embedder latency and throughput. Downloads
    /// the model on first use.
    Retrieval(RetrievalArgs),
    /// Score the embedder alone on the larger embedder benchmark: retrieval
    /// quality, load time, query latency and batch throughput. Downloads the
    /// model on first use.
    Embedder(RetrievalArgs),
}

#[derive(Debug, Clone, PartialEq, Eq, Args)]
struct RetrievalArgs {
    /// Run at this output width instead of `embedding_dims` from the config.
    /// The model can run narrower than its own width of 768, not wider.
    #[arg(long, value_name = "N")]
    dims: Option<usize>,

    /// Print the report as JSON instead of text. Latencies are milliseconds.
    #[arg(long)]
    json: bool,

    /// Write the fact vectors then the question vectors to this file as JSON,
    /// so two runs can be compared. Overwrites an existing file. Only
    /// `eval embedder` accepts it.
    #[arg(long, value_name = "PATH")]
    vectors_out: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Eq, Args)]
struct RebuildArgs {
    /// The database to rebuild. Defaults to `database_path` from the config,
    /// the one `liamd` opens. It is created when it does not exist.
    #[arg(long, value_name = "PATH")]
    database: Option<PathBuf>,

    /// The event log directory. Defaults to `[log] dir` from the config, else
    /// `<database stem>.log` beside the database.
    #[arg(long, value_name = "DIR")]
    log_dir: Option<PathBuf>,

    /// Rebuild even when the database holds rows the log does not record, such
    /// as rows written before the log existed. Those rows are deleted.
    #[arg(long)]
    force: bool,
}

/// Whether `command` loads the config before it runs.
fn needs_config(command: &Command) -> bool {
    !matches!(
        command,
        Command::Upgrade(_) | Command::Doctor | Command::Setup(_) | Command::Uninstall(_)
    )
}

/// Whether `command` runs automatic setup first when liam is not set up.
fn needs_automatic_setup(command: &Command) -> bool {
    matches!(
        command,
        Command::Stats(_) | Command::Rebuild(_) | Command::Consolidate(_) | Command::Key(_)
    )
}

fn main() -> anyhow::Result<()> {
    // Before any thread starts: the mask is process-wide, and it keeps what
    // `rebuild` and `setup` create owner-only from the first byte.
    liam_log::private_fs::restrict_umask();
    let cli = Cli::parse();
    let config_path = resolve_config_source(
        cli.config.as_deref(),
        std::env::var("LIAM_CONFIG").ok().as_deref(),
        &std::env::var("HOME").unwrap_or_default(),
    );
    // Without a subscriber the store's own warnings, such as why a node could
    // not be embedded, are dropped.
    telemetry::init("warn");
    // These read the config themselves, or make it: an old config that no
    // longer loads is what upgrade and doctor exist to fix or report.
    if !needs_config(&cli.command) {
        return match &cli.command {
            Command::Upgrade(args) => upgrade(args, &config_path),
            Command::Doctor => doctor(&config_path),
            Command::Setup(args) => setup(args, &config_path),
            Command::Uninstall(args) => uninstall(args),
            _ => unreachable!("needs_config named every other command"),
        };
    }
    // Before the config loads, since setup is what creates a missing one.
    if needs_automatic_setup(&cli.command) {
        setup::automatic_setup(
            setup::Need::Install,
            cli.config.as_deref(),
            std::env::var("LIAM_CONFIG").ok().as_deref(),
        )?;
    }
    let config = Config::load(&config_path)?;

    match cli.command {
        Command::Rebuild(args) => {
            let runtime = tokio::runtime::Runtime::new()?;
            let code = runtime.block_on(rebuild(
                &args,
                &config,
                &config_path,
                store_embedder,
                &mut std::io::stdout(),
                &mut std::io::stderr(),
            ));
            if code != 0 {
                std::process::exit(code);
            }
            Ok(())
        }
        Command::Consolidate(args) => {
            let code = consolidate(&args, &config, &config_path);
            if code != 0 {
                std::process::exit(code);
            }
            Ok(())
        }
        Command::Stats(args) => stats(&args, &config, &mut std::io::stdout()),
        Command::Key(KeyArgs {
            command: KeyCommand::Export(args),
        }) => key_export(
            &args,
            &config,
            &event_log::system_keychain(),
            &mut std::io::stdout(),
        ),
        Command::Key(KeyArgs {
            command: KeyCommand::Move(args),
        }) => key_move(
            &args,
            &config,
            &config_path,
            &event_log::system_keychain(),
            &mut std::io::stdout(),
        ),
        Command::Upgrade(_) | Command::Doctor | Command::Setup(_) | Command::Uninstall(_) => {
            unreachable!("handled before the config loads")
        }
        Command::Eval(EvalArgs {
            command: EvalCommand::Retrieval(args),
        }) => {
            anyhow::ensure!(
                args.vectors_out.is_none(),
                "--vectors-out is only supported by `liam eval embedder`"
            );
            tracing::debug!("eval retrieval: starting");
            let config = eval_config_for(&args, &config);
            let runtime = tokio::runtime::Runtime::new()?;
            let report = runtime.block_on(run_retrieval_eval(&config))?;
            print!("{}", render_eval_report(&report, args.json)?);
            Ok(())
        }
        Command::Eval(EvalArgs {
            command: EvalCommand::Embedder(args),
        }) => {
            tracing::debug!("eval embedder: starting");
            let config = eval_config_for(&args, &config);
            let runtime = tokio::runtime::Runtime::new()?;
            let report = runtime.block_on(run_embedder_bench(&config))?;
            if let Some(path) = &args.vectors_out {
                let json = serde_json::to_vec(&report.vectors).context("serializing vectors")?;
                std::fs::write(path, json)
                    .with_context(|| format!("writing {}", path.display()))?;
            }
            print!("{}", render_bench_report(&report, args.json)?);
            Ok(())
        }
    }
}

/// Runs `liam upgrade` against the real home, Keychain and launchd.
fn upgrade(args: &UpgradeArgs, config_path: &Path) -> anyhow::Result<()> {
    if args.migrate_only {
        return upgrade::migrate_store(config_path);
    }
    let home = PathBuf::from(std::env::var_os("HOME").context("HOME is not set")?);
    if args.clear_failure {
        println!("{}", upgrade::clear_failure(&home)?);
        return Ok(());
    }
    upgrade::run_upgrade(&home, config_path, UpgradeOptions { yes: args.yes }).map(|_| ())
}

/// The setup options a `liam setup` invocation asks for. A person ran it, so
/// a Keychain failure may fall back to the key file.
/// launchd expands nothing, so a relative `--bin-dir` is refused.
fn setup_options(args: &SetupArgs) -> anyhow::Result<SetupOptions> {
    if let Some(dir) = &args.bin_dir {
        anyhow::ensure!(
            dir.is_absolute(),
            "--bin-dir must be an absolute path, got {}",
            dir.display()
        );
    }
    Ok(SetupOptions {
        model: match (args.no_model, args.with_model) {
            (true, _) => ModelChoice::Skip,
            (false, true) => ModelChoice::Fetch,
            (false, false) => ModelChoice::IfConfigured,
        },
        explicit: true,
        key_source: MasterKeySource::Keychain,
        receipt: match (&args.receipt, &args.bin_dir) {
            (Some(ReceiptKind::Script), Some(dir)) => Some((InstallMethod::Script, dir.clone())),
            _ => None,
        },
    })
}

/// Setup manages `~/.liam/liam.toml` only, so a config named elsewhere is refused.
fn ensure_default_config(config_path: &Path, home: &Path) -> anyhow::Result<()> {
    let default = resolve_config_source(None, None, &home.to_string_lossy());
    anyhow::ensure!(
        config_path == default,
        "liam setup only manages {}, but the config is {}; drop --config and LIAM_CONFIG",
        default.display(),
        config_path.display()
    );
    Ok(())
}

/// Runs `liam setup` against the real home, Keychain and launchd.
fn setup(args: &SetupArgs, config_path: &Path) -> anyhow::Result<()> {
    let home = PathBuf::from(std::env::var_os("HOME").context("HOME is not set")?);
    ensure_default_config(config_path, &home)?;
    let exe = std::env::current_exe()
        .and_then(std::fs::canonicalize)
        .context("could not find the path of this liam binary")?;
    let service = setup::system_launchd(&home)?;
    let loader = setup::SetupLoader {
        config_path: config_path.to_path_buf(),
    };
    let out = Mutex::new(std::io::stdout());
    let env = SetupEnv {
        home: &home,
        exe: &exe,
        version: env!("CARGO_PKG_VERSION"),
        service: &service,
        keychain: &event_log::system_keychain(),
        loader: &loader,
        readiness: &ProbeReadiness,
        model_cached: &models::arctic_files_cached,
        local_available: &models::ensure_local_available,
        claude: &SystemRunner,
        recovery: &SystemRecovery,
        out: &out,
        lock_wait: LOCK_WAIT,
    };
    match setup::setup(&env, &setup_options(args)?) {
        Ok(report) => {
            println!("{}", setup_summary(&report));
            Ok(())
        }
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(1);
        }
    }
}

/// Runs `liam uninstall` against the real home, Keychain and launchd.
fn uninstall(args: &UninstallArgs) -> anyhow::Result<()> {
    let home = PathBuf::from(std::env::var_os("HOME").context("HOME is not set")?);
    uninstall::ensure_real_home(&home, setup::passwd_home().as_deref())?;
    let service = setup::system_launchd(&home)?;
    let input = Mutex::new(std::io::BufReader::new(std::io::stdin()));
    let out = Mutex::new(std::io::stdout());
    let env = UninstallEnv {
        home: &home,
        service: &service,
        keychain: &event_log::system_keychain(),
        stdin_is_terminal: std::io::stdin().is_terminal(),
        input: &input,
        out: &out,
        claude: &SystemRunner,
        lock_wait: LOCK_WAIT,
    };
    uninstall::uninstall(&env, UninstallOptions { purge: args.purge })
}

/// One line saying what setup created, or that nothing was left to do.
fn setup_summary(report: &SetupReport) -> String {
    if report.created.is_empty() {
        return "liam is already set up".to_owned();
    }
    let steps: Vec<String> = report.created.iter().map(ToString::to_string).collect();
    format!("liam is set up; created: {}", steps.join(", "))
}

/// Runs `liam doctor`. Exits non zero when a check fails.
fn doctor(config_path: &Path) -> anyhow::Result<()> {
    let runtime = tokio::runtime::Runtime::new()?;
    let mut report = runtime.block_on(doctor::run(
        config_path,
        &event_log::system_keychain(),
        DaemonCheck::Probe,
    ));
    if let Some(home) = std::env::var_os("HOME") {
        report.check_upgrade(Path::new(&home));
    }
    print!("{}", report.render());
    if !report.passed() {
        std::process::exit(1);
    }
    Ok(())
}

/// Runs `liam key export`: writes the recovery copy and says where it is and
/// that the key is the only way back into the log.
fn key_export(
    args: &KeyExportArgs,
    config: &Config,
    keychain: &Arc<dyn KeychainItems>,
    out: &mut dyn Write,
) -> anyhow::Result<()> {
    let dest = expand_home("path", &args.path)?;
    tracing::debug!("key export: writing the recovery copy");
    event_log::export_master_key(&config.encryption, keychain, &dest)?;
    writeln!(out, "wrote the recovery key to {}", dest.display())?;
    writeln!(
        out,
        "keep it safe and apart from the store: without it the encrypted log cannot be read"
    )?;
    Ok(())
}

/// Runs `liam key move`: moves the master key and says where it now lives.
fn key_move(
    args: &KeyMoveArgs,
    config: &Config,
    config_path: &Path,
    keychain: &Arc<dyn KeychainItems>,
    out: &mut dyn Write,
) -> anyhow::Result<()> {
    let database = models::resolve_config_path("database_path", &config.database_path)?;
    let log_dir = models::resolve_log_dir(config, &database)?;
    let target = match args.to {
        KeyHome::File => {
            event_log::MoveTarget::File(event_log::key_file_target(&config.encryption)?)
        }
        KeyHome::Keychain => event_log::MoveTarget::Keychain,
    };
    let store = event_log::KeyMoveStore {
        config_path,
        database: &database,
        log_dir: &log_dir,
    };
    tracing::debug!("key move: moving the master key");
    event_log::move_master_key(&store, &config.encryption, keychain, &target)?;
    match &target {
        event_log::MoveTarget::File(path) => {
            writeln!(out, "the master key now lives in {}", path.display())?
        }
        event_log::MoveTarget::Keychain => {
            writeln!(out, "the master key now lives in the keychain")?
        }
    }
    Ok(())
}

const SQLITE_WAL_SUFFIX: &str = "-wal";
const SQLITE_SHM_SUFFIX: &str = "-shm";

/// Writes the sizes `liam stats` reports. `wal` is the SQLite write-ahead log
/// and `log` holds the event log segments and parquet files. A missing file or
/// directory counts as zero bytes.
fn stats(args: &StatsArgs, config: &Config, out: &mut dyn Write) -> anyhow::Result<()> {
    let database = match &args.database {
        Some(path) => expand_home("--database", path)?,
        None => models::resolve_config_path("database_path", &config.database_path)?,
    };
    let log_dir = models::resolve_log_dir(config, &database)?;
    let database_bytes =
        file_bytes(&database)? + file_bytes(&sidecar(&database, SQLITE_SHM_SUFFIX))?;
    let wal_bytes = file_bytes(&sidecar(&database, SQLITE_WAL_SUFFIX))?;
    let log_bytes = directory_bytes(&log_dir, is_log_file)?;
    let archive_bytes = directory_bytes(
        &models::resolve_archive_dir(&config.archive.dir, &database),
        |_| true,
    )?;
    writeln!(out, "db: {database_bytes} bytes")?;
    writeln!(out, "wal: {wal_bytes} bytes")?;
    writeln!(out, "log: {log_bytes} bytes")?;
    writeln!(out, "archive: {archive_bytes} bytes")?;
    Ok(())
}

fn is_log_file(path: &Path) -> bool {
    let extension = path.extension();
    [SEGMENT_EXTENSION, PARQUET_EXTENSION]
        .iter()
        .any(|wanted| extension == Some(std::ffi::OsStr::new(wanted)))
}

fn sidecar(database: &Path, suffix: &str) -> PathBuf {
    let mut name = database.as_os_str().to_owned();
    name.push(suffix);
    PathBuf::from(name)
}

/// The size of `path` when it is a regular file. A missing file, or one removed
/// by a concurrent sweep, counts as zero bytes.
fn file_bytes(path: &Path) -> anyhow::Result<u64> {
    match std::fs::metadata(path) {
        Ok(metadata) if metadata.is_file() => Ok(metadata.len()),
        Ok(_) => Ok(0),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(0),
        Err(error) => Err(error).with_context(|| format!("reading {}", path.display())),
    }
}

/// The total size of the regular files directly in `dir` that `keep` accepts.
/// A missing directory is empty. Entries that `keep` rejects are not stat'd.
fn directory_bytes(dir: &Path, keep: impl Fn(&Path) -> bool) -> anyhow::Result<u64> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(error) => return Err(error).with_context(|| format!("reading {}", dir.display())),
    };
    let mut total = 0;
    for entry in entries {
        let path = entry
            .with_context(|| format!("reading {}", dir.display()))?
            .path();
        if keep(&path) {
            total += file_bytes(&path)?;
        }
    }
    Ok(total)
}

/// Exit code of a run that was rolled back: the store is as it was.
const EXIT_ROLLED_BACK: i32 = 1;
/// Exit code of a run whose restore failed: the store needs inspection. Apart
/// from the plain failure code so a script can page someone for this one.
const EXIT_RESTORE_FAILED: i32 = 2;

/// Runs `liam consolidate`. Returns the process exit code: zero for a committed
/// run or a status, `EXIT_ROLLED_BACK` for a rollback, `EXIT_RESTORE_FAILED`
/// for a failed restore, and 1 for any other failure.
fn consolidate(args: &ConsolidateArgs, config: &Config, config_path: &Path) -> i32 {
    match try_consolidate(args, config, config_path) {
        Ok(outcome) => consolidate_exit_code(outcome),
        Err(error) => {
            eprintln!("liam consolidate: {error:#}");
            1
        }
    }
}

fn try_consolidate(
    args: &ConsolidateArgs,
    config: &Config,
    config_path: &Path,
) -> anyhow::Result<Option<RunOutcome>> {
    let database = match &args.database {
        Some(path) => expand_home("--database", path)?,
        None => models::resolve_config_path("database_path", &config.database_path)?,
    };
    if let Some(ConsolidateCommand::Status) = args.command {
        print_status(&database, &mut std::io::stdout())?;
        return Ok(None);
    }
    models::ensure_provider_available(config)?;
    let embedder = models::build_embedder(config)?;
    let runtime = tokio::runtime::Runtime::new()?;
    let outcome = runtime.block_on(run_offline(
        config,
        config_path,
        &database,
        embedder,
        &mut std::io::stdout(),
    ));
    state_dir::secure_state_files_for(config, &database, None);
    Ok(Some(outcome?))
}

fn consolidate_exit_code(outcome: Option<RunOutcome>) -> i32 {
    match outcome {
        None | Some(RunOutcome::Committed) => 0,
        Some(RunOutcome::RolledBack) => EXIT_ROLLED_BACK,
        Some(RunOutcome::RestoreFailed) => EXIT_RESTORE_FAILED,
    }
}

/// `config` with the output width the eval run asked for.
fn eval_config_for(args: &RetrievalArgs, config: &Config) -> Config {
    let mut config = config.clone();
    if let Some(dims) = args.dims {
        config.embedding_dims = dims;
    }
    config
}

/// The embedder benchmark as `liam eval embedder` prints it: text or pretty JSON.
fn render_bench_report(report: &BenchReport, json: bool) -> anyhow::Result<String> {
    if !json {
        return Ok(report.render());
    }
    let mut text = serde_json::to_string_pretty(report).context("serializing the report")?;
    text.push('\n');
    Ok(text)
}

/// The report as `liam eval retrieval` prints it: the harness's text table, or
/// its serde shape as pretty JSON.
fn render_eval_report(report: &EvalReport, json: bool) -> anyhow::Result<String> {
    if !json {
        return Ok(report.render());
    }
    let mut text = serde_json::to_string_pretty(report).context("serializing the report")?;
    text.push('\n');
    Ok(text)
}

/// The segment sizes of the log a rebuild opens. A rebuild appends only the
/// voids of events it refuses, so these thresholds are rarely reached.
const REBUILD_WAL: WalConfig = WalConfig {
    segment_max_bytes: 64 << 20,
    rotate_interval_secs: 3600,
};

/// A sweep is tombstoned only when the store has a log attached; any other
/// sweep is invisible to a rebuild.
fn gc_warning(database: &Path) -> String {
    format!(
        "warning: the database {} already holds rows, and a rebuild replaces them with \
         what the log records. A GC sweep made while no log was attached is not in the log, so the \
         rebuild can bring back rows that sweep removed. Copy the database file first if you may \
         need its current rows.",
        database.display()
    )
}

/// The database `liam rebuild` works on: `--database`, else the one the config
/// names, resolved the way `liamd` resolves it.
fn rebuild_database(args: &RebuildArgs, config: &Config) -> anyhow::Result<PathBuf> {
    match &args.database {
        Some(path) => expand_home("--database", path),
        None => models::resolve_config_path("database_path", &config.database_path),
    }
}

/// The log `liam rebuild` reads: `--log-dir`, else the one the config names.
fn rebuild_log_dir(
    args: &RebuildArgs,
    config: &Config,
    database: &Path,
) -> anyhow::Result<PathBuf> {
    match &args.log_dir {
        Some(dir) => expand_home("--log-dir", dir),
        None => models::resolve_log_dir(config, database),
    }
}

/// Expands `~` in a path flag the way the daemon does for its configured paths.
fn expand_home(flag: &str, path: &Path) -> anyhow::Result<PathBuf> {
    let text = path
        .to_str()
        .with_context(|| format!("{flag} is not valid UTF-8"))?;
    models::resolve_config_path(flag, text)
}

fn store_embedder(config: &Config) -> anyhow::Result<Arc<dyn ContentEmbedder>> {
    Ok(Arc::new(StoreEmbedder(models::build_embedder(config)?)))
}

/// Runs `liam rebuild`: the report goes to `out`, a refusal or a failure to
/// `err`. Returns the process exit code, non zero on any failure.
/// `embedder_for` builds the embedder once the store lock is held.
async fn rebuild(
    args: &RebuildArgs,
    config: &Config,
    config_path: &Path,
    embedder_for: impl FnOnce(&Config) -> anyhow::Result<Arc<dyn ContentEmbedder>>,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> i32 {
    let result = try_rebuild(args, config, config_path, embedder_for, out, err).await;
    // The store has created or rewritten its files by now, whatever the outcome.
    if let Ok(database) = rebuild_database(args, config) {
        let log_dir = rebuild_log_dir(args, config, &database).ok();
        state_dir::secure_state_files_for(config, &database, log_dir.as_deref());
    }
    match result {
        Ok(()) => 0,
        Err(error) => {
            let _ = writeln!(err, "liam rebuild: {error:#}");
            1
        }
    }
}

/// The steps in order: every check that needs no change comes first, the store
/// lock is ours before the log or the database is opened, and the embedder is
/// built before the store deletes anything. A missing config, a path that is not
/// a log and a log with no records are refused here because each would otherwise
/// rebuild an empty or wrongly embedded store and report success. Under
/// provider none no embedder is built and stored vectors are kept.
async fn try_rebuild(
    args: &RebuildArgs,
    config: &Config,
    config_path: &Path,
    embedder_for: impl FnOnce(&Config) -> anyhow::Result<Arc<dyn ContentEmbedder>>,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        config_path.exists(),
        "the config file {} does not exist, so the built-in defaults would choose the \
         embedder instead of the config this store was built with; pass --config or set \
         LIAM_CONFIG",
        config_path.display()
    );
    // Before the lock file or any directory is created.
    models::ensure_provider_available(config)?;
    let database = rebuild_database(args, config)?;
    let log_dir = rebuild_log_dir(args, config, &database)?;
    anyhow::ensure!(
        event_log::holds_log(&log_dir),
        "{} is not an event log, it has no {MANIFEST_NAME} file; pass --log-dir if the log \
         lives elsewhere",
        log_dir.display()
    );
    let _lock = StoreLock::acquire(&database)
        .context("liam rebuild needs the store to itself: stop liamd, then rerun")?;
    liam_daemon::upgrade::before_store_use()?;
    tracing::debug!("rebuild: store lock taken");
    rebuild_locked(
        args,
        config,
        config_path,
        embedder_for,
        &event_log::system_keychain(),
        out,
        err,
    )
    .await
}

/// The rebuild proper. The caller holds the store lock.
async fn rebuild_locked(
    args: &RebuildArgs,
    config: &Config,
    config_path: &Path,
    embedder_for: impl FnOnce(&Config) -> anyhow::Result<Arc<dyn ContentEmbedder>>,
    keychain: &Arc<dyn KeychainItems>,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> anyhow::Result<()> {
    let database = rebuild_database(args, config)?;
    let log_dir = rebuild_log_dir(args, config, &database)?;
    // Decided once: the report and the embedder build both follow it.
    let model_free = config.embedder.provider == models::NONE_PROVIDER;
    writeln!(
        err,
        "rebuilding {} with {}",
        database.display(),
        embedder_name(config, model_free)
    )?;
    let embedder = if model_free {
        None
    } else {
        Some(Arc::new(FirstFailure::new(embedder_for(config).context(
            "the embedder could not be built: fix the model setup or run `liam setup`, then \
             rerun. Nothing was changed",
        )?)))
    };
    let writer = event_log::open_writer(&log_dir, REBUILD_WAL)?;
    // An empty log would rebuild an empty store and report success, which is
    // not what a lost database needs.
    anyhow::ensure!(
        writer.head().is_some(),
        "the log in {} holds no records, so there is nothing to rebuild from",
        log_dir.display()
    );
    // The rebuild's filter is sized like the daemon's, so both dedupe alike.
    let keys = event_log::open_key_registry_with(&log_dir, &config.encryption, keychain)?;
    let log = event_log::shared_log(writer, &log_dir, config.log.bloom()?, None, keys)?;
    let report = replay_log(
        &database,
        config.embedding_dims,
        log,
        embedder.clone().map(|e| e as Arc<dyn ContentEmbedder>),
        args.force,
        err,
    )
    .await?;
    print_report(
        out,
        config_path,
        config,
        model_free,
        &database,
        &log_dir,
        &report,
    )?;
    let Some(embedder) = embedder else {
        // No vector was made, so there is nothing to vouch for or to record.
        return Ok(());
    };

    let failed = report.replayed.reembedded.failed;
    anyhow::ensure!(
        failed == 0,
        "{failed} node embeddings failed ({}); the rebuild is incomplete, rerun it once the \
         cause is fixed",
        embedder
            .first_failure()
            .unwrap_or("reasons are logged above")
    );
    // Only a complete re-embed vouches for the configured embedder, so the next
    // daemon start passes the fingerprint check.
    embedder_fingerprint::record(&database, &EmbedderFingerprint::from_config(config))?;
    Ok(())
}

/// Remembers the first embed failure, because the store only counts them.
struct FirstFailure {
    inner: Arc<dyn ContentEmbedder>,
    first: OnceLock<String>,
}

impl FirstFailure {
    fn new(inner: Arc<dyn ContentEmbedder>) -> Self {
        Self {
            inner,
            first: OnceLock::new(),
        }
    }

    fn first_failure(&self) -> Option<&str> {
        self.first.get().map(String::as_str)
    }
}

#[async_trait]
impl ContentEmbedder for FirstFailure {
    async fn embed(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
        let embedded = self.inner.embed(text).await;
        if let Err(error) = &embedded {
            let _ = self.first.set(error.to_string());
        }
        embedded
    }
}

/// Rebuilds the database from `log`. `--force` only widens the mode after the
/// store refused the safe one, so a refusal is never skipped unseen.
async fn replay_log(
    database: &Path,
    dims: usize,
    log: SharedLog,
    embedder: Option<Arc<dyn ContentEmbedder>>,
    force: bool,
    err: &mut dyn Write,
) -> anyhow::Result<RebuildReport> {
    // Without an embedder the stored vectors are the only ones there will be.
    let vectors = if embedder.is_some() {
        RebuildVectors::Reembed
    } else {
        RebuildVectors::Keep
    };
    let graph = open_graph(database, dims, embedder.as_ref()).await?;
    let mode = if graph.projection_hash_multiset().await?.is_empty() {
        RebuildMode::RequireEmpty
    } else {
        RebuildMode::ResetChecked
    };

    if mode != RebuildMode::RequireEmpty {
        writeln!(err, "{}", gc_warning(database))?;
    }
    let rebuilt = match graph
        .rebuild_from_log_with(log.clone(), mode, vectors)
        .await
    {
        Err(refusal) if force && is_forceable(&refusal) => {
            writeln!(err, "{}", force_warning(&refusal))?;
            // The refused store was consumed, so the replacing run opens its own.
            open_graph(database, dims, embedder.as_ref())
                .await?
                .rebuild_from_log_with(log, RebuildMode::Replace, vectors)
                .await
        }
        other => other,
    };
    let (_graph, report) = rebuilt.map_err(explain_refusal)?;
    tracing::debug!("rebuild: done");
    Ok(report)
}

/// The database with no log attached: `rebuild_from_log` attaches it only once
/// the rebuild has been checked.
async fn open_graph(
    database: &Path,
    dims: usize,
    embedder: Option<&Arc<dyn ContentEmbedder>>,
) -> anyhow::Result<DefaultGraph> {
    let graph = DefaultGraph::open(
        database
            .to_str()
            .context("the database path is not UTF-8")?,
        GraphConfig::new(dims),
    )
    .await?;
    Ok(match embedder {
        Some(embedder) => graph.with_embedder(Arc::clone(embedder)),
        None => graph,
    })
}

/// Refusals made before anything was deleted, over rows only the database
/// holds. `--force` may answer them with a replacing rebuild.
fn is_forceable(error: &StoreError) -> bool {
    matches!(
        error,
        StoreError::ProjectionNotEmpty
            | StoreError::RebuildMismatch {
                against: MismatchSource::PriorProjection,
                ..
            }
    )
}

/// Names what a forced rebuild is about to delete.
fn force_warning(refusal: &StoreError) -> String {
    match refusal {
        StoreError::RebuildMismatch {
            found, unexpected, ..
        } => format!(
            "warning: deleting {unexpected} of {found} live rows the log does not record (--force)"
        ),
        _ => "warning: replacing superseded rows the log may not record (--force)".to_string(),
    }
}

/// Puts a refusal or failure of the store in terms of the command line. Only
/// the errors that can arise before the projection is cleared claim that
/// nothing was changed; a backend or log read failure may come from either side
/// of it, so it cannot.
fn explain_refusal(error: StoreError) -> anyhow::Error {
    match error {
        StoreError::RebuildMismatch {
            against: MismatchSource::PriorProjection,
            found,
            missing,
            unexpected,
            ..
        } => anyhow::anyhow!(
            "hash mismatch between the database and the log: {unexpected} of the {found} live \
             rows (nodes and edges) are not in the log, and {missing} rows the log records are \
             not in the database. Rows written before the log existed are the usual cause. \
             Nothing was changed. Back up the database, then pass --force to rebuild from the \
             log anyway; the rows the log does not record are deleted"
        ),
        StoreError::ProjectionNotEmpty => anyhow::anyhow!(
            "the database has no live rows but holds superseded ones the log may not record. \
             Nothing was changed. Back up the database, then pass --force to rebuild from the \
             log anyway"
        ),
        refused @ (StoreError::EmptyLogWouldWipe { .. }
        | StoreError::ForeignLogWouldWipe { .. }
        | StoreError::CorruptLogState(_)) => {
            anyhow::Error::new(refused).context("the rebuild was refused and nothing was changed")
        }
        // Raised after the replay, so the database holds its result.
        unverified @ StoreError::RebuildMismatch {
            against: MismatchSource::Log,
            ..
        } => anyhow::Error::new(unverified)
            .context("the rebuild finished but its result does not match the log"),
        other => anyhow::Error::new(other).context(
            "the rebuild did not finish cleanly and the database may hold a partial rebuild; \
             run it again with --force to start over from the log, or restore a backup",
        ),
    }
}

fn print_report(
    out: &mut dyn Write,
    config_path: &Path,
    config: &Config,
    model_free: bool,
    database: &Path,
    log_dir: &Path,
    report: &RebuildReport,
) -> std::io::Result<()> {
    let (replayed, embedded) = (&report.replayed, &report.replayed.reembedded);
    writeln!(out, "config: {}", config_path.display())?;
    writeln!(
        out,
        "rebuilt {} from {}",
        database.display(),
        log_dir.display()
    )?;
    writeln!(out, "nodes: {}", report.live_nodes)?;
    writeln!(out, "edges: {}", report.live_edges)?;
    writeln!(
        out,
        "events: {} applied, {} voided, {} quarantined",
        replayed.applied, replayed.skipped_voided, replayed.quarantined
    )?;
    if model_free {
        return writeln!(
            out,
            "embeddings: model-free, kept {} vectors, {} pending",
            report.kept_vectors, embedded.pending
        );
    }
    writeln!(
        out,
        "embeddings: re-embedded {} nodes and summaries with {} at {} dimensions, {} failed, {} pending",
        embedded.re_embedded,
        embedder_name(config, model_free),
        config.embedding_dims,
        embedded.failed,
        embedded.pending
    )
}

/// What to call the configured embedder in a report. A mock has no model, and
/// under provider none no embedder is built and stored vectors are kept.
fn embedder_name(config: &Config, model_free: bool) -> &str {
    if config.embedder.provider == models::MOCK_PROVIDER {
        "the mock embedder"
    } else if model_free {
        "no embedder (model-free)"
    } else {
        &config.embedder.model
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::atomic::{AtomicUsize, Ordering};

    use liam_daemon::retrieval_eval::{evaluate_embedder, Category};
    use liam_log::dedup::BloomConfig;
    use liam_store::{Backend, DefaultBackend, NewNode, FOREVER};

    const KEYCHAIN_SERVICE: &str = "liam";
    const KEYCHAIN_ACCOUNT: &str = "log-master-key";

    fn parse(args: &[&str]) -> Cli {
        Cli::try_parse_from(args).expect("arguments must parse")
    }

    #[test]
    fn automatic_setup_runs_for_exactly_stats_rebuild_consolidate_and_key() {
        // Arrange
        let cases: [(&[&str], bool); 12] = [
            (&["liam", "stats"], true),
            (&["liam", "rebuild"], true),
            (&["liam", "consolidate"], true),
            (&["liam", "key", "export", "/tmp/k"], true),
            (&["liam", "key", "move", "--to", "file"], true),
            (&["liam", "eval", "retrieval"], false),
            (&["liam", "upgrade"], false),
            (&["liam", "doctor"], false),
            (&["liam", "setup"], false),
            (&["liam", "uninstall"], false),
            (&["liam", "eval", "embedder"], false),
            (&["liam", "consolidate", "status"], true),
        ];

        // Act
        let results: Vec<bool> = cases
            .iter()
            .map(|(args, _)| needs_automatic_setup(&parse(args).command))
            .collect();

        // Assert
        let expected: Vec<bool> = cases.iter().map(|(_, expected)| *expected).collect();
        assert_eq!(results, expected);
    }

    #[test]
    fn setup_parses_with_no_options() {
        // Arrange / Act
        let cli = parse(&["liam", "setup"]);

        // Assert
        assert_eq!(
            cli.command,
            Command::Setup(SetupArgs {
                no_model: false,
                with_model: false,
                receipt: None,
                bin_dir: None
            })
        );
    }

    #[test]
    fn setup_parses_no_model() {
        // Arrange / Act
        let cli = parse(&["liam", "setup", "--no-model"]);

        // Assert
        let Command::Setup(args) = cli.command else {
            panic!("expected setup");
        };
        assert!(args.no_model);
    }

    #[test]
    fn setup_parses_with_model() {
        // Arrange / Act
        let cli = parse(&["liam", "setup", "--with-model"]);

        // Assert
        let Command::Setup(args) = cli.command else {
            panic!("expected setup");
        };
        assert!(args.with_model);
    }

    #[test]
    fn setup_refuses_with_model_together_with_no_model() {
        // Act
        let result = Cli::try_parse_from(["liam", "setup", "--with-model", "--no-model"]);

        // Assert
        assert!(result.is_err());
    }

    #[test]
    fn setup_parses_a_script_receipt_with_its_bin_dir() {
        // Arrange / Act
        let cli = parse(&["liam", "setup", "--receipt", "script", "--bin-dir", "/x"]);

        // Assert
        let Command::Setup(args) = cli.command else {
            panic!("expected setup");
        };
        assert_eq!(args.receipt, Some(ReceiptKind::Script));
        assert_eq!(args.bin_dir, Some(PathBuf::from("/x")));
    }

    #[test]
    fn setup_rejects_a_bin_dir_without_a_receipt() {
        // Arrange / Act
        let result = Cli::try_parse_from(["liam", "setup", "--bin-dir", "/x"]);

        // Assert
        assert!(result.is_err());
    }

    #[test]
    fn setup_rejects_a_receipt_without_a_bin_dir() {
        // Arrange / Act
        let result = Cli::try_parse_from(["liam", "setup", "--receipt", "script"]);

        // Assert
        assert!(result.is_err());
    }

    #[test]
    fn setup_rejects_a_receipt_other_than_script() {
        // Arrange / Act
        let result =
            Cli::try_parse_from(["liam", "setup", "--receipt", "homebrew", "--bin-dir", "/x"]);

        // Assert
        assert!(result.is_err());
    }

    #[test]
    fn uninstall_parses_with_and_without_purge() {
        // Arrange / Act
        let plain = parse(&["liam", "uninstall"]).command;
        let purge = parse(&["liam", "uninstall", "--purge"]).command;

        // Assert
        assert_eq!(plain, Command::Uninstall(UninstallArgs { purge: false }));
        assert_eq!(purge, Command::Uninstall(UninstallArgs { purge: true }));
    }

    #[test]
    fn uninstall_rejects_unknown_options() {
        // Arrange / Act
        let result = Cli::try_parse_from(["liam", "uninstall", "--yes"]);

        // Assert
        assert!(result.is_err());
    }

    #[test]
    fn uninstall_runs_before_the_config_loads_and_never_triggers_automatic_setup() {
        // Arrange
        let uninstall = parse(&["liam", "uninstall", "--purge"]).command;

        // Act / Assert
        assert!(!needs_config(&uninstall));
        assert!(!needs_automatic_setup(&uninstall));
    }

    #[test]
    fn setup_runs_before_the_config_loads() {
        // Arrange
        let setup = parse(&["liam", "setup"]).command;
        let stats = parse(&["liam", "stats"]).command;

        // Act / Assert
        assert!(!needs_config(&setup));
        assert!(needs_config(&stats));
    }

    #[test]
    fn setup_options_default_to_an_explicit_run_that_fetches_only_a_configured_model() {
        // Arrange
        let args = SetupArgs {
            no_model: false,
            with_model: false,
            receipt: None,
            bin_dir: None,
        };

        // Act
        let options = setup_options(&args).unwrap();

        // Assert
        assert_eq!(options.model, ModelChoice::IfConfigured);
        assert!(options.explicit);
        assert!(options.receipt.is_none());
    }

    #[test]
    fn setup_options_skip_the_model_with_no_model() {
        // Arrange
        let args = SetupArgs {
            no_model: true,
            with_model: false,
            receipt: None,
            bin_dir: None,
        };

        // Act
        let options = setup_options(&args).unwrap();

        // Assert
        assert_eq!(options.model, ModelChoice::Skip);
    }

    #[test]
    fn setup_options_fetch_the_model_with_with_model() {
        // Arrange
        let args = SetupArgs {
            no_model: false,
            with_model: true,
            receipt: None,
            bin_dir: None,
        };

        // Act
        let options = setup_options(&args).unwrap();

        // Assert
        assert_eq!(options.model, ModelChoice::Fetch);
    }

    #[test]
    fn setup_options_carry_a_script_receipt() {
        // Arrange
        let args = SetupArgs {
            no_model: false,
            with_model: false,
            receipt: Some(ReceiptKind::Script),
            bin_dir: Some(PathBuf::from("/x")),
        };

        // Act
        let options = setup_options(&args).unwrap();

        // Assert
        assert_eq!(
            options.receipt,
            Some((InstallMethod::Script, PathBuf::from("/x")))
        );
    }

    #[test]
    fn setup_options_refuse_a_relative_bin_dir() {
        // Arrange
        let args = SetupArgs {
            no_model: false,
            with_model: false,
            receipt: Some(ReceiptKind::Script),
            bin_dir: Some(PathBuf::from("bin")),
        };

        // Act
        let error = setup_options(&args).unwrap_err();

        // Assert
        assert!(error.to_string().contains("absolute"), "{error}");
    }

    #[test]
    fn setup_accepts_the_default_config_and_refuses_another() {
        // Arrange
        let home = Path::new("/home/me");

        // Act
        let default = ensure_default_config(Path::new("/home/me/.liam/liam.toml"), home);
        let other = ensure_default_config(Path::new("/elsewhere/liam.toml"), home);

        // Assert
        assert!(default.is_ok());
        let message = other
            .expect_err("another config must be refused")
            .to_string();
        assert!(message.contains("/home/me/.liam/liam.toml"), "{message}");
    }

    #[test]
    fn setup_summary_says_when_nothing_was_left_to_do() {
        // Arrange / Act
        let text = setup_summary(&SetupReport::default());

        // Assert
        assert_eq!(text, "liam is already set up");
    }

    fn upgrade_args(cli: Cli) -> (bool, bool) {
        match cli.command {
            Command::Upgrade(args) => (args.yes, args.migrate_only),
            other => panic!("expected the upgrade subcommand, got {other:?}"),
        }
    }

    #[test]
    fn upgrade_asks_by_default_and_yes_skips_the_question() {
        // Act
        let bare = upgrade_args(parse(&["liam", "upgrade"]));
        let yes = upgrade_args(parse(&["liam", "upgrade", "--yes"]));

        // Assert
        assert_eq!(bare, (false, false));
        assert_eq!(yes, (true, false));
    }

    #[test]
    fn the_migrate_only_flag_parses_but_stays_out_of_the_help() {
        // Act
        let flags = upgrade_args(parse(&["liam", "upgrade", "--migrate-only"]));
        let help = Cli::try_parse_from(["liam", "upgrade", "--help"])
            .expect_err("help stops the parse")
            .to_string();

        // Assert
        assert_eq!(flags, (false, true));
        assert!(help.contains("--yes"), "{help}");
        assert!(!help.contains("migrate-only"), "{help}");
    }

    #[test]
    fn setup_summary_lists_what_was_created() {
        // Arrange
        let report = SetupReport {
            created: vec![setup::Step::Config, setup::Step::Key],
        };

        // Act
        let text = setup_summary(&report);

        // Assert
        assert_eq!(text, "liam is set up; created: config, key");
    }

    #[test]
    fn the_setup_loader_fails_when_the_config_cannot_be_loaded() {
        use liam_daemon::models::EmbedderLoader as _;

        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("liam.toml");
        std::fs::write(&config_path, "this is = not [valid").unwrap();
        let loader = setup::SetupLoader { config_path };

        // Act
        let result = loader.load();

        // Assert
        assert!(result.is_err());
    }

    #[test]
    fn upgrade_help_lists_no_v01_flags() {
        // Arrange
        let args = ["liam", "upgrade", "--help"];

        // Act
        let error = Cli::try_parse_from(args).expect_err("help stops the parse");

        // Assert
        let help = error.to_string();
        assert!(!help.contains("--config-only"), "{help}");
        assert!(!help.contains("--no-launchd"), "{help}");
    }

    #[test]
    fn fetch_models_is_an_unknown_command() {
        // Arrange
        let args = ["liam", "fetch-models"];

        // Act
        let error = Cli::try_parse_from(args).expect_err("the command is gone");

        // Assert
        assert_eq!(error.kind(), clap::error::ErrorKind::InvalidSubcommand);
    }

    #[test]
    fn key_move_takes_file_or_keychain() {
        assert_eq!(
            parse(&["liam", "key", "move", "--to", "keychain"]).command,
            Command::Key(KeyArgs {
                command: KeyCommand::Move(KeyMoveArgs {
                    to: KeyHome::Keychain
                })
            })
        );
        assert!(Cli::try_parse_from(["liam", "key", "move", "--to", "other"]).is_err());
    }

    #[test]
    fn key_export_takes_one_path() {
        assert_eq!(
            parse(&["liam", "key", "export", "/tmp/recovery.key"]).command,
            Command::Key(KeyArgs {
                command: KeyCommand::Export(KeyExportArgs {
                    path: PathBuf::from("/tmp/recovery.key")
                })
            })
        );
    }

    #[test]
    fn key_export_writes_an_owner_only_copy_and_says_where() {
        use std::os::unix::fs::PermissionsExt;

        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let key_file = dir.path().join("master.key");
        liam_log::crypto::FileMaster::generate(&key_file).unwrap();
        let mut config = Config::default();
        config.encryption.master_key = Some(liam_daemon::config::MasterKeySource::File);
        config.encryption.key_file = Some(key_file.to_str().unwrap().to_owned());
        let keychain: Arc<dyn KeychainItems> =
            Arc::new(liam_log::crypto::MemoryKeychain::default());
        let recovery = dir.path().join("recovery.key");
        let args = KeyExportArgs {
            path: recovery.clone(),
        };
        let mut out = Vec::new();

        // Act
        key_export(&args, &config, &keychain, &mut out).unwrap();
        let again = key_export(&args, &config, &keychain, &mut Vec::new());

        // Assert
        assert_eq!(
            std::fs::read(&recovery).unwrap(),
            std::fs::read(&key_file).unwrap()
        );
        assert_eq!(
            std::fs::metadata(&recovery).unwrap().permissions().mode() & 0o777,
            0o600
        );
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains(recovery.to_str().unwrap()), "{text}");
        assert!(again.is_err(), "an existing file must not be replaced");
    }

    /// A store whose log is sealed with the key file in `dir`, and a config
    /// that names that file as the master key.
    fn key_file_store(dir: &Path) -> (Config, PathBuf) {
        let key_file = dir.join("master.key");
        liam_log::crypto::FileMaster::generate(&key_file).unwrap();
        let database = dir.join("liam.db");
        let mut config = Config {
            database_path: database.to_str().unwrap().to_owned(),
            ..Config::default()
        };
        let log_dir = models::resolve_log_dir(&config, &database).unwrap();
        std::fs::create_dir_all(&log_dir).unwrap();
        liam_log::crypto::KeyRegistry::open(
            &log_dir,
            Arc::new(liam_log::crypto::FileMaster::open(&key_file).unwrap()),
        )
        .unwrap();
        let config_path = dir.join("liam.toml");
        std::fs::write(
            &config_path,
            format!(
                "[encryption]\nmaster_key = \"file\"\nkey_file = \"{}\"\n",
                key_file.display()
            ),
        )
        .unwrap();
        config.encryption.master_key = Some(liam_daemon::config::MasterKeySource::File);
        config.encryption.key_file = Some(key_file.to_str().unwrap().to_owned());
        (config, config_path)
    }

    #[test]
    fn key_move_to_the_keychain_stores_the_key_and_says_so() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (config, config_path) = key_file_store(dir.path());
        let keychain: Arc<dyn KeychainItems> =
            Arc::new(liam_log::crypto::MemoryKeychain::default());
        let args = KeyMoveArgs {
            to: KeyHome::Keychain,
        };
        let mut out = Vec::new();

        // Act
        key_move(&args, &config, &config_path, &keychain, &mut out).unwrap();

        // Assert
        assert_eq!(
            String::from_utf8(out).unwrap().trim(),
            "the master key now lives in the keychain"
        );
        let text = std::fs::read_to_string(&config_path).unwrap();
        assert!(text.contains("master_key = \"keychain\""), "{text}");
    }

    #[test]
    fn key_move_to_the_source_it_is_already_in_is_refused() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (config, config_path) = key_file_store(dir.path());
        let keychain: Arc<dyn KeychainItems> =
            Arc::new(liam_log::crypto::MemoryKeychain::default());
        let args = KeyMoveArgs { to: KeyHome::File };

        // Act
        let error = key_move(&args, &config, &config_path, &keychain, &mut Vec::new());

        // Assert
        assert!(error.unwrap_err().to_string().contains("already kept"));
    }

    #[test]
    fn key_move_to_a_file_writes_the_key_there_and_says_where() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let database = dir.path().join("liam.db");
        let mut config = Config {
            database_path: database.to_str().unwrap().to_owned(),
            ..Config::default()
        };
        let log_dir = models::resolve_log_dir(&config, &database).unwrap();
        std::fs::create_dir_all(&log_dir).unwrap();
        let keychain: Arc<dyn KeychainItems> =
            Arc::new(liam_log::crypto::MemoryKeychain::default());
        let master = liam_log::crypto::KeychainMaster::open_or_create(
            &keychain,
            KEYCHAIN_SERVICE,
            KEYCHAIN_ACCOUNT,
        )
        .unwrap();
        liam_log::crypto::KeyRegistry::open(&log_dir, Arc::new(master)).unwrap();
        let key_file = dir.path().join("moved.key");
        let config_path = dir.path().join("liam.toml");
        std::fs::write(
            &config_path,
            format!(
                "[encryption]\nmaster_key = \"keychain\"\nkey_file = \"{}\"\n",
                key_file.display()
            ),
        )
        .unwrap();
        config.encryption.master_key = Some(liam_daemon::config::MasterKeySource::Keychain);
        config.encryption.key_file = Some(key_file.to_str().unwrap().to_owned());
        let args = KeyMoveArgs { to: KeyHome::File };
        let mut out = Vec::new();

        // Act
        key_move(&args, &config, &config_path, &keychain, &mut out).unwrap();

        // Assert
        assert!(key_file.is_file());
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains(key_file.to_str().unwrap()), "{text}");
        assert!(keychain
            .read(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT)
            .unwrap()
            .is_none());
    }

    #[test]
    fn key_move_is_refused_while_the_store_is_locked() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (config, config_path) = key_file_store(dir.path());
        let keychain: Arc<dyn KeychainItems> =
            Arc::new(liam_log::crypto::MemoryKeychain::default());
        let _held =
            liam_daemon::storelock::StoreLock::acquire(&dir.path().join("liam.db")).unwrap();
        let args = KeyMoveArgs {
            to: KeyHome::Keychain,
        };

        // Act
        let error = key_move(&args, &config, &config_path, &keychain, &mut Vec::new());

        // Assert
        assert!(error
            .unwrap_err()
            .to_string()
            .contains("could not take the store lock"));
    }

    fn retrieval_args(cli: Cli) -> RetrievalArgs {
        match cli.command {
            Command::Eval(EvalArgs {
                command: EvalCommand::Retrieval(args),
            }) => args,
            other => panic!("expected the eval retrieval subcommand, got {other:?}"),
        }
    }

    #[test]
    fn eval_retrieval_prints_text_at_the_configured_width_by_default() {
        // Arrange / Act
        let args = retrieval_args(parse(&["liam", "eval", "retrieval"]));

        // Assert
        assert!(!args.json);
        assert_eq!(args.dims, None);
        let config = eval_config_for(&args, &Config::default());
        assert_eq!(config.embedding_dims, Config::default().embedding_dims);
    }

    #[test]
    fn eval_embedder_takes_a_width() {
        // Arrange / Act
        let cli = parse(&["liam", "eval", "embedder", "--dims", "256"]);

        // Assert
        let Command::Eval(EvalArgs {
            command: EvalCommand::Embedder(args),
        }) = cli.command
        else {
            panic!("expected the eval embedder subcommand");
        };
        assert_eq!(args.dims, Some(256));
        let config = eval_config_for(&args, &Config::default());
        assert_eq!(config.embedding_dims, 256);
    }

    #[test]
    fn eval_retrieval_takes_a_json_flag() {
        // Arrange / Act
        let args = retrieval_args(parse(&["liam", "eval", "retrieval", "--json"]));

        // Assert
        assert!(args.json);
    }

    #[test]
    fn eval_no_longer_takes_a_model_or_a_device() {
        for flag in [["--model", "acme/embed-9000"], ["--device", "metal"]] {
            // Act
            let error = Cli::try_parse_from(["liam", "eval", "retrieval", flag[0], flag[1]])
                .expect_err("a removed flag must not parse");

            // Assert
            assert_eq!(error.kind(), clap::error::ErrorKind::UnknownArgument);
            assert_eq!(error.exit_code(), 2);
        }
    }

    async fn mock_report() -> EvalReport {
        evaluate_embedder(&liam_model::MockEmbedder::new(DIMS), "mock")
            .await
            .expect("mock run succeeds")
    }

    #[tokio::test]
    async fn the_text_report_is_the_harness_rendering() {
        // Arrange
        let report = mock_report().await;

        // Act
        let text = render_eval_report(&report, false).expect("renders");

        // Assert
        assert_eq!(text, report.render());
    }

    #[tokio::test]
    async fn the_json_report_is_the_serde_shape_with_latency_in_milliseconds() {
        // Arrange
        let report = mock_report().await;

        // Act
        let text = render_eval_report(&report, true).expect("renders");

        // Assert
        let value: serde_json::Value = serde_json::from_str(&text).expect("valid json");
        assert_eq!(value["model_id"], "mock");
        assert_eq!(
            value["per_category"].as_array().map(Vec::len),
            Some(Category::ALL.len())
        );
        assert!(value["timings"]["mean_latency_ms"].is_number());
        assert!(text.ends_with('\n'));
    }

    const BENCH_MODEL: &str = "bench-model";
    const BENCH_FACTS: usize = 12;

    fn bench_report() -> BenchReport {
        BenchReport {
            model_id: BENCH_MODEL.to_string(),
            backend: "cpu".to_string(),
            dims: DIMS,
            vector_bytes: DIMS * 4,
            facts: BENCH_FACTS,
            questions: 3,
            load_ms: 1.5,
            overall: None,
            per_category: Default::default(),
            query_latency: None,
            batch_items: 4,
            batch_ms: 2.0,
            batch_items_per_sec: 2000.0,
            peak_rss_mb: 10.0,
            vectors: Vec::new(),
        }
    }

    #[test]
    fn the_text_bench_report_is_the_harness_rendering() {
        // Arrange
        let report = bench_report();

        // Act
        let text = render_bench_report(&report, false).expect("renders");

        // Assert
        assert_eq!(text, report.render());
    }

    #[test]
    fn the_json_bench_report_is_the_serde_shape_and_leaves_out_the_vectors() {
        // Arrange
        let mut report = bench_report();
        report.vectors = vec![vec![1.0; DIMS]];

        // Act
        let text = render_bench_report(&report, true).expect("renders");

        // Assert
        let value: serde_json::Value = serde_json::from_str(&text).expect("valid json");
        assert_eq!(value["model_id"], BENCH_MODEL);
        assert_eq!(value["facts"], BENCH_FACTS);
        assert!(value.get("vectors").is_none());
        assert!(text.ends_with('\n'));
    }

    /// A bare `liam` must not do anything. `liamd` treats no subcommand as
    /// "serve stdio" for backwards compatibility with existing MCP client
    /// configs; the CLI has no such history and no safe default, so it shows
    /// help instead of guessing.
    #[test]
    fn a_bare_invocation_shows_help_rather_than_guessing() {
        let error =
            Cli::try_parse_from(["liam"]).expect_err("a bare invocation must not select an action");
        assert_eq!(
            error.kind(),
            clap::error::ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand
        );
    }

    #[test]
    fn a_mistyped_subcommand_is_a_usage_error_with_exit_code_two() {
        let error = Cli::try_parse_from(["liam", "fetch-model"])
            .expect_err("a mistyped subcommand must not parse");
        assert_eq!(error.kind(), clap::error::ErrorKind::InvalidSubcommand);
        assert_eq!(error.exit_code(), 2);
    }

    #[test]
    fn version_is_available_and_exits_zero() {
        // Packaging and bug reports both need this, and the install script
        // uses it as the smoke check that the binary runs at all.
        let error = Cli::try_parse_from(["liam", "--version"])
            .expect_err("--version short-circuits parsing");
        assert_eq!(error.kind(), clap::error::ErrorKind::DisplayVersion);
        assert_eq!(error.exit_code(), 0);
        assert!(
            error.to_string().contains(env!("CARGO_PKG_VERSION")),
            "--version must print the crate version, got: {error}"
        );
    }

    /// `--config` is global, so it has to work on the far side of the
    /// subcommand as well as before it.
    #[test]
    fn the_config_flag_is_accepted_after_the_subcommand() {
        let cli = parse(&["liam", "stats", "--config", "/explicit.toml"]);
        assert_eq!(cli.config.as_deref(), Some(Path::new("/explicit.toml")));
    }

    /// Pins that the CLI reads the same file the daemon would. The
    /// precedence itself is tested in `config`; this checks the CLI is
    /// actually wired to it rather than having grown its own copy.
    #[test]
    fn the_config_flag_beats_the_environment() {
        // Before the subcommand this time, which is the other half of the
        // `global = true` contract the test above pins.
        let cli = parse(&["liam", "--config", "/explicit.toml", "stats"]);
        assert_eq!(
            resolve_config_source(cli.config.as_deref(), Some("/from-env.toml"), "/home/ada"),
            PathBuf::from("/explicit.toml")
        );
    }

    fn consolidate_args(cli: Cli) -> ConsolidateArgs {
        match cli.command {
            Command::Consolidate(args) => args,
            other => panic!("expected the consolidate subcommand, got {other:?}"),
        }
    }

    #[test]
    fn consolidate_runs_the_job_by_default_and_takes_an_optional_database() {
        // Act
        let bare = consolidate_args(parse(&["liam", "consolidate"]));
        let named = consolidate_args(parse(&["liam", "consolidate", "--database", "/d/liam.db"]));

        // Assert
        assert_eq!(bare.database, None);
        assert_eq!(bare.command, None);
        assert_eq!(named.database, Some(PathBuf::from("/d/liam.db")));
    }

    #[test]
    fn consolidate_status_is_a_subcommand_that_takes_the_database_flag_after_it() {
        let status = consolidate_args(parse(&[
            "liam",
            "consolidate",
            "status",
            "--database",
            "/d/liam.db",
        ]));

        assert_eq!(status.command, Some(ConsolidateCommand::Status));
        assert_eq!(status.database, Some(PathBuf::from("/d/liam.db")));
    }

    #[test]
    fn each_outcome_has_its_own_exit_code() {
        assert_eq!(consolidate_exit_code(None), 0);
        assert_eq!(consolidate_exit_code(Some(RunOutcome::Committed)), 0);
        assert_eq!(consolidate_exit_code(Some(RunOutcome::RolledBack)), 1);
        assert_eq!(consolidate_exit_code(Some(RunOutcome::RestoreFailed)), 2);
    }

    #[test]
    fn consolidate_reports_a_missing_log_with_a_failing_exit_code() {
        // Arrange: a config file that exists, over a database with no log
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("liam.toml");
        std::fs::write(&config_path, "").unwrap();
        let args = ConsolidateArgs {
            database: Some(dir.path().join("liam.db")),
            command: None,
        };
        let mut config = Config::default();
        config.log.dir = Some(dir.path().join("events").to_str().unwrap().into());

        // Act
        let code = consolidate(&args, &config, &config_path);

        // Assert
        assert_eq!(code, 1);
    }

    #[test]
    fn consolidate_status_on_a_database_with_no_run_exits_zero() {
        let dir = tempfile::tempdir().unwrap();
        let args = ConsolidateArgs {
            database: Some(dir.path().join("liam.db")),
            command: Some(ConsolidateCommand::Status),
        };

        let code = consolidate(&args, &Config::default(), &dir.path().join("liam.toml"));

        assert_eq!(code, 0);
    }

    fn stats_output(args: &StatsArgs, config: &Config) -> String {
        let mut out = Vec::new();
        stats(args, config, &mut out).expect("stats succeeds");
        String::from_utf8(out).unwrap()
    }

    fn stats_args(database: &Path) -> StatsArgs {
        StatsArgs {
            database: Some(database.to_path_buf()),
        }
    }

    #[test]
    fn stats_reports_each_size_equal_to_its_file_on_disk() {
        // Arrange: a database with its SQLite sidecars, a log directory and an archive
        let dir = tempfile::tempdir().unwrap();
        let database = dir.path().join("liam.db");
        let log_dir = dir.path().join("liam.log");
        let archive_dir = dir.path().join("archive");
        std::fs::create_dir_all(log_dir.join("stale.wal")).unwrap();
        std::fs::create_dir_all(&archive_dir).unwrap();
        std::fs::write(&database, vec![0u8; 4096]).unwrap();
        std::fs::write(sidecar(&database, SQLITE_SHM_SUFFIX), vec![0u8; 32]).unwrap();
        std::fs::write(sidecar(&database, SQLITE_WAL_SUFFIX), vec![0u8; 500]).unwrap();
        std::fs::write(log_dir.join("00000000000000000001.wal"), vec![0u8; 300]).unwrap();
        std::fs::write(log_dir.join("00000000000000000000.parquet"), vec![0u8; 70]).unwrap();
        std::fs::write(log_dir.join("notes.txt"), vec![0u8; 999]).unwrap();
        std::fs::write(archive_dir.join("partition-0.parquet"), vec![0u8; 55]).unwrap();
        std::fs::write(archive_dir.join("manifest.json"), vec![0u8; 9]).unwrap();
        let mut config = Config::default();
        config.archive.dir = archive_dir.to_str().unwrap().into();

        // Act
        let out = stats_output(&stats_args(&database), &config);

        // Assert: db counts the main file and -shm, wal is the -wal sidecar, and
        // log counts the .wal and .parquet files in the log directory only.
        assert_eq!(
            out,
            "db: 4128 bytes\nwal: 500 bytes\nlog: 370 bytes\narchive: 64 bytes\n"
        );
    }

    #[test]
    fn stats_without_a_database_argument_reads_the_configured_database() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let database = dir.path().join("liam.db");
        std::fs::write(&database, vec![0u8; 10]).unwrap();
        let config = Config {
            database_path: database.to_str().unwrap().into(),
            ..Config::default()
        };
        let args = StatsArgs { database: None };

        // Act
        let out = stats_output(&args, &config);

        // Assert
        assert_eq!(
            out,
            "db: 10 bytes\nwal: 0 bytes\nlog: 0 bytes\narchive: 0 bytes\n"
        );
    }

    #[test]
    fn stats_without_an_archive_reports_zero_and_succeeds() {
        // Arrange: a database and its WAL sidecar, no archive configured
        let dir = tempfile::tempdir().unwrap();
        let database = dir.path().join("liam.db");
        std::fs::write(&database, vec![0u8; 10]).unwrap();
        std::fs::write(sidecar(&database, SQLITE_WAL_SUFFIX), vec![0u8; 20]).unwrap();

        // Act
        let out = stats_output(&stats_args(&database), &Config::default());

        // Assert
        assert_eq!(
            out,
            "db: 10 bytes\nwal: 20 bytes\nlog: 0 bytes\narchive: 0 bytes\n"
        );
    }

    #[test]
    fn stats_on_a_store_with_no_files_reports_zero_for_every_size() {
        // Arrange: nothing exists yet
        let dir = tempfile::tempdir().unwrap();
        let database = dir.path().join("liam.db");

        // Act
        let out = stats_output(&stats_args(&database), &Config::default());

        // Assert
        assert_eq!(
            out,
            "db: 0 bytes\nwal: 0 bytes\nlog: 0 bytes\narchive: 0 bytes\n"
        );
    }

    #[test]
    fn stats_with_a_relative_archive_dir_reads_it_beside_the_database() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let database = dir.path().join("liam.db");
        let archive_dir = dir.path().join("archive");
        std::fs::create_dir_all(&archive_dir).unwrap();
        std::fs::write(archive_dir.join("partition-0.parquet"), vec![0u8; 55]).unwrap();
        let mut config = Config::default();
        config.archive.dir = "archive".into();

        // Act
        let out = stats_output(&stats_args(&database), &config);

        // Assert
        assert!(out.ends_with("archive: 55 bytes\n"), "{out}");
    }

    #[test]
    fn stats_fails_when_a_path_cannot_be_read() {
        // Arrange: the database sits under a regular file, so reading its metadata fails
        let dir = tempfile::tempdir().unwrap();
        let blocker = dir.path().join("file.txt");
        std::fs::write(&blocker, b"x").unwrap();
        let database = blocker.join("liam.db");

        // Act
        let error = stats(&stats_args(&database), &Config::default(), &mut Vec::new()).unwrap_err();

        // Assert
        let message = format!("{error:#}");
        assert!(
            message.contains(&database.display().to_string()),
            "{message}"
        );
    }

    #[test]
    fn stats_fails_when_a_directory_cannot_be_listed() {
        // Arrange: the archive dir is a regular file, so listing it fails
        let dir = tempfile::tempdir().unwrap();
        let database = dir.path().join("liam.db");
        let not_a_dir = dir.path().join("archive");
        std::fs::write(&not_a_dir, b"x").unwrap();
        let mut config = Config::default();
        config.archive.dir = not_a_dir.to_str().unwrap().into();

        // Act
        let error = stats(&stats_args(&database), &config, &mut Vec::new()).unwrap_err();

        // Assert
        let message = format!("{error:#}");
        assert!(
            message.contains(&not_a_dir.display().to_string()),
            "{message}"
        );
    }

    #[test]
    fn stats_parses_the_database_argument() {
        // Act
        let cli = parse(&["liam", "stats", "--database", "x.db"]);

        // Assert
        assert!(matches!(
            cli.command,
            Command::Stats(args) if args.database.as_deref() == Some(Path::new("x.db"))
        ));
    }

    fn rebuild_args(cli: Cli) -> RebuildArgs {
        match cli.command {
            Command::Rebuild(args) => args,
            other => panic!("expected the rebuild subcommand, got {other:?}"),
        }
    }

    #[test]
    fn rebuild_without_a_database_argument_parses_and_leaves_the_choice_to_the_config() {
        // Act
        let args = rebuild_args(parse(&["liam", "rebuild"]));

        // Assert
        assert_eq!(args.database, None);
    }

    #[test]
    fn rebuild_takes_the_database_and_an_optional_log_directory() {
        // Act
        let bare = rebuild_args(parse(&["liam", "rebuild", "--database", "/data/liam.db"]));
        let with_log = rebuild_args(parse(&[
            "liam",
            "rebuild",
            "--database",
            "/data/liam.db",
            "--log-dir",
            "/elsewhere/log",
        ]));

        // Assert
        assert_eq!(bare.database, Some(PathBuf::from("/data/liam.db")));
        assert_eq!(bare.log_dir, None);
        assert!(!bare.force);
        assert_eq!(with_log.log_dir, Some(PathBuf::from("/elsewhere/log")));
    }

    #[test]
    fn a_mistyped_rebuild_flag_is_a_usage_error_with_exit_code_two() {
        for flag in ["--logdir", "--forse"] {
            let error = Cli::try_parse_from(["liam", "rebuild", "--database", "liam.db", flag])
                .expect_err("an unknown flag must not parse");
            assert_eq!(
                error.kind(),
                clap::error::ErrorKind::UnknownArgument,
                "{flag}"
            );
            assert_eq!(error.exit_code(), 2, "{flag}");
        }
    }

    #[test]
    fn rebuild_takes_a_force_flag() {
        // Act
        let args = rebuild_args(parse(&[
            "liam",
            "rebuild",
            "--database",
            "/data/liam.db",
            "--force",
        ]));

        // Assert
        assert!(args.force);
    }

    // ---- running a rebuild against a real store and log ----

    const DIMS: usize = 8;

    /// One key file for every store these tests build. Naming a source is what
    /// lets a rebuild read the plaintext logs they write.
    fn key_file() -> String {
        static DIR: OnceLock<tempfile::TempDir> = OnceLock::new();
        let dir = DIR.get_or_init(|| {
            let dir = tempfile::tempdir().unwrap();
            liam_log::crypto::FileMaster::generate(&dir.path().join("master.key")).unwrap();
            dir
        });
        dir.path().join("master.key").to_str().unwrap().to_owned()
    }

    fn config() -> Config {
        let mut mock = Config::default();
        mock.embedder.provider = models::MOCK_PROVIDER.to_string();
        Config {
            embedding_dims: DIMS,
            encryption: liam_daemon::config::EncryptionConfig {
                master_key: Some(liam_daemon::config::MasterKeySource::File),
                key_file: Some(key_file()),
            },
            ..mock
        }
    }

    fn log_at(log_dir: &Path) -> SharedLog {
        let writer = event_log::open_writer(log_dir, REBUILD_WAL).unwrap();
        let keys = event_log::open_key_registry(log_dir, &config().encryption).unwrap();
        event_log::shared_log(writer, log_dir, BloomConfig::default(), None, keys).unwrap()
    }

    /// A store written through a real log: two nodes, an edge, and a supersede
    /// of the first node, which closes it and adds a `supersedes` edge.
    async fn logged_store(database: &Path, log_dir: &Path) {
        let store = DefaultGraph::open(database.to_str().unwrap(), GraphConfig::new(DIMS))
            .await
            .expect("open the store")
            .with_log(log_at(log_dir))
            .await
            .expect("attach the log");
        let alpha = store
            .insert(NewNode::now("fact", "label", "alpha"))
            .await
            .unwrap();
        let beta = store
            .insert(NewNode::now("fact", "label", "beta"))
            .await
            .unwrap();
        store.relate(&alpha, &beta, "mentions").await.unwrap();
        store
            .supersede(&alpha, NewNode::now("fact", "label", "alpha two"))
            .await
            .unwrap();
    }

    /// Every column of every node and edge row, in id order, so a restore that
    /// differs in anything but the hashed fields shows.
    async fn dump(database: &Path) -> String {
        let backend = DefaultBackend::open(database.to_str().unwrap(), 1)
            .await
            .expect("open the database");
        let mut dump = String::new();
        for table in ["nodes", "edges"] {
            let rows = backend
                .query(&format!("SELECT * FROM {table} ORDER BY id"), &[])
                .await
                .unwrap();
            dump.push_str(&format!("{rows:?}\n"));
        }
        dump
    }

    /// How many live nodes have no vector.
    async fn nodes_without_vectors(database: &Path) -> usize {
        DefaultGraph::open(database.to_str().unwrap(), GraphConfig::new(DIMS))
            .await
            .expect("open the store")
            .reembed_missing()
            .await
            .unwrap()
            .pending
    }

    async fn insert_without_the_log(database: &Path, content: &str) {
        DefaultGraph::open(database.to_str().unwrap(), GraphConfig::new(DIMS))
            .await
            .unwrap()
            .insert(NewNode::now("fact", "label", content))
            .await
            .unwrap();
    }

    /// Deletes the database file and its sidecar files, leaving the log.
    fn delete_database(dir: &Path) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            let is_database = path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("liam.db"));
            if is_database && path.is_file() {
                std::fs::remove_file(path).unwrap();
            }
        }
    }

    /// `rebuild` needs a config file that exists; its content is not read here.
    fn config_file(dir: &Path) -> PathBuf {
        let path = dir.join("liam.toml");
        std::fs::write(&path, "").unwrap();
        path
    }

    async fn run_with(
        args: &RebuildArgs,
        config_path: &Path,
        embedder_for: impl FnOnce(&Config) -> anyhow::Result<Arc<dyn ContentEmbedder>>,
    ) -> (i32, String, String) {
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let code = rebuild(
            args,
            &config(),
            config_path,
            embedder_for,
            &mut out,
            &mut err,
        )
        .await;
        (
            code,
            String::from_utf8(out).unwrap(),
            String::from_utf8(err).unwrap(),
        )
    }

    /// A rebuild with the embedder the config asks for, configured in `dir`.
    async fn run_rebuild(dir: &Path, args: &RebuildArgs) -> (i32, String, String) {
        run_with(args, &config_file(dir), store_embedder).await
    }

    /// A rebuild of a store whose config is `config`, with the embedder it asks for.
    async fn run_with_config(
        config: &Config,
        dir: &Path,
        args: &RebuildArgs,
    ) -> (i32, String, String) {
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let code = rebuild(
            args,
            config,
            &config_file(dir),
            store_embedder,
            &mut out,
            &mut err,
        )
        .await;
        (
            code,
            String::from_utf8(out).unwrap(),
            String::from_utf8(err).unwrap(),
        )
    }

    fn config_with_log_dir(log_dir: &Path) -> Config {
        let mut config = config();
        config.log.dir = Some(log_dir.to_str().unwrap().to_string());
        config
    }

    fn rebuild_of(database: &Path, log_dir: Option<&Path>) -> RebuildArgs {
        RebuildArgs {
            database: Some(database.to_path_buf()),
            log_dir: log_dir.map(Path::to_path_buf),
            force: false,
        }
    }

    fn assert_lock_released(database: &Path) {
        StoreLock::acquire(database).expect("the rebuild must release the store lock");
    }

    #[tokio::test]
    async fn rebuild_after_the_database_is_deleted_restores_every_row_from_the_log() {
        // Arrange: the log sits at the default place beside the database
        let dir = tempfile::tempdir().unwrap();
        let database = dir.path().join("liam.db");
        logged_store(&database, &dir.path().join("liam.log")).await;
        let before = dump(&database).await;
        delete_database(dir.path());

        // Act
        let (code, out, err) = run_rebuild(dir.path(), &rebuild_of(&database, None)).await;

        // Assert: the report says what was done and every column is back
        assert_eq!(code, 0, "stderr: {err}");
        let lines: Vec<_> = out.lines().collect();
        assert_eq!(
            lines[0],
            format!("config: {}", dir.path().join("liam.toml").display())
        );
        assert!(lines[1].starts_with("rebuilt "), "{out}");
        assert_eq!(
            lines[2..],
            [
                "nodes: 2",
                "edges: 2",
                "events: 4 applied, 0 voided, 0 quarantined",
                "embeddings: re-embedded 2 nodes and summaries with the mock embedder at 8 dimensions, 0 failed, 0 pending",
            ],
            "{out}"
        );
        assert_eq!(dump(&database).await, before);
        assert_eq!(nodes_without_vectors(&database).await, 0);
        assert_lock_released(&database);
    }

    #[tokio::test]
    async fn rebuild_reads_the_log_directory_the_config_names() {
        // Arrange: the log lives where `[log] dir` says, not beside the database
        let dir = tempfile::tempdir().unwrap();
        let database = dir.path().join("liam.db");
        let log_dir = dir.path().join("configured-events");
        logged_store(&database, &log_dir).await;
        let before = dump(&database).await;
        delete_database(dir.path());
        let config = config_with_log_dir(&log_dir);

        // Act
        let (code, _out, err) =
            run_with_config(&config, dir.path(), &rebuild_of(&database, None)).await;

        // Assert
        assert_eq!(code, 0, "stderr: {err}");
        assert_eq!(dump(&database).await, before);
    }

    #[tokio::test]
    async fn the_log_dir_flag_beats_the_directory_the_config_names() {
        // Arrange: the config points at a directory with no log in it
        let dir = tempfile::tempdir().unwrap();
        let database = dir.path().join("liam.db");
        let log_dir = dir.path().join("wal");
        logged_store(&database, &log_dir).await;
        let before = dump(&database).await;
        delete_database(dir.path());
        let config = config_with_log_dir(&dir.path().join("elsewhere"));

        // Act
        let (code, _out, err) =
            run_with_config(&config, dir.path(), &rebuild_of(&database, Some(&log_dir))).await;

        // Assert
        assert_eq!(code, 0, "stderr: {err}");
        assert_eq!(dump(&database).await, before);
    }

    #[tokio::test]
    async fn rebuild_refuses_a_log_another_process_is_writing() {
        // Arrange: a daemon holds the log, and the rebuild targets another database
        let dir = tempfile::tempdir().unwrap();
        let database = dir.path().join("liam.db");
        let log_dir = dir.path().join("wal");
        logged_store(&database, &log_dir).await;
        let _daemon_log = log_at(&log_dir);
        let check = dir.path().join("check.db");

        // Act
        let (code, _out, err) = run_rebuild(dir.path(), &rebuild_of(&check, Some(&log_dir))).await;

        // Assert
        assert_eq!(code, 1, "stderr: {err}");
        assert!(err.contains("held by another process"), "{err}");
        assert!(!check.exists(), "no database may have been created");
    }

    #[tokio::test]
    async fn rebuild_sizes_the_dedup_filter_from_the_config() {
        // Arrange: a filter rate the config validation would have refused
        let dir = tempfile::tempdir().unwrap();
        let database = dir.path().join("liam.db");
        let log_dir = dir.path().join("wal");
        logged_store(&database, &log_dir).await;
        delete_database(dir.path());
        let mut config = config_with_log_dir(&log_dir);
        config.log.bloom_fpr = 2.0;

        // Act
        let (code, _out, err) =
            run_with_config(&config, dir.path(), &rebuild_of(&database, None)).await;

        // Assert
        assert_eq!(code, 1, "stderr: {err}");
        assert!(err.contains("log.bloom_fpr"), "{err}");
    }

    #[tokio::test]
    async fn rebuild_of_a_caught_up_store_changes_nothing_and_repeats_identically() {
        // Arrange: a store that is exactly what its log says
        let dir = tempfile::tempdir().unwrap();
        let (database, log_dir) = (dir.path().join("liam.db"), dir.path().join("wal"));
        logged_store(&database, &log_dir).await;
        let before = dump(&database).await;
        let args = rebuild_of(&database, Some(&log_dir));

        // Act
        let (first_code, first_out, first_err) = run_rebuild(dir.path(), &args).await;
        let after_first = dump(&database).await;
        let (second_code, second_out, _) = run_rebuild(dir.path(), &args).await;

        // Assert
        assert_eq!(first_code, 0, "stderr: {first_err}");
        assert_eq!(after_first, before);
        assert_eq!(second_code, 0);
        assert_eq!(second_out, first_out);
        assert_eq!(dump(&database).await, before);
    }

    #[tokio::test]
    async fn rebuild_names_the_rows_the_log_does_not_record_and_deletes_nothing_without_force() {
        // Arrange: one of the live rows is unlogged
        let dir = tempfile::tempdir().unwrap();
        let (database, log_dir) = (dir.path().join("liam.db"), dir.path().join("wal"));
        logged_store(&database, &log_dir).await;
        insert_without_the_log(&database, "unlogged").await;
        let held = dump(&database).await;

        // Act
        let (code, out, err) =
            run_rebuild(dir.path(), &rebuild_of(&database, Some(&log_dir))).await;

        // Assert: refused, said so, and the database is as it was
        assert_ne!(code, 0);
        assert!(err.to_lowercase().contains("mismatch"), "{err}");
        assert!(err.contains("1 of the 5 live rows"), "{err}");
        assert!(err.contains("--force"), "{err}");
        assert!(out.is_empty(), "{out}");
        assert_eq!(dump(&database).await, held);
        assert_lock_released(&database);
    }

    #[tokio::test]
    async fn rebuild_with_force_deletes_the_unlogged_rows_and_keeps_what_the_log_holds() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (database, log_dir) = (dir.path().join("liam.db"), dir.path().join("wal"));
        logged_store(&database, &log_dir).await;
        let logged = dump(&database).await;
        insert_without_the_log(&database, "unlogged").await;
        let args = RebuildArgs {
            force: true,
            ..rebuild_of(&database, Some(&log_dir))
        };

        // Act
        let (code, out, err) = run_rebuild(dir.path(), &args).await;

        // Assert
        assert_eq!(code, 0, "stderr: {err}");
        assert!(err.contains("deleting 1 of 5"), "{err}");
        assert!(out.contains("nodes: 2"), "{out}");
        assert_eq!(dump(&database).await, logged);
    }

    /// A store none of whose rows is live, which the log may not fully record.
    async fn store_with_only_superseded_rows(dir: &Path) -> (PathBuf, PathBuf, String) {
        let (database, log_dir) = (dir.join("liam.db"), dir.join("wal"));
        logged_store(&database, &log_dir).await;
        let backend = DefaultBackend::open(database.to_str().unwrap(), 1)
            .await
            .unwrap();
        for table in ["nodes", "edges"] {
            backend
                .execute(
                    &format!("UPDATE {table} SET tx_to = 5 WHERE tx_to = {}", FOREVER.0),
                    &[],
                )
                .await
                .unwrap();
        }
        let held = dump(&database).await;
        (database, log_dir, held)
    }

    #[tokio::test]
    async fn rebuild_refuses_a_store_with_only_superseded_rows_without_force() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (database, log_dir, held) = store_with_only_superseded_rows(dir.path()).await;

        // Act
        let (code, out, err) =
            run_rebuild(dir.path(), &rebuild_of(&database, Some(&log_dir))).await;

        // Assert
        assert_ne!(code, 0);
        assert!(err.contains("superseded"), "{err}");
        assert!(err.contains("Nothing was changed"), "{err}");
        assert!(out.is_empty(), "{out}");
        assert_eq!(dump(&database).await, held);
    }

    #[tokio::test]
    async fn rebuild_with_force_replaces_the_superseded_rows_from_the_log() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (database, log_dir, held) = store_with_only_superseded_rows(dir.path()).await;
        let args = RebuildArgs {
            force: true,
            ..rebuild_of(&database, Some(&log_dir))
        };

        // Act
        let (code, out, err) = run_rebuild(dir.path(), &args).await;

        // Assert
        assert_eq!(code, 0, "stderr: {err}");
        assert!(err.contains("replacing superseded rows"), "{err}");
        assert!(out.contains("nodes: 2"), "{out}");
        assert_ne!(dump(&database).await, held);
    }

    #[test]
    fn a_superseded_only_store_is_forceable_and_explained_in_its_own_terms() {
        assert!(is_forceable(&StoreError::ProjectionNotEmpty));
        assert!(force_warning(&StoreError::ProjectionNotEmpty).contains("superseded"));
        assert!(explain_refusal(StoreError::ProjectionNotEmpty)
            .to_string()
            .contains("superseded"));
    }

    #[tokio::test]
    async fn rebuild_warns_that_gc_deletions_are_not_in_the_log() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (database, log_dir) = (dir.path().join("liam.db"), dir.path().join("wal"));
        logged_store(&database, &log_dir).await;

        // Act
        let (code, _out, err) =
            run_rebuild(dir.path(), &rebuild_of(&database, Some(&log_dir))).await;

        // Assert
        assert_eq!(code, 0, "stderr: {err}");
        assert!(err.contains("while no log was attached"), "{err}");
        assert!(err.contains("Copy the database file"), "{err}");
    }

    #[tokio::test]
    async fn rebuild_into_an_empty_database_does_not_warn_about_rows_it_would_replace() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (database, log_dir) = (dir.path().join("liam.db"), dir.path().join("wal"));
        logged_store(&database, &log_dir).await;
        delete_database(dir.path());

        // Act
        let (code, _out, err) =
            run_rebuild(dir.path(), &rebuild_of(&database, Some(&log_dir))).await;

        // Assert
        assert_eq!(code, 0, "stderr: {err}");
        assert!(!err.contains("warning"), "{err}");
    }

    #[tokio::test]
    async fn rebuild_without_a_database_flag_uses_the_database_the_config_names() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (database, log_dir) = (dir.path().join("named.db"), dir.path().join("wal"));
        logged_store(&database, &log_dir).await;
        let mut named = config_with_log_dir(&log_dir);
        named.database_path = database.to_str().unwrap().to_string();
        let args = RebuildArgs {
            database: None,
            log_dir: None,
            force: false,
        };

        // Act
        let (code, out, err) = run_with_config(&named, dir.path(), &args).await;

        // Assert
        assert_eq!(code, 0, "stderr: {err}");
        assert!(
            out.contains(&format!("rebuilt {} from", database.display())),
            "{out}"
        );
        assert!(out.contains("nodes: 2"), "{out}");
    }

    #[test]
    fn the_report_names_the_model_of_a_real_embedder_and_not_one_for_a_mock() {
        // Arrange
        let mut local = config();
        local.embedder.provider = models::LOCAL_PROVIDER.to_string();

        // Act / Assert
        assert_eq!(embedder_name(&local, false), liam_model::EMBEDDER_MODEL_ID);
        assert_eq!(embedder_name(&config(), false), "the mock embedder");
    }

    #[tokio::test]
    async fn rebuild_refuses_a_store_another_process_holds_and_deletes_nothing() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (database, log_dir) = (dir.path().join("liam.db"), dir.path().join("wal"));
        logged_store(&database, &log_dir).await;
        let before = dump(&database).await;
        let holder = StoreLock::acquire(&database).expect("take the lock");

        // Act
        let (code, out, err) =
            run_rebuild(dir.path(), &rebuild_of(&database, Some(&log_dir))).await;

        // Assert
        assert_ne!(code, 0);
        assert!(err.contains("lock"), "{err}");
        assert!(err.contains("stop liamd, then rerun"), "{err}");
        assert!(out.is_empty(), "{out}");
        drop(holder);
        assert_eq!(dump(&database).await, before);
    }

    /// Records, while it embeds, whether the store lock was still free.
    struct LockProbe {
        database: PathBuf,
        embedded: AtomicUsize,
        lock_was_free: AtomicUsize,
    }

    #[async_trait]
    impl ContentEmbedder for LockProbe {
        async fn embed(&self, _text: &str) -> Result<Vec<f32>, EmbedError> {
            self.embedded.fetch_add(1, Ordering::SeqCst);
            if StoreLock::acquire(&self.database).is_ok() {
                self.lock_was_free.fetch_add(1, Ordering::SeqCst);
            }
            Ok(vec![0.5; DIMS])
        }
    }

    #[tokio::test]
    async fn rebuild_holds_the_store_lock_while_it_embeds() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (database, log_dir) = (dir.path().join("liam.db"), dir.path().join("wal"));
        logged_store(&database, &log_dir).await;
        let probe = Arc::new(LockProbe {
            database: database.clone(),
            embedded: AtomicUsize::new(0),
            lock_was_free: AtomicUsize::new(0),
        });
        let injected = Arc::clone(&probe);

        // Act
        let (code, _out, err) = run_with(
            &rebuild_of(&database, Some(&log_dir)),
            &config_file(dir.path()),
            move |_| Ok(injected),
        )
        .await;

        // Assert
        assert_eq!(code, 0, "stderr: {err}");
        assert_eq!(probe.embedded.load(Ordering::SeqCst), 2);
        assert_eq!(probe.lock_was_free.load(Ordering::SeqCst), 0);
    }

    struct FailingEmbedder;

    #[async_trait]
    impl ContentEmbedder for FailingEmbedder {
        async fn embed(&self, _text: &str) -> Result<Vec<f32>, EmbedError> {
            Err("no model loaded".into())
        }
    }

    #[tokio::test]
    async fn rebuild_exits_non_zero_and_names_the_first_reason_when_embeddings_fail() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (database, log_dir) = (dir.path().join("liam.db"), dir.path().join("wal"));
        logged_store(&database, &log_dir).await;

        // Act
        let (code, out, err) = run_with(
            &rebuild_of(&database, Some(&log_dir)),
            &config_file(dir.path()),
            |_| Ok(Arc::new(FailingEmbedder)),
        )
        .await;

        // Assert: the rows are restored and reported, and the run says it is incomplete
        assert_eq!(code, 1);
        assert!(
            out.contains(
                "0 nodes and summaries with the mock embedder at 8 dimensions, 2 failed, 0 pending"
            ),
            "{out}"
        );
        assert!(
            err.contains("2 node embeddings failed (no model loaded)"),
            "{err}"
        );
        assert!(err.contains("rerun"), "{err}");
    }

    #[tokio::test]
    async fn rebuild_refuses_before_any_change_when_the_embedder_cannot_be_built() {
        // Arrange: a store that already has its vectors
        let dir = tempfile::tempdir().unwrap();
        let (database, log_dir) = (dir.path().join("liam.db"), dir.path().join("wal"));
        logged_store(&database, &log_dir).await;
        let args = rebuild_of(&database, Some(&log_dir));
        assert_eq!(run_rebuild(dir.path(), &args).await.0, 0);
        let before = dump(&database).await;

        // Act
        let (code, out, err) = run_with(&args, &config_file(dir.path()), |_| {
            Err(anyhow::anyhow!("model files are missing"))
        })
        .await;

        // Assert: nothing was deleted, vectors included
        assert_ne!(code, 0);
        assert!(err.contains("model files are missing"), "{err}");
        assert!(err.contains("liam setup"), "{err}");
        assert!(err.contains("Nothing was changed"), "{err}");
        assert!(out.is_empty(), "{out}");
        assert_eq!(dump(&database).await, before);
        assert_eq!(nodes_without_vectors(&database).await, 0);
    }

    fn recorded_fingerprint(database: &Path) -> String {
        std::fs::read_to_string(embedder_fingerprint::fingerprint_path_for(database)).unwrap()
    }

    #[tokio::test]
    async fn a_successful_rebuild_records_the_fingerprint_of_the_config_it_embedded_with() {
        // Arrange: a store whose record is for another embedder
        let dir = tempfile::tempdir().unwrap();
        let (database, log_dir) = (dir.path().join("liam.db"), dir.path().join("wal"));
        logged_store(&database, &log_dir).await;
        let mut old = EmbedderFingerprint::from_config(&config());
        old.model = "previous-model".to_string();
        embedder_fingerprint::record(&database, &old).unwrap();

        // Act
        let (code, _out, err) =
            run_rebuild(dir.path(), &rebuild_of(&database, Some(&log_dir))).await;

        // Assert: the next daemon start finds nothing to refuse or to record
        assert_eq!(code, 0, "stderr: {err}");
        let pending =
            embedder_fingerprint::verify(&database, &EmbedderFingerprint::from_config(&config()))
                .expect("the rebuilt store must pass the fingerprint check");
        assert!(pending.is_none());
    }

    #[tokio::test]
    async fn a_rebuild_with_failed_embeddings_leaves_the_fingerprint_alone() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (database, log_dir) = (dir.path().join("liam.db"), dir.path().join("wal"));
        logged_store(&database, &log_dir).await;
        let mut old = EmbedderFingerprint::from_config(&config());
        old.model = "previous-model".to_string();
        embedder_fingerprint::record(&database, &old).unwrap();
        let before = recorded_fingerprint(&database);

        // Act
        let (code, _out, _err) = run_with(
            &rebuild_of(&database, Some(&log_dir)),
            &config_file(dir.path()),
            |_| Ok(Arc::new(FailingEmbedder)),
        )
        .await;

        // Assert
        assert_eq!(code, 1);
        assert_eq!(recorded_fingerprint(&database), before);
    }

    /// A config for a model-free store.
    fn none_config() -> Config {
        let mut config = config();
        config.embedder.provider = models::NONE_PROVIDER.to_string();
        config
    }

    /// Every vector row as stored, in node order, for a byte level comparison.
    async fn vector_dump(database: &Path) -> String {
        let backend = DefaultBackend::open(database.to_str().unwrap(), 1)
            .await
            .expect("open the database");
        let rows = backend
            .query(
                "SELECT node_id, embedding FROM node_vectors ORDER BY node_id",
                &[],
            )
            .await
            .unwrap();
        format!("{rows:?}")
    }

    /// A rebuild under the none provider, whose embedder must never be built.
    async fn run_model_free(dir: &Path, args: &RebuildArgs) -> (i32, String, String) {
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let code = rebuild(
            args,
            &none_config(),
            &config_file(dir),
            |_| -> anyhow::Result<Arc<dyn ContentEmbedder>> {
                panic!("a model-free rebuild builds no embedder")
            },
            &mut out,
            &mut err,
        )
        .await;
        (
            code,
            String::from_utf8(out).unwrap(),
            String::from_utf8(err).unwrap(),
        )
    }

    /// A logged store whose nodes were embedded by a mock rebuild, which also
    /// records the fingerprint.
    async fn embedded_store(dir: &Path) -> (PathBuf, PathBuf) {
        let (database, log_dir) = (dir.join("liam.db"), dir.join("wal"));
        logged_store(&database, &log_dir).await;
        let (code, _out, err) = run_rebuild(dir, &rebuild_of(&database, Some(&log_dir))).await;
        assert_eq!(code, 0, "stderr: {err}");
        (database, log_dir)
    }

    #[tokio::test]
    async fn a_model_free_rebuild_builds_no_embedder_and_leaves_vectors_and_sidecar_alone() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let (database, log_dir) = embedded_store(dir.path()).await;
        let vectors = vector_dump(&database).await;
        let sidecar = std::fs::read(embedder_fingerprint::fingerprint_path_for(&database)).unwrap();

        // Act
        let (code, out, err) =
            run_model_free(dir.path(), &rebuild_of(&database, Some(&log_dir))).await;

        // Assert
        assert_eq!(code, 0, "stderr: {err}");
        assert_eq!(vector_dump(&database).await, vectors);
        assert_eq!(
            std::fs::read(embedder_fingerprint::fingerprint_path_for(&database)).unwrap(),
            sidecar
        );
        assert!(
            out.contains("embeddings: model-free, kept 2 vectors, 0 pending"),
            "{out}"
        );
        assert_lock_released(&database);
    }

    #[tokio::test]
    async fn a_model_free_rebuild_with_force_removes_the_vector_of_an_unlogged_node() {
        // Arrange: an unlogged node that has a vector of its own
        let dir = tempfile::tempdir().unwrap();
        let (database, log_dir) = embedded_store(dir.path()).await;
        let vectors = vector_dump(&database).await;
        let orphan = DefaultGraph::open(database.to_str().unwrap(), GraphConfig::new(DIMS))
            .await
            .unwrap()
            .with_embedder(
                models::build_embedder(&config())
                    .map(|e| Arc::new(StoreEmbedder(e)))
                    .unwrap(),
            );
        orphan
            .insert(NewNode::now("fact", "label", "unlogged"))
            .await
            .unwrap();
        orphan.reembed_missing().await.unwrap();
        assert_ne!(vector_dump(&database).await, vectors);
        drop(orphan);
        let args = RebuildArgs {
            force: true,
            ..rebuild_of(&database, Some(&log_dir))
        };

        // Act
        let (code, _out, err) = run_model_free(dir.path(), &args).await;

        // Assert
        assert_eq!(code, 0, "stderr: {err}");
        assert_eq!(vector_dump(&database).await, vectors);
    }

    #[tokio::test]
    async fn a_rebuild_to_another_dimension_resizes_the_vector_table() {
        // Arrange: a store embedded at 8 dimensions, rebuilt for 16
        let dir = tempfile::tempdir().unwrap();
        let (database, log_dir) = (dir.path().join("liam.db"), dir.path().join("wal"));
        logged_store(&database, &log_dir).await;
        let wider = Config {
            embedding_dims: 2 * DIMS,
            ..config()
        };

        // Act
        let (code, _out, err) =
            run_with_config(&wider, dir.path(), &rebuild_of(&database, Some(&log_dir))).await;

        // Assert: the table is created at the new width and every node has a vector in it
        assert_eq!(code, 0, "stderr: {err}");
        let backend = DefaultBackend::open(database.to_str().unwrap(), 1)
            .await
            .unwrap();
        let ddl = backend
            .query(
                "SELECT sql FROM sqlite_master WHERE name = 'node_vectors'",
                &[],
            )
            .await
            .unwrap();
        assert!(
            format!("{ddl:?}").contains("F32_BLOB(16)"),
            "node_vectors keeps its old width: {ddl:?}"
        );
        let stored = backend
            .query("SELECT count(*) FROM node_vectors", &[])
            .await
            .unwrap();
        assert_eq!(stored[0].get_i64(0).unwrap(), 2);
    }

    #[tokio::test]
    async fn rebuild_refuses_a_missing_config_file_before_it_touches_anything() {
        // Arrange: a config path that does not exist, so the built-in defaults
        // would choose the embedder
        let dir = tempfile::tempdir().unwrap();
        let (database, log_dir) = (dir.path().join("liam.db"), dir.path().join("wal"));
        logged_store(&database, &log_dir).await;
        let before = dump(&database).await;
        let missing = dir.path().join("no-such.toml");

        // Act
        let (code, out, err) = run_with(
            &rebuild_of(&database, Some(&log_dir)),
            &missing,
            store_embedder,
        )
        .await;

        // Assert
        assert_ne!(code, 0);
        assert!(err.contains("no-such.toml"), "{err}");
        assert!(err.contains("--config"), "{err}");
        assert!(err.contains("LIAM_CONFIG"), "{err}");
        assert!(out.is_empty(), "{out}");
        assert!(!dir.path().join("liam.db.lock").exists());
        assert_eq!(dump(&database).await, before);
    }

    #[tokio::test]
    async fn rebuild_refuses_a_missing_log_directory_and_creates_nothing() {
        // Arrange: a database path in a directory that does not exist either
        let dir = tempfile::tempdir().unwrap();
        let database = dir.path().join("fresh").join("liam.db");
        let missing = dir.path().join("no-such-log");

        // Act
        let (code, _out, err) =
            run_rebuild(dir.path(), &rebuild_of(&database, Some(&missing))).await;

        // Assert
        assert_ne!(code, 0);
        assert!(err.contains("no-such-log"), "{err}");
        assert!(!missing.exists());
        assert!(!dir.path().join("fresh").exists());
    }

    #[tokio::test]
    async fn rebuild_refuses_a_directory_that_is_not_a_log_and_leaves_it_as_it_was() {
        // Arrange: a directory with something in it and no log manifest
        let dir = tempfile::tempdir().unwrap();
        let (database, plain) = (dir.path().join("liam.db"), dir.path().join("plain"));
        std::fs::create_dir(&plain).unwrap();
        std::fs::write(plain.join("notes.txt"), "keep").unwrap();

        // Act
        let (code, _out, err) = run_rebuild(dir.path(), &rebuild_of(&database, Some(&plain))).await;

        // Assert: refused, and neither the directory nor the database was created into
        assert_ne!(code, 0);
        assert!(err.contains("not an event log"), "{err}");
        let names: Vec<_> = std::fs::read_dir(&plain)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(names, ["notes.txt"]);
        assert!(!database.exists());
    }

    #[tokio::test]
    async fn rebuild_refuses_a_log_with_no_records_instead_of_rebuilding_an_empty_store() {
        // Arrange: a log that was opened and never written to
        let dir = tempfile::tempdir().unwrap();
        let (database, empty) = (dir.path().join("liam.db"), dir.path().join("empty-log"));
        drop(log_at(&empty));

        // Act
        let (code, out, err) = run_rebuild(dir.path(), &rebuild_of(&database, Some(&empty))).await;

        // Assert
        assert_ne!(code, 0);
        assert!(err.contains("no records"), "{err}");
        assert!(out.is_empty(), "{out}");
        assert!(!database.exists());
    }

    #[tokio::test]
    async fn rebuild_with_the_store_locked_and_no_database_creates_no_database() {
        // Arrange: a log to rebuild from, a database that does not exist, and a lock on it
        let dir = tempfile::tempdir().unwrap();
        let log_dir = dir.path().join("wal");
        logged_store(&dir.path().join("other.db"), &log_dir).await;
        let database = dir.path().join("liam.db");
        let _holder = StoreLock::acquire(&database).expect("take the lock");

        // Act
        let (code, _out, _err) =
            run_rebuild(dir.path(), &rebuild_of(&database, Some(&log_dir))).await;

        // Assert
        assert_ne!(code, 0);
        assert!(!database.exists());
    }

    /// The command line refuses an empty log before the store sees it, so this
    /// drives the core to pin what the store's own refusal turns into.
    #[tokio::test]
    async fn a_forced_rebuild_from_an_empty_log_deletes_nothing() {
        // Arrange: rows no log records, and a log with no records
        let dir = tempfile::tempdir().unwrap();
        let database = dir.path().join("liam.db");
        insert_without_the_log(&database, "unlogged").await;
        let before = dump(&database).await;
        let empty = log_at(&dir.path().join("empty-log"));

        // Act
        let result = replay_log(
            &database,
            DIMS,
            empty,
            Some(store_embedder(&config()).unwrap()),
            true,
            &mut Vec::new(),
        )
        .await;

        // Assert
        let message = format!("{:#}", result.expect_err("the wipe must be refused"));
        assert!(message.contains("nothing was changed"), "{message}");
        assert!(message.contains("log is empty"), "{message}");
        assert_eq!(dump(&database).await, before);
    }

    #[tokio::test]
    async fn rebuild_with_force_still_refuses_to_wipe_a_database_for_another_log() {
        // Arrange: a populated store and the directory of a different, populated log
        let dir = tempfile::tempdir().unwrap();
        let (database, log_dir) = (dir.path().join("liam.db"), dir.path().join("wal"));
        logged_store(&database, &log_dir).await;
        let before = dump(&database).await;
        let other = dir.path().join("other-log");
        logged_store(&dir.path().join("other.db"), &other).await;
        let args = RebuildArgs {
            force: true,
            ..rebuild_of(&database, Some(&other))
        };

        // Act
        let (code, out, err) = run_rebuild(dir.path(), &args).await;

        // Assert: the replacing rebuild is refused and the database is as it was
        assert_ne!(code, 0);
        assert!(err.contains("belongs to log"), "{err}");
        assert!(err.contains("nothing was changed"), "{err}");
        assert!(out.is_empty(), "{out}");
        assert_eq!(dump(&database).await, before);
    }

    #[test]
    fn only_a_failure_after_the_reset_says_the_database_may_hold_a_partial_rebuild() {
        // Arrange
        let before_the_reset = [
            StoreError::EmptyLogWouldWipe {
                rows_unknown_to_log: 1,
            },
            StoreError::CorruptLogState("log_cursor holds the offset -1".into()),
        ];

        // Act
        let after_replay = format!(
            "{:#}",
            explain_refusal(StoreError::Backend("disk full".into()))
        );
        let unverified = format!(
            "{:#}",
            explain_refusal(StoreError::RebuildMismatch {
                against: MismatchSource::Log,
                expected: 3,
                found: 2,
                missing: 1,
                unexpected: 0,
            })
        );

        // Assert
        for refused in before_the_reset {
            let message = format!("{:#}", explain_refusal(refused));
            assert!(message.contains("nothing was changed"), "{message}");
            assert!(!message.contains("partial"), "{message}");
        }
        assert!(after_replay.contains("partial rebuild"), "{after_replay}");
        assert!(
            unverified.contains("restore the missing log segments"),
            "{unverified}"
        );
        assert!(!unverified.contains("nothing was changed"), "{unverified}");
        assert!(!unverified.contains("--force"), "{unverified}");
    }

    /// A torn final record was never acknowledged, so the log's own open drops it
    /// and the command has nothing to report: no quarantine, no failure.
    #[tokio::test]
    async fn rebuild_drops_a_torn_last_record_without_reporting_it() {
        // Arrange: the last record of the last segment is cut short
        let dir = tempfile::tempdir().unwrap();
        let (database, log_dir) = (dir.path().join("liam.db"), dir.path().join("wal"));
        logged_store(&database, &log_dir).await;
        let segment = log_dir.join("00000000000000000000.wal");
        let length = segment.metadata().unwrap().len();
        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(&segment)
            .unwrap();
        file.set_len(length - 5).unwrap();
        delete_database(dir.path());

        // Act
        let (code, out, _err) =
            run_rebuild(dir.path(), &rebuild_of(&database, Some(&log_dir))).await;

        // Assert: the supersede in the torn record is gone, and the run says nothing of it
        assert_eq!(code, 0);
        assert!(out.contains("nodes: 2\nedges: 1\n"), "{out}");
        assert!(
            out.contains("events: 3 applied, 0 voided, 0 quarantined"),
            "{out}"
        );
    }
}
