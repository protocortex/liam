// SPDX-License-Identifier: Apache-2.0
//! `liamd` as a supervisor or a person runs it: the real binary on mock models
//! in a scratch directory, so the exit code and the text are the shipped ones.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, ExitStatus, Output, Stdio};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const FAILURE_EXIT: i32 = 1;
const READY_LINE: &str = "socket listener started";
const SHUTDOWN_LINE: &str = "shutting down";
const SOCKET_NAME: &str = "s.sock";
/// How long a spawned `liamd` may live before a wait on it kills it, and how
/// long a reply may take, so no wait can hang the test run.
const CHILD_DEADLINE: Duration = Duration::from_secs(60);
/// How often a wait for the child to end looks at it again.
const EXIT_POLL: Duration = Duration::from_millis(20);
/// How long a daemon may take to log that it listens.
const READY_DEADLINE: Duration = Duration::from_secs(30);
/// Prefix of the scratch directories, kept short for the socket path limit.
const SCRATCH_PREFIX: &str = "liam-it-";
/// Short base for the scratch directories: a socket path inside the system
/// temp directory can pass the address length limit on macOS.
const SCRATCH_BASE: &str = "/tmp";
const INITIALIZE: &str = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"liamd-test","version":"0"}}}"#;
const INITIALIZED_NOTIFICATION: &str = r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;
const LIST_TOOLS: &str = r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#;

/// A scratch directory with a config file, removed when dropped.
struct Scratch(tempfile::TempDir);

impl Scratch {
    fn new() -> Self {
        Self::with_config("")
    }

    /// `extra` is appended to the config, for the tables it opens.
    fn with_config(extra: &str) -> Self {
        let dir = tempfile::Builder::new()
            .prefix(SCRATCH_PREFIX)
            .tempdir_in(SCRATCH_BASE)
            .expect("create the scratch directory");
        std::fs::write(
            dir.path().join("liam.toml"),
            format!(
                "embedding_dims = 8\ndatabase_path = \"{0}/liam.db\"\n\
                 socket_path = \"{0}/{SOCKET_NAME}\"\nlog_filter = \"info\"\nlog_file = \"\"\n\
                 [encryption]\nmaster_key = \"file\"\nkey_file = \"{0}/master.key\"\n{extra}",
                dir.path().display()
            ),
        )
        .unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        self.0.path()
    }

    fn liamd(&self, args: &[&str]) -> Command {
        self.liamd_with_config("liam.toml", args)
    }

    fn liamd_with_config(&self, config: &str, args: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_liamd"));
        command
            .args(["--config", config])
            .args(args)
            .current_dir(self.path())
            .env("HOME", self.path())
            .env_remove("LIAM_CONFIG")
            .stdin(Stdio::null());
        command
    }

    /// Runs `liamd` to its end, bounded by [`CHILD_DEADLINE`].
    fn run(&self, args: &[&str]) -> Output {
        self.run_command(self.liamd(args))
    }

    fn run_command(&self, mut command: Command) -> Output {
        let mut child = Running::spawn(command.stdout(Stdio::piped()));
        let mut stdout = child.child.stdout.take().expect("piped stdout");
        let collected = std::thread::spawn(move || {
            let mut bytes = Vec::new();
            let _ = stdout.read_to_end(&mut bytes);
            bytes
        });
        let status = child.wait();
        Output {
            status,
            stdout: collected.join().expect("stdout reader thread"),
            stderr: child.log.text().into_bytes(),
        }
    }
}

/// What a child's stderr said so far, and whether it has ended.
#[derive(Default)]
struct LogState {
    text: String,
    ended: bool,
}

/// The child's stderr, read on its own thread so a full pipe never blocks it
/// and a test can wait for a line with a deadline.
#[derive(Clone, Default)]
struct Log(Arc<(Mutex<LogState>, Condvar)>);

impl Log {
    fn text(&self) -> String {
        self.0 .0.lock().unwrap().text.clone()
    }

    /// Waits until the log holds `needle`; the error is the log so far.
    fn wait_for(&self, needle: &str, deadline: Duration) -> Result<(), String> {
        let (lock, changed) = &*self.0;
        let (state, _) = changed
            .wait_timeout_while(lock.lock().unwrap(), deadline, |state| {
                !state.text.contains(needle) && !state.ended
            })
            .unwrap();
        if state.text.contains(needle) {
            Ok(())
        } else {
            Err(state.text.clone())
        }
    }
}

/// A spawned `liamd` that is killed and reaped on every exit path, and by
/// [`Running::wait`] once [`CHILD_DEADLINE`] passes.
struct Running {
    child: Child,
    log: Log,
    reader: Option<JoinHandle<()>>,
}

impl Running {
    fn spawn(command: &mut Command) -> Self {
        let mut child = command.stderr(Stdio::piped()).spawn().expect("start liamd");
        let log = Log::default();
        let stderr = child.stderr.take().expect("piped stderr");
        let reader_log = log.clone();
        let reader = std::thread::spawn(move || {
            let (lock, changed) = &*reader_log.0;
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                let mut state = lock.lock().unwrap();
                state.text.push_str(&line);
                state.text.push('\n');
                changed.notify_all();
            }
            lock.lock().unwrap().ended = true;
            changed.notify_all();
        });
        Self {
            child,
            log,
            reader: Some(reader),
        }
    }

    /// Waits for the child to end. A child still running at the deadline is
    /// killed and reaped, and that fails the test with its log.
    fn wait(&mut self) -> ExitStatus {
        let deadline = Instant::now() + CHILD_DEADLINE;
        let status = loop {
            if let Some(status) = self.child.try_wait().expect("poll liamd") {
                break status;
            }
            if Instant::now() >= deadline {
                self.kill_and_reap();
                panic!(
                    "liamd was still running after {CHILD_DEADLINE:?} and was killed:\n{}",
                    self.log.text()
                );
            }
            std::thread::park_timeout(EXIT_POLL);
        };
        if let Some(reader) = self.reader.take() {
            reader.join().expect("log reader thread");
        }
        status
    }

    fn kill_and_reap(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }

    fn pid(&self) -> libc::pid_t {
        self.child.id() as libc::pid_t
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        self.kill_and_reap();
    }
}

/// The client side of an MCP session over a child's piped stdin and stdout.
struct Session {
    to_server: ChildStdin,
    replies: mpsc::Receiver<String>,
    log: Log,
}

impl Session {
    fn over(running: &mut Running) -> Self {
        let stdout = running.child.stdout.take().expect("piped stdout");
        let (send, replies) = mpsc::channel();
        // Ends when the child closes stdout, which `Running` ensures on drop.
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                if send.send(line).is_err() {
                    break;
                }
            }
        });
        Self {
            to_server: running.child.stdin.take().expect("piped stdin"),
            replies,
            log: running.log.clone(),
        }
    }

    /// Sends a request and returns the one line that answers it, or fails
    /// with the daemon log when none comes within [`CHILD_DEADLINE`].
    fn request(&mut self, message: &str) -> String {
        self.notify(message);
        match self.replies.recv_timeout(CHILD_DEADLINE) {
            Ok(line) => line,
            Err(error) => panic!(
                "no reply to {message} ({error}); the daemon log:\n{}",
                self.log.text()
            ),
        }
    }

    fn notify(&mut self, message: &str) {
        writeln!(self.to_server, "{message}").expect("write a message");
    }

    /// Opens the session and returns what `tools/list` says.
    fn open_and_list_tools(&mut self) -> (String, String) {
        let initialized = self.request(INITIALIZE);
        self.notify(INITIALIZED_NOTIFICATION);
        (initialized, self.request(LIST_TOOLS))
    }
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

#[test]
fn delete_status_with_no_jobs_says_so_and_exits_zero() {
    // Arrange
    let scratch = Scratch::new();

    // Act
    let output = scratch.run(&["delete", "--status"]);

    // Assert
    assert!(output.status.success(), "{}", text(&output.stderr));
    assert_eq!(text(&output.stdout).trim(), "no delete jobs");
}

#[test]
fn the_proxy_without_a_daemon_says_where_it_looked_and_how_to_start_one() {
    // Arrange
    let scratch = Scratch::new();

    // Act
    let output = scratch.run(&["proxy"]);

    // Assert
    let stderr = text(&output.stderr);
    assert_eq!(output.status.code(), Some(FAILURE_EXIT));
    assert!(
        stderr.contains(&format!(
            "no liam daemon is listening at {}",
            scratch.path().join(SOCKET_NAME).display()
        )),
        "{stderr}"
    );
    assert!(stderr.contains("Start one with `liamd serve`"), "{stderr}");
}

#[test]
fn a_stdio_session_closed_before_it_starts_is_an_error() {
    // Arrange
    let scratch = Scratch::new();

    // Act
    let output = scratch.run(&[]);

    // Assert
    assert_eq!(output.status.code(), Some(FAILURE_EXIT));
    assert!(
        text(&output.stderr).contains("connection closed: initialize request"),
        "{}",
        text(&output.stderr)
    );
}

/// A `liamd serve` that has logged that it listens.
struct Daemon(Running);

impl Daemon {
    fn start(scratch: &Scratch) -> Self {
        let process = Running::spawn(&mut scratch.liamd(&["serve"]));
        if let Err(seen) = process.log.wait_for(READY_LINE, READY_DEADLINE) {
            panic!("the daemon did not listen within {READY_DEADLINE:?}:\n{seen}");
        }
        assert!(scratch.path().join(SOCKET_NAME).exists());
        Self(process)
    }

    /// Sends SIGTERM and returns the exit status with the whole log.
    fn stop_with_sigterm(&mut self) -> (ExitStatus, String) {
        // SAFETY: the pid is that of a child this test has not yet reaped.
        let sent = unsafe { libc::kill(self.0.pid(), libc::SIGTERM) };
        assert_eq!(sent, 0);
        let status = self.0.wait();
        (status, self.0.log.text())
    }
}

/// Starts `liamd serve` in `scratch`, stops it with SIGTERM once it listens,
/// and checks the orderly exit.
fn serve_then_stop_with_sigterm(scratch: &Scratch) {
    // Arrange
    let mut daemon = Daemon::start(scratch);

    // Act
    let (status, rest) = daemon.stop_with_sigterm();

    // Assert
    assert!(status.success(), "{status:?}\n{rest}");
    assert!(rest.contains(SHUTDOWN_LINE), "{rest}");
    assert!(
        !scratch.path().join(SOCKET_NAME).exists(),
        "the socket is removed"
    );
}

/// The smallest log the stop must clear, so the test is not satisfied by a
/// log that was small to begin with.
const LARGE_WAL_BYTES: u64 = 64 * 1024 * 1024;
const FILLER_ROWS: usize = 64;
const FILLER_ROW_BYTES: i64 = 1024 * 1024;
/// How long the daemon may take from SIGTERM to exit with its log emptied.
const STOP_DEADLINE: Duration = Duration::from_secs(30);

/// Grows the daemon's log past [`LARGE_WAL_BYTES`] from a second connection
/// that never checkpoints. The connection is returned open: the last one to
/// close would checkpoint the log away before the daemon is stopped.
fn grow_the_wal(database: &Path) -> libsql::Connection {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    runtime.block_on(async {
        let db = libsql::Builder::new_local(database).build().await.unwrap();
        let conn = db.connect().unwrap();
        conn.query("PRAGMA wal_autocheckpoint = 0", ())
            .await
            .unwrap();
        conn.execute("CREATE TABLE wal_filler (blob BLOB)", ())
            .await
            .unwrap();
        for _ in 0..FILLER_ROWS {
            conn.execute(
                "INSERT INTO wal_filler (blob) VALUES (zeroblob(?1))",
                [FILLER_ROW_BYTES],
            )
            .await
            .unwrap();
        }
        conn
    })
}

#[test]
fn a_daemon_stopped_with_sigterm_leaves_the_write_ahead_log_empty() {
    // Arrange
    let scratch = Scratch::new();
    let mut daemon = Daemon::start(&scratch);
    let database = scratch.path().join("liam.db");
    let wal = scratch.path().join("liam.db-wal");
    let _writer = grow_the_wal(&database);
    assert!(
        std::fs::metadata(&wal).unwrap().len() >= LARGE_WAL_BYTES,
        "precondition: the log is large"
    );

    // Act
    let started = Instant::now();
    let (status, rest) = daemon.stop_with_sigterm();

    // Assert
    assert!(status.success(), "{status:?}\n{rest}");
    assert!(started.elapsed() < STOP_DEADLINE, "{rest}");
    assert_eq!(std::fs::metadata(&wal).map(|m| m.len()).unwrap_or(0), 0);
}

/// Opens a read transaction that has read the database and leaves it open, so
/// the log cannot be restarted while it lives.
fn hold_a_read_transaction(database: &Path) -> libsql::Connection {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    runtime.block_on(async {
        let db = libsql::Builder::new_local(database).build().await.unwrap();
        let conn = db.connect().unwrap();
        conn.execute("BEGIN", ()).await.unwrap();
        let mut rows = conn
            .query("SELECT count(*) FROM wal_filler", ())
            .await
            .unwrap();
        rows.next().await.unwrap();
        conn
    })
}

/// The stop makes up to this much of the SIGTERM-to-exit time when a reader
/// never lets go: the other stop deadlines plus the truncation deadline.
const BUSY_STOP_DEADLINE: Duration = Duration::from_secs(15);
const TRUNCATE_FAILED_WARNING: &str = "write-ahead log";

#[test]
fn a_daemon_stopped_while_a_reader_holds_the_log_exits_within_the_stop_deadlines() {
    // Arrange
    let scratch = Scratch::new();
    let mut daemon = Daemon::start(&scratch);
    let database = scratch.path().join("liam.db");
    let _writer = grow_the_wal(&database);
    let _reader = hold_a_read_transaction(&database);

    // Act
    let started = Instant::now();
    let (status, rest) = daemon.stop_with_sigterm();

    // Assert
    assert!(status.success(), "{status:?}\n{rest}");
    assert!(started.elapsed() < BUSY_STOP_DEADLINE, "{rest}");
    assert!(
        rest.contains(&format!(
            "could not empty the {TRUNCATE_FAILED_WARNING} at stop"
        )) || rest.contains(&format!("emptying the {TRUNCATE_FAILED_WARNING} timed out")),
        "{rest}"
    );
}

#[test]
fn a_serving_daemon_stops_cleanly_on_sigterm_and_removes_its_socket() {
    serve_then_stop_with_sigterm(&Scratch::new());
}

#[test]
fn a_daemon_with_tiering_also_stops_cleanly() {
    let scratch = Scratch::with_config("[tiering]\nenabled = true\n");

    serve_then_stop_with_sigterm(&scratch);
}

#[test]
fn a_daemon_started_on_an_old_config_with_an_llm_section_stops_cleanly() {
    // The removed `[llm]` section must not stop the daemon: it is ignored with
    // a warning.
    let scratch = Scratch::with_config("[llm]\nprovider = \"local\"\nwarmup = true\n");

    serve_then_stop_with_sigterm(&scratch);
}

#[test]
fn a_client_behind_the_proxy_can_list_the_daemons_tools() {
    // Arrange
    let scratch = Scratch::new();
    let mut daemon = Daemon::start(&scratch);
    let mut proxy = Running::spawn(
        scratch
            .liamd(&["proxy"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped()),
    );
    let mut session = Session::over(&mut proxy);

    // Act
    let (initialized, tools) = session.open_and_list_tools();

    // Assert
    assert!(initialized.contains("\"serverInfo\""), "{initialized}");
    assert!(tools.contains("\"name\":\"remember\""), "{tools}");
    assert!(tools.contains("\"name\":\"recall\""), "{tools}");
    drop(session);
    let proxy_status = proxy.wait();
    let (status, _) = daemon.stop_with_sigterm();
    assert!(proxy_status.success(), "{proxy_status:?}");
    assert!(status.success(), "{status:?}");
}

// The built-in default provider is `local`, which a build without `onnx`
// refuses before it gets as far as the log this test plants.
#[cfg(feature = "onnx")]
#[test]
fn a_config_file_that_does_not_exist_is_said_to_mean_mock_models() {
    // Arrange
    let scratch = Scratch::new();
    // Built-in defaults would seal the log under the real keychain, so the log
    // directory holds a stray file: the start is refused before any key is
    // read, and no run of this test can open the real keychain.
    let log_dir = scratch.path().join(".liam").join("data").join("log");
    std::fs::create_dir_all(&log_dir).unwrap();
    std::fs::write(log_dir.join("stray"), b"not a log").unwrap();

    // Act
    let output = scratch.run_command(scratch.liamd_with_config("absent.toml", &[]));

    // Assert
    let stderr = text(&output.stderr);
    assert!(!output.status.success(), "{stderr}");
    assert!(stderr.contains("not an event log"), "{stderr}");
    let logged =
        std::fs::read_to_string(scratch.path().join(".liam").join("logs").join("liamd.log"))
            .expect("the default log file");
    assert!(logged.contains("no config file at"), "{logged}");
    assert!(
        logged.contains("so liamd runs with the built-in default config"),
        "{logged}"
    );
}

#[test]
fn a_stdio_session_lists_the_tools_and_ends_when_the_client_closes_its_input() {
    // Arrange
    let scratch = Scratch::new();
    let mut daemon = Running::spawn(
        scratch
            .liamd(&[])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped()),
    );
    let mut session = Session::over(&mut daemon);

    // Act
    let (initialized, tools) = session.open_and_list_tools();
    drop(session);
    let status = daemon.wait();

    // Assert
    assert!(initialized.contains("\"serverInfo\""), "{initialized}");
    assert!(tools.contains("\"name\":\"remember\""), "{tools}");
    assert!(status.success(), "{status:?}");
}

#[test]
fn a_stdio_session_stops_cleanly_on_sigterm() {
    // Arrange
    let scratch = Scratch::new();
    let mut daemon = Running::spawn(
        scratch
            .liamd(&[])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped()),
    );
    let mut session = Session::over(&mut daemon);
    session.open_and_list_tools();

    // Act
    // SAFETY: the pid is that of a child this test has not yet reaped.
    let sent = unsafe { libc::kill(daemon.pid(), libc::SIGTERM) };
    assert_eq!(sent, 0);
    let status = daemon.wait();

    // Assert
    let log = daemon.log.text();
    assert!(status.success(), "{status:?}\n{log}");
    assert!(log.contains(SHUTDOWN_LINE), "{log}");
    drop(session);
}

/// Where the model-free tests point the model cache, so a download would
/// leave files there.
const SCRATCH_MODELS_DIR: &str = "models";
// Copied from the start messages in main.rs; keep them in step.
const DOWNLOADING_LINE: &str =
    "the arctic model is downloading and recall runs keyword-only until it finishes";
const MODEL_FREE_LINE: &str = "the model-free profile is active: embedder.provider is none, so no \
     embedding model is loaded or downloaded";

/// A config that asks for `provider`, `profile` and a model cache inside the
/// scratch directory, which `HOME` also points at.
fn embedder_section(provider: &str, profile: &str) -> String {
    format!(
        "[embedder]\nprovider = \"{provider}\"\nprofile = \"{profile}\"\n\
         cache_dir = \"~/{SCRATCH_MODELS_DIR}\"\n"
    )
}

#[test]
fn a_model_free_daemon_is_ready_answers_tools_and_downloads_nothing() {
    // Arrange
    let scratch = Scratch::with_config(&embedder_section("none", "model-free"));
    let mut daemon = Daemon::start(&scratch);
    let mut proxy = Running::spawn(
        scratch
            .liamd(&["proxy"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped()),
    );
    let mut session = Session::over(&mut proxy);

    // Act
    let (_, tools) = session.open_and_list_tools();
    drop(session);
    proxy.wait();
    let (status, log) = daemon.stop_with_sigterm();

    // Assert
    assert!(tools.contains("\"name\":\"recall\""), "{tools}");
    assert!(status.success(), "{status:?}\n{log}");
    let model_free_lines = log.lines().filter(|l| l.contains(MODEL_FREE_LINE)).count();
    assert_eq!(model_free_lines, 1, "{log}");
    assert!(!log.contains(DOWNLOADING_LINE), "{log}");
    let models = scratch.path().join(SCRATCH_MODELS_DIR);
    let downloaded = std::fs::read_dir(&models).is_ok_and(|mut entries| entries.next().is_some());
    assert!(!downloaded, "no model may be downloaded under none");
}

#[test]
fn a_hybrid_daemon_on_the_mock_provider_is_ready() {
    // Arrange
    let scratch = Scratch::with_config(&embedder_section("mock", "hybrid"));

    // Act
    let mut daemon = Daemon::start(&scratch);

    // Assert
    let (status, rest) = daemon.stop_with_sigterm();
    assert!(status.success(), "{status:?}\n{rest}");
}
