// SPDX-License-Identifier: Apache-2.0
//! The launchd implementation of [`ServiceManager`], and the plist it writes.

use std::fmt::Write as _;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::Context;

use super::{Plist, ServiceManager};
use crate::config::{DEFAULT_CONFIG, LIAM_DIR};
use crate::setup::SOCKET_FILE;

/// The launchd job label.
pub const LABEL: &str = "dev.protocortex.liamd";
/// Where Homebrew links the `liam` formula's binaries.
pub const HOMEBREW_BIN_DIR: &str = "/opt/homebrew/opt/liam/bin";
/// The name of the socket in the plist; `liamd` asks launchd for it by name.
pub const SOCKET_NAME: &str = "Listener";
/// 0600 in octal: the socket carries full tool access with no further
/// authentication, so only its owner may connect.
pub const SOCKET_MODE: u32 = 384;
/// Must stay above the daemon's shutdown deadlines, or launchd SIGKILLs a
/// drain that is still writing.
pub const EXIT_TIMEOUT_SECS: u32 = 20;
/// How long one `launchctl` call gets before it is killed.
pub const LAUNCHCTL_TIMEOUT: Duration = Duration::from_secs(30);
/// `launchctl` by absolute path, so a `PATH` entry cannot stand in for it.
pub const LAUNCHCTL: &str = "/bin/launchctl";
/// How often a running command is checked against its deadline.
const POLL: Duration = Duration::from_millis(25);
/// Longer than launchd gives the daemon to exit before it kills it.
const UNLOAD_TIMEOUT: Duration = Duration::from_secs(EXIT_TIMEOUT_SECS as u64 + 5);

impl Plist {
    /// The job for a script install: `liamd` in `bin_dir`, everything else
    /// under `<home>/.liam`.
    pub fn for_home(home: &Path, bin_dir: &Path) -> Self {
        let state = home.join(LIAM_DIR);
        Self {
            program: bin_dir.join("liamd"),
            config: state.join(DEFAULT_CONFIG),
            socket: state.join(SOCKET_FILE),
            boot_log: state.join("logs").join("liamd.boot.log"),
            working_dir: state,
        }
    }

    /// The job for a Homebrew install.
    pub fn homebrew(home: &Path) -> Self {
        Self::for_home(home, Path::new(HOMEBREW_BIN_DIR))
    }
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn path_text(path: &Path) -> String {
    escape(&path.to_string_lossy())
}

/// The plist XML for `plist`. There is deliberately no `KeepAlive`: it makes
/// launchd start the job at bootstrap, defeating on-demand socket activation,
/// and the socket already covers a crash because the next connection starts a
/// fresh daemon. There is no idle-exit key either, because every start loads
/// the embedding model again.
pub fn render(plist: &Plist) -> String {
    let mut xml = String::from(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \
         \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n\
         <plist version=\"1.0\">\n<dict>\n",
    );
    let _ = write!(
        xml,
        "    <key>Label</key>\n    <string>{LABEL}</string>\n\
         \x20   <key>ProgramArguments</key>\n    <array>\n\
         \x20       <string>{program}</string>\n\
         \x20       <string>--config</string>\n\
         \x20       <string>{config}</string>\n\
         \x20       <string>serve</string>\n    </array>\n\
         \x20   <key>WorkingDirectory</key>\n    <string>{working_dir}</string>\n\
         \x20   <key>Sockets</key>\n    <dict>\n\
         \x20       <key>{SOCKET_NAME}</key>\n        <dict>\n\
         \x20           <key>SockPathName</key>\n            <string>{socket}</string>\n\
         \x20           <key>SockPathMode</key>\n            <integer>{SOCKET_MODE}</integer>\n\
         \x20       </dict>\n    </dict>\n\
         \x20   <key>RunAtLoad</key>\n    <false/>\n\
         \x20   <key>StandardErrorPath</key>\n    <string>{boot_log}</string>\n\
         \x20   <key>ProcessType</key>\n    <string>Interactive</string>\n\
         \x20   <key>ExitTimeOut</key>\n    <integer>{EXIT_TIMEOUT_SECS}</integer>\n\
         </dict>\n</plist>\n",
        program = path_text(&plist.program),
        config = path_text(&plist.config),
        working_dir = path_text(&plist.working_dir),
        socket = path_text(&plist.socket),
        boot_log = path_text(&plist.boot_log),
    );
    xml
}

/// Runs an external command with a deadline.
pub trait CommandRunner {
    /// Whether `program` exited successfully. `NotFound` means the program is
    /// not installed; `TimedOut` means it was killed at `timeout`.
    fn run(&self, program: &str, args: &[&str], timeout: Duration) -> io::Result<bool>;
}

/// Runs the real command.
pub struct SystemRunner;

impl CommandRunner for SystemRunner {
    fn run(&self, program: &str, args: &[&str], timeout: Duration) -> io::Result<bool> {
        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(status) = child.try_wait()? {
                return Ok(status.success());
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    format!("{program} did not finish within {timeout:?}"),
                ));
            }
            std::thread::sleep(POLL);
        }
    }
}

/// Manages the job through `launchctl`.
pub struct Launchd<R> {
    runner: R,
    domain: String,
    agents_dir: PathBuf,
}

impl<R: CommandRunner> Launchd<R> {
    /// `domain` is the launchd domain such as `gui/501`; the plist file lives
    /// in `agents_dir`.
    pub fn new(runner: R, domain: String, agents_dir: PathBuf) -> Self {
        Self {
            runner,
            domain,
            agents_dir,
        }
    }

    fn plist_path(&self) -> PathBuf {
        self.agents_dir.join(format!("{LABEL}.plist"))
    }

    fn target(&self) -> String {
        format!("{}/{LABEL}", self.domain)
    }

    /// `Ok(None)` when `launchctl` is not installed.
    fn launchctl(&self, args: &[&str]) -> anyhow::Result<Option<bool>> {
        match self.runner.run(LAUNCHCTL, args, LAUNCHCTL_TIMEOUT) {
            Ok(success) => Ok(Some(success)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error).context("could not run launchctl"),
        }
    }

    fn bootout(&self) -> anyhow::Result<Option<bool>> {
        self.launchctl(&["bootout", &self.target()])
    }

    /// `bootout` can return while the old daemon still drains, and `bootstrap`
    /// fails until the job is gone.
    fn wait_unloaded(&self) -> anyhow::Result<()> {
        let deadline = Instant::now() + UNLOAD_TIMEOUT;
        while self.is_loaded()? && Instant::now() < deadline {
            std::thread::sleep(POLL);
        }
        Ok(())
    }

    /// Loads the already installed plist.
    pub fn load(&self) -> anyhow::Result<()> {
        let plist = self.plist_path();
        let plist = plist.to_string_lossy();
        anyhow::ensure!(
            self.launchctl(&["bootstrap", &self.domain, &plist])? == Some(true),
            "launchctl could not start {LABEL}; run `launchctl bootstrap {} {plist}`",
            self.domain
        );
        Ok(())
    }

    /// Unloads the job and keeps its plist; an error if launchd refuses.
    pub fn unload(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.bootout()? == Some(true),
            "launchctl could not stop {LABEL}; stop liamd, then rerun"
        );
        Ok(())
    }
}

impl<R: CommandRunner> ServiceManager for Launchd<R> {
    fn install(&self, plist: &Plist) -> anyhow::Result<()> {
        let boot_log_dir = plist.boot_log.parent().unwrap_or(&plist.working_dir);
        for dir in [&self.agents_dir, &plist.working_dir, boot_log_dir] {
            std::fs::create_dir_all(dir)
                .with_context(|| format!("could not create {}", dir.display()))?;
        }
        let path = self.plist_path();
        std::fs::write(&path, render(plist))
            .with_context(|| format!("could not write {}", path.display()))?;
        // A stale job from an earlier install would make bootstrap fail; no
        // job loaded is the usual case, so a bootout failure is not an error.
        if matches!(self.bootout(), Ok(Some(true))) {
            self.wait_unloaded()?;
        }
        if let Err(error) = self.load() {
            // A plist left behind would be loaded by launchd at the next login.
            let _ = std::fs::remove_file(&path);
            return Err(error);
        }
        Ok(())
    }

    fn remove(&self) -> anyhow::Result<()> {
        // A failed bootout is normal when no job is loaded; it only blocks the
        // removal when the job is still there, since its daemon may be running.
        if self.bootout()? == Some(false) {
            anyhow::ensure!(
                !self.is_loaded()?,
                "launchctl could not stop {LABEL} and it is still loaded; stop liamd, then rerun"
            );
        }
        let path = self.plist_path();
        match std::fs::remove_file(&path) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(error) => {
                Err(error).with_context(|| format!("could not delete {}", path.display()))
            }
        }
    }

    fn is_loaded(&self) -> anyhow::Result<bool> {
        Ok(self.launchctl(&["print", &self.target()])? == Some(true))
    }

    fn stop(&self) -> anyhow::Result<()> {
        if self.is_loaded()? {
            self.unload()?;
        }
        Ok(())
    }

    fn start(&self) -> anyhow::Result<()> {
        self.load()
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;

    const HOME: &str = "/Users/someone";

    type Reply = Box<dyn Fn(&[&str]) -> io::Result<bool>>;

    /// Answers each call from `reply` and records the arguments and timeout.
    struct FakeRunner {
        calls: RefCell<Vec<(Vec<String>, Duration)>>,
        reply: Reply,
    }

    impl FakeRunner {
        fn new(reply: impl Fn(&[&str]) -> io::Result<bool> + 'static) -> Self {
            Self {
                calls: RefCell::new(Vec::new()),
                reply: Box::new(reply),
            }
        }

        fn ok() -> Self {
            Self::new(|_| Ok(true))
        }
    }

    impl CommandRunner for &FakeRunner {
        fn run(&self, program: &str, args: &[&str], timeout: Duration) -> io::Result<bool> {
            assert_eq!(program, LAUNCHCTL);
            let mut call: Vec<String> = args.iter().map(|a| (*a).to_owned()).collect();
            call.insert(0, program.to_owned());
            self.calls.borrow_mut().push((call, timeout));
            (self.reply)(args)
        }
    }

    fn plist() -> Plist {
        Plist::for_home(Path::new(HOME), &Path::new(HOME).join(".local/bin"))
    }

    fn launchd<'a>(runner: &'a FakeRunner, agents: &Path) -> Launchd<&'a FakeRunner> {
        Launchd::new(runner, "gui/501".to_owned(), agents.to_path_buf())
    }

    fn verbs(runner: &FakeRunner) -> Vec<String> {
        runner
            .calls
            .borrow()
            .iter()
            .map(|(call, _)| call[1].clone())
            .collect()
    }

    #[test]
    fn the_generated_plist_carries_every_key_the_job_needs() {
        // Arrange
        let plist = plist();

        // Act
        let xml = render(&plist);

        // Assert
        for expected in [
            "<key>Label</key>\n    <string>dev.protocortex.liamd</string>",
            "<string>/Users/someone/.local/bin/liamd</string>",
            "<string>--config</string>\n        <string>/Users/someone/.liam/liam.toml</string>",
            "<string>serve</string>",
            "<key>WorkingDirectory</key>\n    <string>/Users/someone/.liam</string>",
            "<key>Listener</key>",
            "<key>SockPathName</key>\n            <string>/Users/someone/.liam/liamd.sock</string>",
            "<key>SockPathMode</key>\n            <integer>384</integer>",
            "<key>RunAtLoad</key>\n    <false/>",
            "<key>StandardErrorPath</key>\n    <string>/Users/someone/.liam/logs/liamd.boot.log</string>",
            "<key>ProcessType</key>\n    <string>Interactive</string>",
            "<key>ExitTimeOut</key>\n    <integer>20</integer>",
        ] {
            assert!(xml.contains(expected), "missing {expected:?} in\n{xml}");
        }
        assert!(
            !xml.contains("KeepAlive"),
            "KeepAlive defeats on-demand start"
        );
    }

    #[test]
    fn xml_special_characters_in_a_path_are_escaped() {
        // Arrange
        let plist = Plist::for_home(Path::new("/Users/a&b"), Path::new("/Users/a&b/<bin>"));

        // Act
        let xml = render(&plist);

        // Assert
        assert!(xml.contains("/Users/a&amp;b/&lt;bin&gt;/liamd"), "{xml}");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn the_generated_plist_passes_plutil_lint() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("job.plist");
        std::fs::write(&path, render(&plist())).unwrap();

        // Act
        let lint = std::process::Command::new("plutil")
            .arg("-lint")
            .arg(&path)
            .output()
            .unwrap();

        // Assert
        assert!(
            lint.status.success(),
            "{}",
            String::from_utf8_lossy(&lint.stdout)
        );
    }

    #[test]
    fn the_program_is_liamd_in_the_bin_dir() {
        // Arrange
        let bin_dir = Path::new("/usr/local/bin");

        // Act
        let plist = Plist::for_home(Path::new(HOME), bin_dir);

        // Assert
        assert_eq!(plist.program, Path::new("/usr/local/bin/liamd"));
    }

    #[test]
    fn a_homebrew_install_points_at_the_formula_link() {
        // Arrange / Act
        let plist = Plist::homebrew(Path::new(HOME));

        // Assert
        assert_eq!(plist.program, Path::new("/opt/homebrew/opt/liam/bin/liamd"));
        assert_eq!(plist.socket, Path::new("/Users/someone/.liam/liamd.sock"));
    }

    #[test]
    fn install_boots_out_then_bootstraps_the_plist_and_ignores_a_bootout_failure() {
        // Arrange
        let agents = tempfile::tempdir().unwrap();
        let home = tempfile::tempdir().unwrap();
        let plist = Plist::for_home(home.path(), &home.path().join("bin"));
        let runner = FakeRunner::new(|args| Ok(args[0] != "bootout"));
        let launchd = launchd(&runner, agents.path());

        // Act
        launchd.install(&plist).unwrap();

        // Assert
        let plist_path = agents.path().join("dev.protocortex.liamd.plist");
        let calls = runner.calls.borrow();
        assert_eq!(
            calls[0].0,
            [LAUNCHCTL, "bootout", "gui/501/dev.protocortex.liamd"]
        );
        assert_eq!(
            calls[1].0,
            [
                LAUNCHCTL,
                "bootstrap",
                "gui/501",
                plist_path.to_str().unwrap()
            ]
        );
        assert_eq!(calls.len(), 2);
        assert_eq!(std::fs::read_to_string(plist_path).unwrap(), render(&plist));
    }

    #[test]
    fn install_bootstraps_only_after_the_old_job_is_gone() {
        // Arrange
        let agents = tempfile::tempdir().unwrap();
        let home = tempfile::tempdir().unwrap();
        let plist = Plist::for_home(home.path(), &home.path().join("bin"));
        let prints = std::cell::Cell::new(0);
        let runner = FakeRunner::new(move |args| {
            if args[0] != "print" {
                return Ok(true);
            }
            prints.set(prints.get() + 1);
            Ok(prints.get() == 1)
        });

        // Act
        launchd(&runner, agents.path()).install(&plist).unwrap();

        // Assert
        let calls = runner.calls.borrow();
        let verbs: Vec<&str> = calls.iter().map(|call| call.0[1].as_str()).collect();
        assert_eq!(verbs, ["bootout", "print", "print", "bootstrap"]);
    }

    #[test]
    fn install_fails_when_bootstrap_fails() {
        // Arrange
        let agents = tempfile::tempdir().unwrap();
        let home = tempfile::tempdir().unwrap();
        let plist = Plist::for_home(home.path(), &home.path().join("bin"));
        let runner = FakeRunner::new(|args| Ok(args[0] != "bootstrap"));

        // Act
        let result = launchd(&runner, agents.path()).install(&plist);

        // Assert
        assert!(result.unwrap_err().to_string().contains("bootstrap"));
    }

    #[test]
    fn a_failed_bootstrap_leaves_no_plist_behind() {
        // Arrange
        let agents = tempfile::tempdir().unwrap();
        let home = tempfile::tempdir().unwrap();
        let plist = Plist::for_home(home.path(), &home.path().join("bin"));
        let runner = FakeRunner::new(|args| Ok(args[0] != "bootstrap"));

        // Act
        let result = launchd(&runner, agents.path()).install(&plist);

        // Assert
        assert!(result.is_err());
        assert!(!agents.path().join("dev.protocortex.liamd.plist").exists());
    }

    #[test]
    fn every_launchctl_call_carries_the_named_timeout() {
        // Arrange
        let agents = tempfile::tempdir().unwrap();
        let runner = FakeRunner::ok();
        let launchd = launchd(&runner, agents.path());

        // Act
        launchd.is_loaded().unwrap();
        launchd.load().unwrap();
        launchd.remove().unwrap();

        // Assert
        let calls = runner.calls.borrow();
        assert!(calls.len() >= 3);
        assert!(calls
            .iter()
            .all(|(_, timeout)| *timeout == LAUNCHCTL_TIMEOUT));
    }

    #[test]
    fn remove_boots_out_and_deletes_the_plist() {
        // Arrange
        let agents = tempfile::tempdir().unwrap();
        let path = agents.path().join("dev.protocortex.liamd.plist");
        std::fs::write(&path, "x").unwrap();
        let runner = FakeRunner::new(|_| Ok(false));

        // Act
        launchd(&runner, agents.path()).remove().unwrap();

        // Assert
        assert_eq!(verbs(&runner), ["bootout", "print"]);
        assert!(!path.exists());
    }

    #[test]
    fn remove_refuses_and_keeps_the_plist_when_bootout_fails_and_the_job_is_still_loaded() {
        // Arrange
        let agents = tempfile::tempdir().unwrap();
        let path = agents.path().join("dev.protocortex.liamd.plist");
        std::fs::write(&path, "x").unwrap();
        let runner = FakeRunner::new(|args| Ok(args[0] == "print"));

        // Act
        let error = launchd(&runner, agents.path()).remove().unwrap_err();

        // Assert
        let message = format!("{error:#}");
        assert!(message.contains("still loaded"), "{message}");
        assert!(path.exists());
    }

    #[test]
    fn remove_refuses_when_bootout_fails_and_the_job_state_cannot_be_read() {
        // Arrange
        let agents = tempfile::tempdir().unwrap();
        let runner = FakeRunner::new(|args| match args[0] {
            "print" => Err(io::Error::new(io::ErrorKind::TimedOut, "slow")),
            _ => Ok(false),
        });

        // Act
        let result = launchd(&runner, agents.path()).remove();

        // Assert
        assert!(result.is_err());
    }

    #[test]
    fn remove_with_nothing_installed_succeeds() {
        // Arrange
        let agents = tempfile::tempdir().unwrap();
        let runner = FakeRunner::new(|_| Ok(false));

        // Act
        let result = launchd(&runner, agents.path()).remove();

        // Assert
        assert!(result.is_ok());
    }

    #[test]
    fn is_loaded_maps_the_exit_status_of_print() {
        // Arrange
        let agents = tempfile::tempdir().unwrap();
        let loaded = FakeRunner::new(|_| Ok(true));
        let unloaded = FakeRunner::new(|_| Ok(false));
        let missing = FakeRunner::new(|_| Err(io::ErrorKind::NotFound.into()));

        // Act / Assert
        assert!(launchd(&loaded, agents.path()).is_loaded().unwrap());
        assert!(!launchd(&unloaded, agents.path()).is_loaded().unwrap());
        assert!(!launchd(&missing, agents.path()).is_loaded().unwrap());
        assert_eq!(
            loaded.calls.borrow()[0].0,
            [LAUNCHCTL, "print", "gui/501/dev.protocortex.liamd"]
        );
    }

    #[test]
    fn stop_boots_the_job_out_when_it_is_loaded_and_keeps_the_plist() {
        // Arrange
        let agents = tempfile::tempdir().unwrap();
        let plist_file = agents.path().join("dev.protocortex.liamd.plist");
        std::fs::write(&plist_file, "plist").unwrap();
        let runner = FakeRunner::ok();

        // Act
        launchd(&runner, agents.path()).stop().unwrap();

        // Assert
        assert_eq!(verbs(&runner), ["print", "bootout"]);
        assert!(plist_file.exists());
    }

    #[test]
    fn stop_does_nothing_when_the_job_is_not_loaded() {
        // Arrange
        let agents = tempfile::tempdir().unwrap();
        let runner = FakeRunner::new(|_| Ok(false));

        // Act
        let result = launchd(&runner, agents.path()).stop();

        // Assert
        assert!(result.is_ok());
        assert_eq!(verbs(&runner), ["print"]);
    }

    #[test]
    fn stop_fails_when_launchd_refuses_the_bootout() {
        // Arrange
        let agents = tempfile::tempdir().unwrap();
        let runner = FakeRunner::new(|args| Ok(args[0] == "print"));

        // Act
        let result = launchd(&runner, agents.path()).stop();

        // Assert
        assert!(result.is_err());
    }

    #[test]
    fn start_bootstraps_the_installed_plist() {
        // Arrange
        let agents = tempfile::tempdir().unwrap();
        let runner = FakeRunner::ok();

        // Act
        launchd(&runner, agents.path()).start().unwrap();

        // Assert
        let call = runner.calls.borrow()[0].0.clone();
        assert_eq!(call[..3], [LAUNCHCTL, "bootstrap", "gui/501"]);
        assert!(call[3].ends_with("dev.protocortex.liamd.plist"), "{call:?}");
    }

    #[test]
    fn a_command_that_outlives_its_timeout_is_killed() {
        // Arrange / Act
        let result = SystemRunner.run("sleep", &["5"], Duration::from_millis(100));

        // Assert
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::TimedOut);
    }

    #[test]
    fn a_command_that_exits_is_reported_by_its_status() {
        // Arrange / Act
        let succeeded = SystemRunner.run("true", &[], Duration::from_secs(5));
        let failed = SystemRunner.run("false", &[], Duration::from_secs(5));

        // Assert
        assert!(succeeded.unwrap());
        assert!(!failed.unwrap());
    }

    #[test]
    fn load_and_unload_run_launchctl_and_fail_when_it_refuses() {
        // Arrange
        let agents = tempfile::tempdir().unwrap();
        let accepting = FakeRunner::ok();
        let refusing = FakeRunner::new(|_| Ok(false));

        // Act
        launchd(&accepting, agents.path()).load().unwrap();
        launchd(&accepting, agents.path()).unload().unwrap();
        let load_error = launchd(&refusing, agents.path()).load().unwrap_err();
        let unload_error = launchd(&refusing, agents.path()).unload().unwrap_err();

        // Assert
        assert_eq!(verbs(&accepting), ["bootstrap", "bootout"]);
        assert!(load_error.to_string().contains("could not start"));
        assert!(unload_error.to_string().contains("could not stop"));
    }

    #[test]
    fn a_launchctl_failure_other_than_not_installed_is_an_error() {
        // Arrange
        let agents = tempfile::tempdir().unwrap();
        let runner = FakeRunner::new(|_| Err(io::ErrorKind::PermissionDenied.into()));

        // Act
        let error = launchd(&runner, agents.path()).is_loaded().unwrap_err();

        // Assert
        assert!(error.to_string().contains("could not run launchctl"));
    }

    #[test]
    fn remove_fails_when_the_plist_cannot_be_deleted() {
        // Arrange
        let agents = tempfile::tempdir().unwrap();
        std::fs::create_dir(agents.path().join("dev.protocortex.liamd.plist")).unwrap();
        let runner = FakeRunner::new(|_| Ok(false));

        // Act
        let error = launchd(&runner, agents.path()).remove().unwrap_err();

        // Assert
        assert!(error.to_string().contains("could not delete"));
    }
}
