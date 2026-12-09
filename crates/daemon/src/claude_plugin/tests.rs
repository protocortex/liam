// SPDX-License-Identifier: Apache-2.0
use std::io;
use std::os::unix::fs::PermissionsExt;
use std::time::Instant;

use serde_json::Value;

use super::fake_runner::{Behavior, FakeClaude};
use super::*;

const PLUGIN_JSON: &str = include_str!("../../../../claude-plugin/.claude-plugin/plugin.json");
const MCP_JSON: &str = include_str!("../../../../claude-plugin/.mcp.json");
const MARKETPLACE_JSON: &str = include_str!("../../../../.claude-plugin/marketplace.json");

fn out() -> Mutex<Vec<u8>> {
    Mutex::new(Vec::new())
}

fn said(out: &Mutex<Vec<u8>>) -> String {
    String::from_utf8(out.lock().unwrap().clone()).unwrap()
}

fn run_install(claude: &dyn CommandRunner) -> String {
    let buffer = out();
    let sink: &Mutex<dyn Write + Send> = &buffer;
    install(claude, sink);
    said(&buffer)
}

fn run_remove(claude: &dyn CommandRunner) -> String {
    let buffer = out();
    let sink: &Mutex<dyn Write + Send> = &buffer;
    remove(claude, sink);
    said(&buffer)
}

#[test]
fn install_adds_the_marketplace_then_installs_the_plugin() {
    // Arrange
    let claude = FakeClaude::default();

    // Act
    run_install(&claude);

    // Assert
    assert_eq!(
        claude.lines(),
        [
            "claude plugin marketplace add protocortex/liam",
            "claude plugin install liam@protocortex"
        ]
    );
    assert_eq!(claude.timeouts(), [CLAUDE_CALL_TIMEOUT; 2]);
}

#[test]
fn remove_uninstalls_the_plugin() {
    // Arrange
    let claude = FakeClaude::default();

    // Act
    run_remove(&claude);

    // Assert
    assert_eq!(claude.lines(), ["claude plugin uninstall liam"]);
    assert_eq!(claude.timeouts(), [CLAUDE_CALL_TIMEOUT]);
}

#[test]
fn a_missing_claude_prints_the_manual_mcp_entry() {
    // Arrange
    let claude = FakeClaude::with(Behavior::NotFound);

    // Act
    let said = run_install(&claude);

    // Assert
    assert_eq!(claude.lines().len(), 1);
    assert!(said.contains(r#""command": "liamd", "args": ["proxy"]"#));
    let snippet: Value = serde_json::from_str(MANUAL_SNIPPET).unwrap();
    assert_eq!(snippet["mcpServers"]["liam"]["command"], "liamd");
}

#[test]
fn a_failing_claude_during_install_warns_for_each_step_and_reports_no_success() {
    // Arrange
    let claude = FakeClaude::with(Behavior::Fail);

    // Act
    let said = run_install(&claude);

    // Assert
    assert_eq!(claude.lines().len(), 2);
    assert!(
        said.contains("warning: could not install the liam plugin"),
        "{said}"
    );
    assert!(!said.contains("liam plugin installed"), "{said}");
}

#[test]
fn a_failed_marketplace_add_warns_and_still_installs_the_plugin() {
    // Arrange
    let claude = FakeClaude::with(Behavior::FailMarketplaceAdd);

    // Act
    let said = run_install(&claude);

    // Assert
    assert_eq!(
        claude.lines(),
        [
            "claude plugin marketplace add protocortex/liam",
            "claude plugin install liam@protocortex"
        ]
    );
    assert!(
        said.contains("warning: could not add the liam marketplace"),
        "{said}"
    );
}

#[test]
fn a_failing_claude_during_remove_only_warns() {
    // Arrange
    let claude = FakeClaude::with(Behavior::Fail);

    // Act
    let said = run_remove(&claude);

    // Assert
    assert!(said.contains("warning"), "{said}");
}

#[test]
fn a_missing_claude_during_remove_prints_nothing() {
    // Arrange
    let claude = FakeClaude::with(Behavior::NotFound);

    // Act
    let said = run_remove(&claude);

    // Assert
    assert_eq!(claude.lines(), ["claude plugin uninstall liam"]);
    assert_eq!(said, "");
}

struct BrokenPipe;

impl Write for BrokenPipe {
    fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
        Err(io::ErrorKind::BrokenPipe.into())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn an_output_that_cannot_be_written_does_not_stop_the_removal() {
    // Arrange
    let claude = FakeClaude::with(Behavior::Fail);
    let sink = Mutex::new(BrokenPipe);
    let out: &Mutex<dyn Write + Send> = &sink;

    // Act
    remove(&claude, out);

    // Assert
    assert_eq!(claude.lines(), ["claude plugin uninstall liam"]);
}

#[test]
fn a_timed_out_claude_warns() {
    // Arrange
    let claude = FakeClaude::with(Behavior::TimeOut);

    // Act
    let said = run_install(&claude);

    // Assert
    assert!(said.contains("warning"), "{said}");
}

/// Runs a script that hangs, with a short deadline in place of the real one.
struct HangingClaude {
    script: std::path::PathBuf,
}

impl CommandRunner for HangingClaude {
    fn run(&self, _program: &str, args: &[&str], _timeout: Duration) -> io::Result<bool> {
        crate::service::launchd::SystemRunner.run(
            self.script.to_str().unwrap(),
            args,
            Duration::from_millis(200),
        )
    }
}

#[test]
fn a_hanging_claude_warns_within_the_timeout() {
    // Arrange
    let dir = tempfile::tempdir().unwrap();
    let script = dir.path().join("claude");
    std::fs::write(&script, "#!/bin/sh\nsleep 30\n").unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    let claude = HangingClaude { script };
    let started = Instant::now();

    // Act
    let said = run_install(&claude);

    // Assert
    assert!(started.elapsed() < Duration::from_secs(10));
    assert!(said.contains("warning"), "{said}");
}

#[test]
fn the_plugin_files_start_liamd_proxy_and_list_the_plugin() {
    // Arrange
    let plugin: Value = serde_json::from_str(PLUGIN_JSON).unwrap();
    let mcp: Value = serde_json::from_str(MCP_JSON).unwrap();
    let marketplace: Value = serde_json::from_str(MARKETPLACE_JSON).unwrap();

    // Act
    let server = &mcp["mcpServers"]["liam"];
    let listed = &marketplace["plugins"][0];

    // Assert
    assert_eq!(server["command"], "liamd");
    assert_eq!(server["args"], serde_json::json!(["proxy"]));
    assert_eq!(plugin["name"], "liam");
    assert_eq!(plugin["version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(marketplace["name"], MARKETPLACE);
    assert_eq!(listed["name"], "liam");
    assert_eq!(listed["source"], "./claude-plugin");
}
