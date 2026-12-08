// SPDX-License-Identifier: Apache-2.0
//! Installs and removes the liam plugin in Claude Code through the `claude`
//! CLI. Nothing here can fail setup or uninstall: a missing, failing or hung
//! `claude` only prints a warning.

use std::io::Write;
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use crate::service::launchd::CommandRunner;

const CLAUDE: &str = "claude";
/// The longest one `claude` call may run before it is killed.
pub const CLAUDE_CALL_TIMEOUT: Duration = Duration::from_secs(60);
/// The GitHub repository that holds the marketplace manifest.
const MARKETPLACE_SOURCE: &str = "protocortex/liam";
const MARKETPLACE: &str = "protocortex";
const PLUGIN: &str = "liam";
const INSTALL_STEP: &str = "install the liam plugin";

/// What to put in `.mcp.json` by hand when `claude` is not installed.
const MANUAL_SNIPPET: &str = r#"{
  "mcpServers": {
    "liam": { "command": "liamd", "args": ["proxy"] }
  }
}"#;

/// Adds the marketplace and installs the plugin, or prints the manual
/// `.mcp.json` entry when `claude` is not on `PATH`.
pub fn install(runner: &dyn CommandRunner, out: &Mutex<dyn Write + Send>) {
    let install_target = format!("{PLUGIN}@{MARKETPLACE}");
    let steps: [(&str, &[&str]); 2] = [
        (
            "add the liam marketplace",
            &["plugin", "marketplace", "add", MARKETPLACE_SOURCE],
        ),
        (INSTALL_STEP, &["plugin", "install", &install_target]),
    ];
    for (what, args) in steps {
        tracing::info!(what, "claude plugin step starting");
        match call(runner, args) {
            Call::Done => {}
            Call::Missing => {
                say(
                    out,
                    &format!("claude is not installed. To use liam with Claude Code, add this to your .mcp.json:\n{MANUAL_SNIPPET}"),
                );
                return;
            }
            Call::Failed(why) => {
                say(out, &format!("warning: could not {what}: {why}"));
                // Adding a marketplace that is already there also fails, and
                // the plugin may still be missing, so the install still runs.
                if what == INSTALL_STEP {
                    return;
                }
            }
        }
    }
    say(out, "liam plugin installed in Claude Code");
}

/// Uninstalls the plugin.
pub fn remove(runner: &dyn CommandRunner, out: &Mutex<dyn Write + Send>) {
    tracing::info!("claude plugin removal starting");
    match call(runner, &["plugin", "uninstall", PLUGIN]) {
        Call::Done => {}
        // No `claude` means no plugin to remove.
        Call::Missing => tracing::info!("claude is not installed, so no plugin was removed"),
        Call::Failed(why) => say(
            out,
            &format!("warning: could not remove the liam plugin from Claude Code: {why}"),
        ),
    }
}

enum Call {
    Done,
    Missing,
    Failed(String),
}

fn call(runner: &dyn CommandRunner, args: &[&str]) -> Call {
    match runner.run(CLAUDE, args, CLAUDE_CALL_TIMEOUT) {
        Ok(true) => Call::Done,
        Ok(false) => Call::Failed("claude exited with an error".to_owned()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Call::Missing,
        Err(error) => Call::Failed(error.to_string()),
    }
}

fn say(out: &Mutex<dyn Write + Send>, line: &str) {
    let mut out = out.lock().unwrap_or_else(PoisonError::into_inner);
    if writeln!(out, "{line}").is_err() {
        tracing::debug!("claude plugin output could not be written");
    }
}

#[cfg(test)]
pub(crate) mod fake_runner;
#[cfg(test)]
mod tests;
