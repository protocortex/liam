// SPDX-License-Identifier: Apache-2.0
//! A `claude` stand-in that records its calls, shared by the plugin, setup and
//! uninstall tests.

use std::io;
use std::sync::Mutex;
use std::time::Duration;

use crate::service::launchd::CommandRunner;

#[derive(Clone, Copy, Default)]
pub(crate) enum Behavior {
    #[default]
    Succeed,
    Fail,
    NotFound,
    TimeOut,
    /// Only `plugin marketplace add` exits with an error.
    FailMarketplaceAdd,
}

#[derive(Default)]
pub(crate) struct FakeClaude {
    pub behavior: Behavior,
    calls: Mutex<Vec<(String, Vec<String>, Duration)>>,
}

impl FakeClaude {
    pub fn with(behavior: Behavior) -> Self {
        Self {
            behavior,
            ..Self::default()
        }
    }

    /// The calls as `program arg arg` lines.
    pub fn lines(&self) -> Vec<String> {
        self.calls
            .lock()
            .unwrap()
            .iter()
            .map(|(program, args, _)| format!("{program} {}", args.join(" ")))
            .collect()
    }

    pub fn timeouts(&self) -> Vec<Duration> {
        self.calls.lock().unwrap().iter().map(|c| c.2).collect()
    }
}

impl CommandRunner for FakeClaude {
    fn run(&self, program: &str, args: &[&str], timeout: Duration) -> io::Result<bool> {
        self.calls.lock().unwrap().push((
            program.to_owned(),
            args.iter().map(|a| (*a).to_owned()).collect(),
            timeout,
        ));
        match self.behavior {
            Behavior::Succeed => Ok(true),
            Behavior::Fail => Ok(false),
            Behavior::NotFound => Err(io::ErrorKind::NotFound.into()),
            Behavior::TimeOut => Err(io::ErrorKind::TimedOut.into()),
            Behavior::FailMarketplaceAdd => Ok(!args.contains(&"marketplace")),
        }
    }
}
