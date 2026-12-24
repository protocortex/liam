// SPDX-License-Identifier: Apache-2.0
//! Resident memory of the daemon process.

use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System};

/// Resident bytes of each process measured.
pub trait ProcessMemory {
    fn resident_bytes(&mut self) -> Vec<u64>;
}

/// Reads the current process.
pub struct SystemMemory {
    /// None when the platform cannot report system information.
    system: Option<System>,
    root: Pid,
}

impl SystemMemory {
    pub fn new() -> Self {
        Self {
            system: System::new().ok(),
            root: Pid::from_u32(std::process::id()),
        }
    }
}

impl ProcessMemory for SystemMemory {
    fn resident_bytes(&mut self) -> Vec<u64> {
        self.system
            .as_mut()
            .map(|system| process_rss(system, self.root))
            .unwrap_or_default()
    }
}

/// The resident bytes of `root`, read without listing any other process.
fn process_rss(system: &mut System, root: Pid) -> Vec<u64> {
    system.refresh_processes_specifics(
        ProcessesToUpdate::Some(&[root]),
        true,
        ProcessRefreshKind::nothing().with_memory(),
    );
    system
        .process(root)
        .map(sysinfo::Process::memory)
        .into_iter()
        .collect()
}

#[cfg(test)]
mod tests {
    use std::process::{Child, Command, Stdio};

    use super::*;

    /// A child that lives until the test kills it.
    fn sleeping_child() -> Child {
        Command::new("sleep")
            .arg("30")
            .stdout(Stdio::null())
            .spawn()
            .unwrap()
    }

    #[test]
    fn the_sample_holds_this_process_alone_even_with_a_child_running() {
        // Arrange
        let mut child = sleeping_child();
        let mut memory = SystemMemory::new();

        // Act
        let sample = memory.resident_bytes();

        // Assert
        child.kill().unwrap();
        child.wait().unwrap();
        assert_eq!(sample.len(), 1);
    }

    #[test]
    fn the_sample_matches_what_the_os_reports_for_this_process() {
        // Arrange
        let pid = std::process::id().to_string();
        let mut memory = SystemMemory::new();

        // Act
        let sampled = memory.resident_bytes()[0];

        // Assert
        let out = Command::new("ps")
            .args(["-o", "rss=", "-p", &pid])
            .output()
            .unwrap();
        let os_bytes = String::from_utf8(out.stdout)
            .unwrap()
            .trim()
            .parse::<u64>()
            .unwrap()
            * BYTES_PER_KIB;
        let drift = sampled.abs_diff(os_bytes) as f64 / os_bytes as f64;
        assert!(drift < MAX_DRIFT, "sampled {sampled}, os {os_bytes}");
    }

    /// `ps` reports resident size in kibibytes.
    const BYTES_PER_KIB: u64 = 1024;
    /// Other test threads allocate between the two readings.
    const MAX_DRIFT: f64 = 0.25;
}
