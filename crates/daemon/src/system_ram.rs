// SPDX-License-Identifier: Apache-2.0
//! Free system memory, behind a trait so a test can set it.

use sysinfo::{MemoryRefreshKind, RefreshKind, System};

const BYTES_PER_MB: u64 = 1024 * 1024;

pub trait FreeRam: Send {
    fn free_mb(&self) -> u64;
}

pub struct SystemRam;

impl FreeRam for SystemRam {
    fn free_mb(&self) -> u64 {
        // sysinfo 0.40 can fail to read memory; report no free RAM then, so
        // callers stay on the cautious side.
        System::new_with_specifics(
            RefreshKind::nothing().with_memory(MemoryRefreshKind::nothing().with_ram()),
        )
        .map_or(0, |system| system.available_memory() / BYTES_PER_MB)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixed(u64);

    impl FreeRam for Fixed {
        fn free_mb(&self) -> u64 {
            self.0
        }
    }

    #[test]
    fn the_system_ram_reading_is_in_megabytes_and_never_exceeds_the_installed_memory() {
        // Arrange
        let installed_mb = System::new_with_specifics(
            RefreshKind::nothing().with_memory(MemoryRefreshKind::nothing().with_ram()),
        )
        .expect("the platform reports memory")
        .total_memory()
            / BYTES_PER_MB;

        // Act
        let free = SystemRam.free_mb();

        // Assert
        assert!(installed_mb > 0);
        assert!(free <= installed_mb, "{free} MB free of {installed_mb} MB");
    }

    #[test]
    fn a_fixed_probe_can_stand_in_for_the_system() {
        // Arrange
        let probe: Box<dyn FreeRam> = Box::new(Fixed(512));

        // Act
        let free = probe.free_mb();

        // Assert
        assert_eq!(free, 512);
    }
}
