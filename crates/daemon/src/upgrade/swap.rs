// SPDX-License-Identifier: Apache-2.0
//! The binary files an upgrade swaps: new ones in, old ones kept beside them
//! as `.prev` until the upgrade is known good.

use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use anyhow::Context;

use super::release::{Staged, STAGING_PREFIX};

/// The binaries `liam upgrade` replaces, by file name.
pub const BINARIES: [&str; 2] = ["liam", "liamd"];
pub const PREV_SUFFIX: &str = ".prev";

/// What a killed upgrade left in the bin directory.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Leftovers {
    /// Whether any `.prev` binary is there, so a swap began.
    pub prev: bool,
    /// Staging folders from interrupted downloads or finished swaps.
    pub staging: Vec<PathBuf>,
}

impl Leftovers {
    pub fn is_empty(&self) -> bool {
        !self.prev && self.staging.is_empty()
    }
}

/// Keeps each current binary as a hard link under its `.prev` name, then
/// renames the staged one over it in a single step, so a kill never leaves a
/// binary missing. A failure part-way leaves what `restore_prev` can put back.
pub fn swap_in(bin_dir: &Path, staged: &Staged) -> anyhow::Result<()> {
    // One left from an earlier swap would make a half-done swap look complete.
    remove_prev(bin_dir)?;
    for (name, new) in [("liam", &staged.liam), ("liamd", &staged.liamd)] {
        let live = bin_dir.join(name);
        let prev = prev_path(bin_dir, name);
        if live.exists() {
            std::fs::hard_link(&live, &prev).with_context(|| {
                format!("could not keep {} as {}", live.display(), prev.display())
            })?;
        }
        std::fs::rename(new, &live)
            .with_context(|| format!("could not move {} into place", new.display()))?;
    }
    Ok(())
}

/// Whether the last swap replaced some of the binaries and not the others.
pub fn is_half_done(bin_dir: &Path) -> anyhow::Result<bool> {
    let mut swapped = 0;
    for name in BINARIES {
        let (live, prev) = (bin_dir.join(name), prev_path(bin_dir, name));
        // A twin of the live binary was kept, and the new one never landed.
        if prev.exists() && !same_file(&prev, &live)? {
            swapped += 1;
        }
    }
    Ok(swapped != 0 && swapped != BINARIES.len())
}

fn same_file(one: &Path, other: &Path) -> anyhow::Result<bool> {
    let identity = |path: &Path| match std::fs::metadata(path) {
        Ok(meta) => Ok(Some((meta.dev(), meta.ino()))),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error).with_context(|| format!("could not read {}", path.display())),
    };
    Ok(identity(one)? == identity(other)?)
}

/// Whether every binary has a `.prev` that differs from the live one, so the old
/// version can come back whole.
pub fn holds_whole_prev(bin_dir: &Path) -> anyhow::Result<bool> {
    for name in BINARIES {
        let (live, prev) = (bin_dir.join(name), prev_path(bin_dir, name));
        if !prev.exists() || same_file(&prev, &live)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Puts every `.prev` binary back over the live one. Returns whether any was
/// there. `liam` goes last, so that after a kill it is still the version that can
/// finish the job.
pub fn restore_prev(bin_dir: &Path) -> anyhow::Result<bool> {
    let mut restored = false;
    for name in BINARIES.into_iter().rev() {
        let prev = prev_path(bin_dir, name);
        if prev.exists() {
            let live = bin_dir.join(name);
            std::fs::rename(&prev, &live)
                .with_context(|| format!("could not restore {}", live.display()))?;
            // Renaming a hard link onto its own twin does nothing, which is
            // the case when the swap stopped before the new binary landed.
            remove_if_present(&prev, |path| std::fs::remove_file(path))?;
            restored = true;
        }
    }
    Ok(restored)
}

/// Deletes the `.prev` binaries once the new ones are known good.
pub fn remove_prev(bin_dir: &Path) -> anyhow::Result<()> {
    for name in BINARIES {
        remove_if_present(&prev_path(bin_dir, name), |path| std::fs::remove_file(path))?;
    }
    Ok(())
}

/// Finds the `.prev` binaries and staging folders in `bin_dir`.
pub fn leftovers(bin_dir: &Path) -> anyhow::Result<Leftovers> {
    let mut found = Leftovers {
        prev: BINARIES
            .iter()
            .any(|name| prev_path(bin_dir, name).exists()),
        staging: Vec::new(),
    };
    let entries = std::fs::read_dir(bin_dir)
        .with_context(|| format!("could not read {}", bin_dir.display()))?;
    for entry in entries {
        let entry = entry.with_context(|| format!("could not read {}", bin_dir.display()))?;
        let is_staging = entry
            .file_name()
            .to_string_lossy()
            .starts_with(STAGING_PREFIX)
            && entry.file_type().is_ok_and(|kind| kind.is_dir());
        if is_staging {
            found.staging.push(entry.path());
        }
    }
    found.staging.sort();
    Ok(found)
}

/// Deletes staging folders. A missing one is already gone.
pub fn remove_staging(folders: &[PathBuf]) -> anyhow::Result<()> {
    for folder in folders {
        remove_if_present(folder, |path| std::fs::remove_dir_all(path))?;
    }
    Ok(())
}

fn prev_path(bin_dir: &Path, name: &str) -> PathBuf {
    bin_dir.join(format!("{name}{PREV_SUFFIX}"))
}

fn remove_if_present(
    path: &Path,
    remove: impl FnOnce(&Path) -> std::io::Result<()>,
) -> anyhow::Result<()> {
    match remove(path) {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
            Err(error).with_context(|| format!("could not remove {}", path.display()))
        }
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixture {
        bin: tempfile::TempDir,
        staged: Staged,
    }

    fn fixture() -> Fixture {
        let bin = tempfile::tempdir().unwrap();
        std::fs::write(bin.path().join("liam"), b"old liam").unwrap();
        std::fs::write(bin.path().join("liamd"), b"old liamd").unwrap();
        let dir = bin.path().join(format!("{STAGING_PREFIX}1-2"));
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join("liam"), b"new liam").unwrap();
        std::fs::write(dir.join("liamd"), b"new liamd").unwrap();
        let staged = Staged {
            liam: dir.join("liam"),
            liamd: dir.join("liamd"),
            dir,
        };
        Fixture { bin, staged }
    }

    fn read(dir: &Path, name: &str) -> String {
        String::from_utf8(std::fs::read(dir.join(name)).unwrap()).unwrap()
    }

    #[test]
    fn swapping_in_keeps_the_old_binaries_as_prev() {
        // Arrange
        let f = fixture();

        // Act
        swap_in(f.bin.path(), &f.staged).unwrap();

        // Assert
        assert_eq!(read(f.bin.path(), "liam"), "new liam");
        assert_eq!(read(f.bin.path(), "liamd"), "new liamd");
        assert_eq!(read(f.bin.path(), "liam.prev"), "old liam");
        assert_eq!(read(f.bin.path(), "liamd.prev"), "old liamd");
    }

    #[test]
    fn a_stale_prev_file_is_replaced_by_the_binary_being_swapped_out() {
        // Arrange
        let f = fixture();
        std::fs::write(f.bin.path().join("liam.prev"), b"stale").unwrap();

        // Act
        swap_in(f.bin.path(), &f.staged).unwrap();

        // Assert
        assert_eq!(read(f.bin.path(), "liam.prev"), "old liam");
        assert_eq!(read(f.bin.path(), "liam"), "new liam");
    }

    #[test]
    fn a_stale_prev_file_of_the_second_binary_does_not_outlive_the_start_of_a_swap() {
        // Arrange
        let f = fixture();
        std::fs::write(f.bin.path().join("liamd.prev"), b"stale").unwrap();
        std::fs::remove_file(&f.staged.liam).unwrap();

        // Act
        swap_in(f.bin.path(), &f.staged).unwrap_err();

        // Assert
        assert!(!f.bin.path().join("liamd.prev").exists());
    }

    #[test]
    fn the_live_binary_is_in_place_when_the_new_one_cannot_be_moved() {
        // Arrange
        let f = fixture();
        std::fs::remove_file(&f.staged.liam).unwrap();

        // Act
        let swapped = swap_in(f.bin.path(), &f.staged);

        // Assert
        assert!(swapped.is_err());
        assert_eq!(read(f.bin.path(), "liam"), "old liam");
    }

    #[test]
    fn restoring_puts_the_old_bytes_back_and_removes_the_prev_files() {
        // Arrange
        let f = fixture();
        swap_in(f.bin.path(), &f.staged).unwrap();

        // Act
        let restored = restore_prev(f.bin.path()).unwrap();

        // Assert
        assert!(restored);
        assert_eq!(read(f.bin.path(), "liam"), "old liam");
        assert_eq!(read(f.bin.path(), "liamd"), "old liamd");
        assert!(!f.bin.path().join("liam.prev").exists());
        assert!(!f.bin.path().join("liamd.prev").exists());
    }

    #[test]
    fn a_swap_that_fails_half_way_restores_to_the_old_pair() {
        // Arrange
        let f = fixture();
        std::fs::remove_file(&f.staged.liamd).unwrap();

        // Act
        let swapped = swap_in(f.bin.path(), &f.staged);
        let restored = restore_prev(f.bin.path()).unwrap();

        // Assert
        assert!(swapped.is_err());
        assert!(restored);
        assert_eq!(read(f.bin.path(), "liam"), "old liam");
        assert_eq!(read(f.bin.path(), "liamd"), "old liamd");
    }

    #[test]
    fn a_swap_is_half_done_only_while_one_binary_is_new() {
        // Arrange
        let untouched = fixture();
        let complete = fixture();
        swap_in(complete.bin.path(), &complete.staged).unwrap();
        // The second binary was kept as `.prev` and its rename failed.
        let half = fixture();
        std::fs::remove_file(&half.staged.liamd).unwrap();
        swap_in(half.bin.path(), &half.staged).unwrap_err();

        // Act
        let found = [&untouched, &complete, &half].map(|f| is_half_done(f.bin.path()).unwrap());

        // Assert
        assert_eq!(found, [false, false, true]);
    }

    #[test]
    fn restoring_with_no_prev_files_changes_nothing() {
        // Arrange
        let f = fixture();

        // Act
        let restored = restore_prev(f.bin.path()).unwrap();

        // Assert
        assert!(!restored);
        assert_eq!(read(f.bin.path(), "liam"), "old liam");
    }

    #[test]
    fn removing_prev_files_keeps_the_new_binaries() {
        // Arrange
        let f = fixture();
        swap_in(f.bin.path(), &f.staged).unwrap();

        // Act
        remove_prev(f.bin.path()).unwrap();

        // Assert
        assert_eq!(read(f.bin.path(), "liam"), "new liam");
        assert!(!f.bin.path().join("liam.prev").exists());
        assert!(!f.bin.path().join("liamd.prev").exists());
    }

    #[test]
    fn leftovers_name_prev_files_and_staging_folders_only() {
        // Arrange
        let f = fixture();
        swap_in(f.bin.path(), &f.staged).unwrap();
        std::fs::write(f.bin.path().join("other.prev"), b"x").unwrap();

        // Act
        let found = leftovers(f.bin.path()).unwrap();

        // Assert
        assert!(found.prev);
        assert_eq!(found.staging, vec![f.staged.dir.clone()]);
    }

    #[test]
    fn a_clean_bin_dir_has_no_leftovers_and_staging_removal_is_idempotent() {
        // Arrange
        let f = fixture();
        let found = leftovers(f.bin.path()).unwrap();

        // Act
        remove_staging(&found.staging).unwrap();
        remove_staging(&found.staging).unwrap();

        // Assert
        assert!(!f.staged.dir.exists());
        assert!(leftovers(f.bin.path()).unwrap().is_empty());
    }
    #[test]
    fn a_prev_path_that_cannot_be_removed_stops_the_swap_and_names_it() {
        // Arrange
        let f = fixture();
        let prev = f.bin.path().join("liam.prev");
        std::fs::create_dir(&prev).unwrap();
        std::fs::write(prev.join("occupant"), b"x").unwrap();

        // Act
        let error = swap_in(f.bin.path(), &f.staged).unwrap_err();

        // Assert
        assert!(
            format!("{error:#}").contains("could not remove"),
            "{error:#}"
        );
        assert_eq!(read(f.bin.path(), "liam"), "old liam");
    }

    #[cfg(unix)]
    #[test]
    fn a_bin_dir_that_cannot_be_written_stops_the_swap_with_the_binary_untouched() {
        use std::os::unix::fs::PermissionsExt;

        // Arrange
        let f = fixture();
        let locked = std::fs::Permissions::from_mode(0o555);
        let open = std::fs::Permissions::from_mode(0o755);
        std::fs::set_permissions(f.bin.path(), locked).unwrap();

        // Act
        let result = swap_in(f.bin.path(), &f.staged);

        // Assert
        std::fs::set_permissions(f.bin.path(), open).unwrap();
        let error = result.unwrap_err();
        assert!(format!("{error:#}").contains("could not keep"), "{error:#}");
        assert_eq!(read(f.bin.path(), "liam"), "old liam");
    }
}
