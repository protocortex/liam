// SPDX-License-Identifier: Apache-2.0
//! The install receipt, `~/.liam/install.toml`: how liam was installed, so
//! `liam upgrade` and `liam uninstall` know which tool owns the binary.

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::Context;
use liam_log::private_fs::private_file_options;
use serde::{Deserialize, Serialize};

use crate::config::LIAM_DIR;

const RECEIPT_FILE: &str = "install.toml";
pub(crate) const RECEIPT_TEMP_FILE: &str = "install.toml.tmp";
/// A Homebrew binary resolves to `<prefix>/Cellar/liam/<version>/bin/liam`.
const HOMEBREW_CELLAR: [&str; 2] = ["Cellar", "liam"];

/// Who installed the binary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum InstallMethod {
    Script,
    Homebrew,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Receipt {
    pub method: InstallMethod,
    pub bin_dir: PathBuf,
    pub version: String,
}

/// What reading the receipt found. A receipt that does not parse is treated as
/// absent so a damaged file never blocks an upgrade, and `warning` carries the
/// reason for the caller to show.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReceiptRead {
    pub receipt: Option<Receipt>,
    pub warning: Option<String>,
}

pub fn receipt_path(home: &Path) -> PathBuf {
    home.join(LIAM_DIR).join(RECEIPT_FILE)
}

/// Writes the receipt to a temp file, then renames it over the old one, so a
/// crash never leaves a half-written receipt.
pub fn write(home: &Path, receipt: &Receipt) -> anyhow::Result<()> {
    let path = receipt_path(home);
    let dir = path.parent().context("the receipt path has no parent")?;
    std::fs::create_dir_all(dir).with_context(|| format!("could not create {}", dir.display()))?;
    let temp = dir.join(RECEIPT_TEMP_FILE);
    let text = toml::to_string(receipt).context("could not serialize the install receipt")?;
    write_new_private(&temp, &text)
        .with_context(|| format!("could not write {}", temp.display()))?;
    std::fs::rename(&temp, &path).with_context(|| format!("could not replace {}", path.display()))
}

/// Creates `path` fresh with mode 0600. A stale file or planted symlink is
/// removed first, and `create_new` refuses to follow one that appears later.
fn write_new_private(path: &Path, text: &str) -> std::io::Result<()> {
    match std::fs::remove_file(path) {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => return Err(error),
        _ => {}
    }
    let mut file = private_file_options()
        .write(true)
        .create_new(true)
        .open(path)?;
    file.write_all(text.as_bytes())?;
    file.sync_all()
}

/// Reads the receipt. A missing file is absent with no warning; an unparsable
/// one is absent with a warning. Any other read failure is an error.
pub fn read(home: &Path) -> anyhow::Result<ReceiptRead> {
    let path = receipt_path(home);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(ReceiptRead {
                receipt: None,
                warning: None,
            });
        }
        Err(error) => {
            return Err(error).with_context(|| format!("could not read {}", path.display()));
        }
    };
    Ok(match toml::from_str(&text) {
        Ok(receipt) => ReceiptRead {
            receipt: Some(receipt),
            warning: None,
        },
        Err(error) => ReceiptRead {
            receipt: None,
            warning: Some(format!(
                "ignoring {}, it does not parse: {error}",
                path.display()
            )),
        },
    })
}

/// How the binary at `exe` was installed, or `None` when nothing manages it.
/// `exe` must be the canonical `current_exe`. A Cellar path is Homebrew
/// whatever the receipt says; otherwise the receipt decides.
pub fn detect_method(exe: &Path, receipt: Option<&Receipt>) -> Option<InstallMethod> {
    let names: Vec<_> = exe.components().map(|part| part.as_os_str()).collect();
    let in_cellar = names
        .windows(HOMEBREW_CELLAR.len())
        .any(|pair| pair == HOMEBREW_CELLAR);
    if in_cellar {
        return Some(InstallMethod::Homebrew);
    }
    receipt.map(|receipt| receipt.method)
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use super::*;

    fn receipt() -> Receipt {
        Receipt {
            method: InstallMethod::Script,
            bin_dir: PathBuf::from("/home/ada/.local/bin"),
            version: "0.4.0".into(),
        }
    }

    #[test]
    fn a_receipt_round_trips_through_install_toml() {
        // Arrange
        let home = tempfile::tempdir().unwrap();

        // Act
        write(home.path(), &receipt()).unwrap();
        let read = read(home.path()).unwrap();

        // Assert
        assert_eq!(read.receipt, Some(receipt()));
        assert_eq!(read.warning, None);
        assert!(home.path().join(".liam/install.toml").is_file());
    }

    #[test]
    fn writing_leaves_no_temp_file_and_replaces_an_older_receipt() {
        // Arrange
        let home = tempfile::tempdir().unwrap();
        write(home.path(), &receipt()).unwrap();
        let newer = Receipt {
            method: InstallMethod::Homebrew,
            version: "0.5.0".into(),
            ..receipt()
        };

        // Act
        write(home.path(), &newer).unwrap();

        // Assert
        assert_eq!(read(home.path()).unwrap().receipt, Some(newer));
        let entries = std::fs::read_dir(home.path().join(".liam"))
            .unwrap()
            .count();
        assert_eq!(entries, 1);
    }

    #[test]
    fn a_symlink_planted_at_the_temp_name_is_not_followed() {
        // Arrange
        let home = tempfile::tempdir().unwrap();
        let victim = home.path().join("victim");
        std::fs::write(&victim, "untouched").unwrap();
        let dir = home.path().join(".liam");
        std::fs::create_dir_all(&dir).unwrap();
        std::os::unix::fs::symlink(&victim, dir.join(RECEIPT_TEMP_FILE)).unwrap();

        // Act
        write(home.path(), &receipt()).unwrap();

        // Assert
        assert_eq!(std::fs::read_to_string(&victim).unwrap(), "untouched");
        assert_eq!(read(home.path()).unwrap().receipt, Some(receipt()));
    }

    #[test]
    fn the_method_is_written_as_script_or_homebrew() {
        // Arrange
        let home = tempfile::tempdir().unwrap();
        let brewed = Receipt {
            method: InstallMethod::Homebrew,
            ..receipt()
        };

        // Act
        write(home.path(), &brewed).unwrap();

        // Assert
        let text = std::fs::read_to_string(home.path().join(".liam/install.toml")).unwrap();
        assert!(text.contains("method = \"homebrew\""), "{text}");
    }

    #[test]
    fn a_missing_receipt_is_absent_without_a_warning() {
        // Arrange
        let home = tempfile::tempdir().unwrap();

        // Act
        let read = read(home.path()).unwrap();

        // Assert
        assert_eq!(read.receipt, None);
        assert_eq!(read.warning, None);
    }

    #[test]
    fn a_receipt_that_does_not_parse_counts_as_absent_with_a_warning() {
        // Arrange
        let home = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(home.path().join(".liam")).unwrap();
        std::fs::write(home.path().join(".liam/install.toml"), "method = [").unwrap();

        // Act
        let read = read(home.path()).unwrap();

        // Assert
        assert_eq!(read.receipt, None);
        let warning = read.warning.expect("a warning");
        assert!(warning.contains("install.toml"), "{warning}");
    }

    #[test]
    fn a_cellar_path_is_homebrew() {
        // Arrange
        let exe = Path::new("/opt/homebrew/Cellar/liam/0.4.0/bin/liam");

        // Act
        let method = detect_method(exe, None);

        // Assert
        assert_eq!(method, Some(InstallMethod::Homebrew));
    }

    #[test]
    fn a_local_bin_path_with_no_receipt_is_unmanaged() {
        // Arrange
        let exe = Path::new("/home/ada/.local/bin/liam");

        // Act
        let method = detect_method(exe, None);

        // Assert
        assert_eq!(method, None);
    }

    #[test]
    fn a_receipt_decides_for_a_path_outside_the_cellar() {
        // Arrange
        let exe = Path::new("/home/ada/.local/bin/liam");

        // Act
        let method = detect_method(exe, Some(&receipt()));

        // Assert
        assert_eq!(method, Some(InstallMethod::Script));
    }
}
