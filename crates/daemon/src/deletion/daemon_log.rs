// SPDX-License-Identifier: Apache-2.0
//! Taking a deleted subject's name out of the daemon log. Earlier versions
//! logged the subject of each entity page they rebuilt, so the files on disk
//! can still name it.

use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

const NEWLINE: u8 = b'\n';

/// Drops every line that names `subject` from the log at `log_file` and from
/// its rotated files, and returns how many went. Each file is rewritten in
/// place, because this process may be appending to it.
pub fn forget_subject(log_file: &Path, subject: &str) -> io::Result<usize> {
    let names = spellings(subject);
    if names.is_empty() {
        return Ok(0);
    }
    let mut dropped = 0;
    for file in log_files(log_file)? {
        let bytes = fs::read(&file)?;
        let mut kept = Vec::with_capacity(bytes.len());
        let mut removed = 0;
        for line in bytes.split_inclusive(|byte| *byte == NEWLINE) {
            if names_subject(&String::from_utf8_lossy(line), &names) {
                removed += 1;
            } else {
                kept.extend_from_slice(line);
            }
        }
        if removed == 0 {
            continue;
        }
        OpenOptions::new()
            .write(true)
            .open(&file)?
            .write_all(&vec![0; bytes.len()])?;
        let mut rewritten = OpenOptions::new().write(true).truncate(true).open(&file)?;
        rewritten.write_all(&kept)?;
        rewritten.sync_all()?;
        dropped += removed;
    }
    Ok(dropped)
}

/// The subject as a log line can hold it: as it is, and with the escapes of a
/// quoted field.
fn spellings(subject: &str) -> Vec<String> {
    let plain = subject.trim().to_lowercase();
    if plain.is_empty() {
        return Vec::new();
    }
    let quoted = format!("{plain:?}");
    let escaped = quoted[1..quoted.len() - 1].to_owned();
    let mut names = vec![plain];
    if escaped != names[0] {
        names.push(escaped);
    }
    names
}

/// Whether `line` holds one of `names` as a whole word, so deleting "al" does
/// not drop every line about "also".
fn names_subject(line: &str, names: &[String]) -> bool {
    let line = line.to_lowercase();
    names.iter().any(|name| {
        line.match_indices(name.as_str()).any(|(at, found)| {
            let before = line[..at].chars().next_back();
            let after = line[at + found.len()..].chars().next();
            !before.is_some_and(char::is_alphanumeric) && !after.is_some_and(char::is_alphanumeric)
        })
    })
}

/// The live log and its rotated files, `liamd.log.1` and on.
fn log_files(log_file: &Path) -> io::Result<Vec<PathBuf>> {
    let (Some(dir), Some(name)) = (log_file.parent(), log_file.file_name()) else {
        return Ok(Vec::new());
    };
    let rotated = format!("{}.", name.to_string_lossy());
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error),
    };
    let mut files = Vec::new();
    for entry in entries {
        let entry = entry?;
        let found = entry.file_name().to_string_lossy().into_owned();
        let is_rotated = found
            .strip_prefix(&rotated)
            .is_some_and(|suffix| suffix.parse::<usize>().is_ok());
        if entry.file_type()?.is_file() && (entry.file_name() == name || is_rotated) {
            files.push(entry.path());
        }
    }
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn log_with(lines: &str) -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("liamd.log");
        fs::write(&file, lines).unwrap();
        (dir, file)
    }

    #[test]
    fn only_the_lines_that_name_the_subject_as_a_word_go() {
        // Arrange
        let (_dir, file) = log_with("a subject=\"Al\"\nalso kept\nb al: failed\nlast");

        // Act
        let dropped = forget_subject(&file, " AL ").unwrap();

        // Assert
        assert_eq!(dropped, 2);
        assert_eq!(fs::read_to_string(&file).unwrap(), "also kept\nlast");
    }

    #[test]
    fn a_name_with_a_quote_is_found_as_a_field_escapes_it() {
        // Arrange
        let (_dir, file) = log_with("subject=\"the \\\"boss\\\"\"\nkept\n");

        // Act
        let dropped = forget_subject(&file, "the \"boss\"").unwrap();

        // Assert
        assert_eq!(dropped, 1);
        assert_eq!(fs::read_to_string(&file).unwrap(), "kept\n");
    }

    #[test]
    fn a_log_that_is_not_there_and_a_blank_subject_change_nothing() {
        // Arrange
        let (dir, file) = log_with("one\n");

        // Act
        let missing = forget_subject(&dir.path().join("none/liamd.log"), "one").unwrap();
        let blank = forget_subject(&file, "  ").unwrap();

        // Assert
        assert_eq!((missing, blank), (0, 0));
        assert_eq!(fs::read_to_string(&file).unwrap(), "one\n");
    }
}
