// SPDX-License-Identifier: Apache-2.0
//! Taking a deleted subject's name out of the daemon log. Earlier versions
//! logged the subject of each entity page they rebuilt, so the files on disk
//! can still name it.

use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

const NEWLINE: u8 = b'\n';

/// Drops every line with a field that holds the name `subject` from the log at
/// `log_file` and from its rotated files, and returns how many went. Each file
/// is rewritten in place, because this process may be appending to it.
pub fn forget_subject(log_file: &Path, subject: &str) -> io::Result<usize> {
    let Some(name) = NameFields::of(subject) else {
        return Ok(0);
    };
    let mut dropped = 0;
    for file in log_files(log_file)? {
        let bytes = fs::read(&file)?;
        let mut kept = Vec::with_capacity(bytes.len());
        let mut removed = 0;
        for line in bytes.split_inclusive(|byte| *byte == NEWLINE) {
            if name.are_in(&String::from_utf8_lossy(line)) {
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

/// The fields that held the name of a subject, as each was written: `subject`
/// quoted and escaped, `entity` as it is, with `mentions` or nothing after it.
struct NameFields {
    quoted: String,
    plain: String,
}

impl NameFields {
    /// `None` for a blank subject, which names nothing.
    fn of(subject: &str) -> Option<Self> {
        let name = subject.trim().to_lowercase();
        (!name.is_empty()).then(|| Self {
            quoted: format!(" subject={name:?}"),
            plain: format!(" entity={name}"),
        })
    }

    fn are_in(&self, line: &str) -> bool {
        let line = line.trim_end_matches(['\r', '\n']).to_lowercase();
        line.contains(&self.quoted)
            || line.match_indices(&self.plain).any(|(at, found)| {
                let rest = &line[at + found.len()..];
                rest.is_empty() || rest.starts_with(" mentions=")
            })
    }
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
    fn only_the_lines_whose_name_field_is_the_subject_go() {
        // Arrange
        let named = "WARN liamd: entity resynthesis failed subject=\"Al\" error=down\n\
                     DEBUG liamd::mcp: building the entity page entity=AL mentions=2\n\
                     DEBUG liamd::mcp: the entity has no mention, so it gets no page entity=al\n";
        let kept = "INFO liamd: al started\n\
                    INFO liamd: entity resynthesized subject=\"Al Smith\"\n\
                    DEBUG liamd::mcp: building the entity page entity=Al Smith mentions=2\n\
                    INFO liamd: store purged store=\"al\"";
        let (_dir, file) = log_with(&format!("{named}{kept}"));

        // Act
        let dropped = forget_subject(&file, " AL ").unwrap();

        // Assert
        assert_eq!(dropped, 3);
        assert_eq!(fs::read_to_string(&file).unwrap(), kept);
    }

    #[test]
    fn a_name_is_found_in_the_lines_the_daemons_log_format_writes() {
        // Arrange: the three shapes earlier versions logged a name in.
        let (_dir, file) = log_with("");
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::DEBUG)
            .with_writer(std::sync::Mutex::new(fs::File::create(&file).unwrap()))
            .with_ansi(false)
            .compact()
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            let (subject, error) = ("Al \"Ace\"", "down");
            tracing::warn!(subject, %error, "entity resynthesis failed");
            tracing::debug!(entity = %subject, mentions = 2, "building the entity page");
            tracing::debug!(entity = %subject, "the entity has no mention, so it gets no page");
        });
        let written = fs::read_to_string(&file).unwrap();

        // Act
        let dropped = forget_subject(&file, "al \"ace\"").unwrap();

        // Assert
        assert_eq!(dropped, 3, "{written}");
        assert_eq!(fs::read_to_string(&file).unwrap(), "");
    }

    #[test]
    fn a_subject_named_like_a_level_or_a_field_keeps_every_line_about_others() {
        // Arrange
        let lines = "INFO liamd: entity resynthesized subject=\"Bob\"\n";
        let (_dir, file) = log_with(lines);

        // Act
        let dropped: usize = ["info", "liamd", "subject", "entity"]
            .into_iter()
            .map(|subject| forget_subject(&file, subject).unwrap())
            .sum();

        // Assert
        assert_eq!(dropped, 0);
        assert_eq!(fs::read_to_string(&file).unwrap(), lines);
    }

    #[test]
    fn a_name_with_a_quote_is_found_as_a_field_escapes_it() {
        // Arrange
        let (_dir, file) = log_with("INFO liamd: failed subject=\"the \\\"boss\\\"\"\nkept\n");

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
