// SPDX-License-Identifier: Apache-2.0

//! Streaming reads of a WAL segment: one record at a time through a reused
//! buffer, classified exactly like the whole-file scan.

use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::event::LogEvent;
use crate::wal::{is_torn_tail, parse_header, FrameHeader, WalError, HEADER_BYTES};

#[cfg(test)]
thread_local! {
    static FRAMES_READ: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A record-by-record reader over one WAL file.
///
/// Every read is bounded by `len`, the file length when the reader was opened
/// or last refreshed, so bytes appended or left over past it are never read.
pub(crate) struct FrameReader {
    path: PathBuf,
    reader: BufReader<File>,
    payload: Vec<u8>,
    len: u64,
    offset: u64,
    ended: bool,
}

/// What `FrameReader::next_frame` found at the current position.
pub(crate) enum Next<'a> {
    /// The payload of the next valid record.
    Frame(&'a [u8]),
    /// No more records; `FrameReader::offset` is the length of the valid prefix.
    End,
}

/// The outcome of validating a whole segment.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct SegmentCount {
    pub(crate) records: u64,
    pub(crate) valid_len: u64,
}

enum Step {
    Frame,
    End,
}

impl FrameReader {
    /// Opens the segment; `None` when the file is gone.
    pub(crate) fn open(path: &Path) -> io::Result<Option<Self>> {
        let file = match File::open(path) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error),
        };
        let len = file.metadata()?.len();
        Ok(Some(Self {
            path: path.to_path_buf(),
            reader: BufReader::new(file),
            payload: Vec::new(),
            len,
            offset: 0,
            ended: false,
        }))
    }

    /// The next valid record, classified like the whole-file scan: a torn
    /// final record or a damaged tail ends the stream, damage followed by a
    /// valid record is `Corrupt`. The payload borrows a buffer reused by the
    /// next call.
    pub(crate) fn next_frame(&mut self) -> Result<Next<'_>, WalError> {
        if self.ended {
            return Ok(Next::End);
        }
        let step = match self.advance() {
            Ok(step) => step,
            Err(error) => {
                // Leave the position at `offset` so a retry reports the same error.
                self.reader.seek(SeekFrom::Start(self.offset))?;
                return Err(error);
            }
        };
        match step {
            Step::Frame => {
                #[cfg(test)]
                FRAMES_READ.with(|count| count.set(count.get() + 1));
                Ok(Next::Frame(&self.payload))
            }
            Step::End => {
                self.ended = true;
                Ok(Next::End)
            }
        }
    }

    /// The next valid record decoded, with the offset it starts at; `None`
    /// at the end of the stream.
    pub(crate) fn next_event(&mut self) -> Result<Option<(u64, LogEvent)>, WalError> {
        let start = self.offset;
        let decoded = match self.next_frame()? {
            Next::Frame(payload) => LogEvent::decode(payload),
            Next::End => return Ok(None),
        };
        decoded
            .map(|event| Some((start, event)))
            .map_err(|source| WalError::Decode {
                segment: self.path.clone(),
                offset: start,
                source,
            })
    }

    /// Goes back to the first record and re-reads the file length from the
    /// open descriptor.
    pub(crate) fn rewind(&mut self) -> io::Result<()> {
        self.reader.seek(SeekFrom::Start(0))?;
        self.refresh_len()?;
        self.offset = 0;
        self.ended = false;
        Ok(())
    }

    /// Re-reads the file length from the open descriptor, so a file cut back
    /// since the last read is never read past its new end from buffered bytes.
    pub(crate) fn refresh_len(&mut self) -> io::Result<()> {
        self.len = self.reader.get_ref().metadata()?.len();
        Ok(())
    }

    /// Where the next record starts.
    pub(crate) fn offset(&self) -> u64 {
        self.offset
    }

    /// The file length this reader is bounded by.
    pub(crate) fn len(&self) -> u64 {
        self.len
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    fn advance(&mut self) -> Result<Step, WalError> {
        let remaining = self.len.saturating_sub(self.offset);
        if remaining == 0 {
            return Ok(Step::End);
        }
        if remaining < HEADER_BYTES as u64 {
            return self.after_bad_header(remaining);
        }
        let mut header = [0u8; HEADER_BYTES];
        self.reader.read_exact(&mut header)?;
        let Some(FrameHeader {
            length,
            payload_crc,
        }) = parse_header(&header)
        else {
            return self.after_bad_header(remaining);
        };
        if length as u64 > remaining - HEADER_BYTES as u64 {
            return Ok(Step::End);
        }
        self.payload.clear();
        self.payload.resize(length, 0);
        self.reader.read_exact(&mut self.payload)?;
        let frame_len = (HEADER_BYTES + length) as u64;
        if crc32fast::hash(&self.payload).to_le_bytes() == payload_crc {
            self.offset += frame_len;
            Ok(Step::Frame)
        } else if frame_len == remaining {
            Ok(Step::End)
        } else {
            Err(self.corrupt())
        }
    }

    /// A damaged header leaves its length untrusted, so judge the rest of the
    /// file: a torn tail ends the stream, anything else is corruption.
    fn after_bad_header(&mut self, remaining: u64) -> Result<Step, WalError> {
        self.reader.seek(SeekFrom::Start(self.offset))?;
        let mut rest = Vec::new();
        (&mut self.reader).take(remaining).read_to_end(&mut rest)?;
        if is_torn_tail(&rest) {
            Ok(Step::End)
        } else {
            Err(self.corrupt())
        }
    }

    fn corrupt(&self) -> WalError {
        WalError::Corrupt {
            segment: self.path.clone(),
            offset: self.offset,
        }
    }

    #[cfg(test)]
    pub(crate) fn buffer_capacity(&self) -> usize {
        self.payload.capacity()
    }

    /// Frames returned by `next_frame` on this thread so far.
    #[cfg(test)]
    pub(crate) fn frames_read() -> usize {
        FRAMES_READ.with(std::cell::Cell::get)
    }
}

/// Validates the segment behind `reader` from its current position to the
/// end, decoding and dropping each record.
///
/// A closed segment that is empty or ends in a torn record is damage, as in
/// `read_segment`.
pub(crate) fn count_frames(
    reader: &mut FrameReader,
    closed: bool,
) -> Result<SegmentCount, WalError> {
    if closed && reader.len == 0 {
        return Err(WalError::EmptySegment {
            segment: reader.path.clone(),
        });
    }
    let mut records = 0;
    while reader.next_event()?.is_some() {
        records += 1;
    }
    let valid_len = reader.offset();
    if closed && valid_len != reader.len {
        return Err(WalError::IncompleteSegment {
            segment: reader.path.clone(),
        });
    }
    Ok(SegmentCount { records, valid_len })
}

/// Counts the records of a segment without keeping them; `None` when the file
/// is gone.
pub(crate) fn count_records(path: &Path, closed: bool) -> Result<Option<SegmentCount>, WalError> {
    FrameReader::open(path)?
        .map(|mut reader| count_frames(&mut reader, closed))
        .transpose()
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::event::LogEvent;
    use crate::fixtures::{event, frame_len};
    use crate::wal::{encode_frame, scan_segment, HEADER_BYTES};

    fn frame_of(payload: &[u8]) -> Vec<u8> {
        encode_frame(payload.len() as u32, payload)
    }

    fn encoded(index: usize) -> Vec<u8> {
        event(index).encode().expect("encode event")
    }

    fn records(count: usize) -> Vec<u8> {
        (0..count).flat_map(|i| frame_of(&encoded(i))).collect()
    }

    fn write_segment(dir: &tempfile::TempDir, bytes: &[u8]) -> PathBuf {
        let path = dir.path().join("00000000000000000001.wal");
        fs::write(&path, bytes).expect("write segment");
        path
    }

    /// The error kind and offset, or the frames and valid length.
    #[derive(Debug, PartialEq, Eq)]
    enum Outcome {
        Read {
            frames: Vec<Vec<u8>>,
            valid_len: u64,
        },
        Corrupt(u64),
        Decode(u64),
        Other(String),
    }

    fn classify(error: WalError) -> Outcome {
        match error {
            WalError::Corrupt { offset, .. } => Outcome::Corrupt(offset),
            WalError::Decode { offset, .. } => Outcome::Decode(offset),
            other => Outcome::Other(other.to_string()),
        }
    }

    fn through_scan(path: &Path, bytes: &[u8]) -> Outcome {
        match scan_segment(path, bytes) {
            Ok(scan) => Outcome::Read {
                frames: scan
                    .events
                    .iter()
                    .map(|e| e.encode().expect("encode"))
                    .collect(),
                valid_len: scan.valid_len,
            },
            Err(error) => classify(error),
        }
    }

    fn through_reader(path: &Path) -> Outcome {
        let mut reader = FrameReader::open(path)
            .expect("open")
            .expect("segment exists");
        let mut frames = Vec::new();
        loop {
            let start = reader.offset();
            match reader.next_frame() {
                Ok(Next::Frame(payload)) => {
                    if let Err(source) = LogEvent::decode(payload) {
                        return classify(WalError::Decode {
                            segment: path.to_path_buf(),
                            offset: start,
                            source,
                        });
                    }
                    frames.push(payload.to_vec());
                }
                Ok(Next::End) => {
                    return Outcome::Read {
                        frames,
                        valid_len: reader.offset(),
                    }
                }
                Err(error) => return classify(error),
            }
        }
    }

    fn flipped(mut bytes: Vec<u8>, at: usize) -> Vec<u8> {
        bytes[at] ^= 0xFF;
        bytes
    }

    #[test]
    fn reading_a_segment_through_the_reader_matches_the_whole_file_scan_for_every_fixture_shape() {
        let first = frame_len(&event(0)) as usize;
        let two = records(2);
        let three = records(3);
        let torn_frame = frame_of(&encoded(2));
        let undecodable = frame_of(&[0xFF; 10]);
        let cases: Vec<(&str, Vec<u8>)> = vec![
            ("valid", three.clone()),
            (
                "torn payload",
                [two.clone(), torn_frame[..torn_frame.len() - 5].to_vec()].concat(),
            ),
            (
                "bad payload checksum at eof",
                flipped(three.clone(), three.len() - 1),
            ),
            ("zero filled tail", [two.clone(), vec![0; 40]].concat()),
            (
                "short garbage tail",
                [two.clone(), vec![0xAB; HEADER_BYTES - 5]].concat(),
            ),
            (
                "long garbage tail",
                [two.clone(), vec![0xAB; 3 * HEADER_BYTES]].concat(),
            ),
            ("corrupt header mid file", flipped(three.clone(), 4)),
            (
                "bad payload checksum mid file",
                flipped(three.clone(), first + HEADER_BYTES),
            ),
            (
                "undecodable valid frame",
                [records(1), undecodable.clone()].concat(),
            ),
            (
                "undecodable valid frame then valid",
                [records(1), undecodable, frame_of(&encoded(2))].concat(),
            ),
            ("empty", Vec::new()),
        ];
        for (name, bytes) in cases {
            // Arrange
            let dir = tempfile::tempdir().expect("tempdir");
            let path = write_segment(&dir, &bytes);

            // Act
            let expected = through_scan(&path, &bytes);
            let actual = through_reader(&path);

            // Assert
            assert_eq!(actual, expected, "shape: {name}");
        }
    }

    #[test]
    fn counting_a_segment_cut_at_every_byte_offset_equals_the_scan() {
        // Arrange
        let bytes = records(50);
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("00000000000000000001.wal");
        for cut in 0..=bytes.len() {
            fs::write(&path, &bytes[..cut]).expect("write cut segment");

            // Act
            let count = count_records(&path, false).expect("count").expect("exists");

            // Assert
            let scan = scan_segment(&path, &bytes[..cut]).expect("scan");
            assert_eq!(count.records, scan.events.len() as u64, "cut {cut}");
            assert_eq!(count.valid_len, scan.valid_len, "cut {cut}");
        }
    }

    #[test]
    fn a_missing_file_has_no_reader_and_no_count() {
        // Arrange
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("00000000000000000001.wal");

        // Act
        let reader = FrameReader::open(&path).expect("open");
        let count = count_records(&path, true).expect("count");

        // Assert
        assert!(reader.is_none());
        assert_eq!(count, None);
    }

    #[test]
    fn a_closed_empty_segment_is_an_error() {
        // Arrange
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write_segment(&dir, &[]);

        // Act
        let error = count_records(&path, true).expect_err("empty closed segment");

        // Assert
        assert!(matches!(error, WalError::EmptySegment { .. }), "{error}");
    }

    #[test]
    fn a_closed_segment_with_a_torn_tail_is_incomplete_but_an_open_one_is_not() {
        // Arrange
        let dir = tempfile::tempdir().expect("tempdir");
        let bytes = [records(2), vec![0; 3]].concat();
        let path = write_segment(&dir, &bytes);

        // Act
        let closed = count_records(&path, true).expect_err("torn closed segment");
        let open = count_records(&path, false).expect("count").expect("exists");

        // Assert
        assert!(
            matches!(closed, WalError::IncompleteSegment { .. }),
            "{closed}"
        );
        assert_eq!(open.records, 2);
    }

    #[test]
    fn a_closed_segment_with_one_record_counts_it_and_spans_the_whole_file() {
        // Arrange
        let dir = tempfile::tempdir().expect("tempdir");
        let bytes = records(1);
        let path = write_segment(&dir, &bytes);

        // Act
        let count = count_records(&path, true).expect("count").expect("exists");

        // Assert
        assert_eq!(
            count,
            SegmentCount {
                records: 1,
                valid_len: bytes.len() as u64
            }
        );
    }

    #[test]
    fn a_header_claiming_four_gib_on_a_tiny_file_is_a_torn_payload_without_allocating_it() {
        // Arrange
        let dir = tempfile::tempdir().expect("tempdir");
        let length = u32::MAX.to_le_bytes();
        let mut bytes = length.to_vec();
        bytes.extend(crc32fast::hash(&length).to_le_bytes());
        bytes.extend(0u32.to_le_bytes());
        bytes.resize(100, 0);
        let path = write_segment(&dir, &bytes);
        let mut reader = FrameReader::open(&path).expect("open").expect("exists");

        // Act
        let next = reader.next_frame().expect("next frame");

        // Assert
        assert!(matches!(next, Next::End));
        assert_eq!(reader.offset(), 0);
        assert!(reader.buffer_capacity() < 4 * 1024);
    }

    #[test]
    fn reading_large_records_keeps_the_buffer_at_the_size_of_one_payload() {
        // Arrange
        const PAYLOAD: usize = 64 * 1024;
        let dir = tempfile::tempdir().expect("tempdir");
        let bytes: Vec<u8> = (0..50u8)
            .flat_map(|i| frame_of(&vec![i; PAYLOAD]))
            .collect();
        let path = write_segment(&dir, &bytes);
        let mut reader = FrameReader::open(&path).expect("open").expect("exists");
        let before = FrameReader::frames_read();

        // Act
        let mut seen = 0;
        while let Next::Frame(payload) = reader.next_frame().expect("next frame") {
            assert_eq!(payload.len(), PAYLOAD);
            seen += 1;
            // Assert
            assert!(reader.buffer_capacity() < 2 * PAYLOAD, "after frame {seen}");
        }

        // Assert
        assert_eq!(seen, 50);
        assert_eq!(FrameReader::frames_read() - before, 50);
    }

    #[test]
    fn a_reader_that_hit_corruption_reports_the_same_error_again() {
        // Arrange
        let dir = tempfile::tempdir().expect("tempdir");
        let mut bytes = records(3);
        let damaged_at = frame_len(&event(0)) as usize + HEADER_BYTES;
        bytes[damaged_at] ^= 0xFF;
        let path = write_segment(&dir, &bytes);
        let mut reader = FrameReader::open(&path).expect("open").expect("exists");
        assert!(matches!(reader.next_frame(), Ok(Next::Frame(_))));
        let first = reader.next_frame().err().map(classify);

        // Act
        let second = reader.next_frame().err().map(classify);

        // Assert
        assert_eq!(first, Some(Outcome::Corrupt(frame_len(&event(0)))));
        assert_eq!(second, first);
    }

    #[test]
    fn rewinding_restarts_at_the_first_record_and_sees_a_longer_file() {
        // Arrange
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write_segment(&dir, &records(2));
        let mut reader = FrameReader::open(&path).expect("open").expect("exists");
        let first = count_frames(&mut reader, false).expect("first pass");
        fs::write(&path, records(3)).expect("grow segment");

        // Act
        reader.rewind().expect("rewind");
        let second = count_frames(&mut reader, false).expect("second pass");

        // Assert
        assert_eq!(first.records, 2);
        assert_eq!(second.records, 3);
        assert_eq!(second.valid_len, reader.len());
    }

    #[test]
    fn an_ended_reader_keeps_reporting_the_same_end() {
        // Arrange
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write_segment(&dir, &[records(1), vec![0; 20]].concat());
        let mut reader = FrameReader::open(&path).expect("open").expect("exists");
        while let Next::Frame(_) = reader.next_frame().expect("next frame") {}

        // Act
        let again = reader.next_frame().expect("next frame");

        // Assert
        assert!(matches!(again, Next::End));
        assert_eq!(reader.offset(), frame_len(&event(0)));
    }
}
