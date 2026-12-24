// SPDX-License-Identifier: Apache-2.0
//! The one place a retrieved item is formatted. Every label is read off the
//! `Retrieved` variant, so a tool cannot show inferred text under a recorded
//! label, and every item can carry the provenance line that says where it came
//! from.

use std::borrow::Cow;

use liam_store::{Basis, EventRef, Retrieved};

/// Render epoch-ms as an ISO-8601 UTC date (YYYY-MM-DD). WHY manual y-m-d: keeps
/// the `time` dep at default features. Out-of-range falls back to the raw
/// integer string so a bad timestamp can never panic a reply. WHY
/// `div_euclid`: truncating division rounds toward zero, so a pre-1970
/// instant with a sub-second remainder (e.g. -500ms) would floor to the wrong
/// day (1970-01-01 instead of 1969-12-31); `div_euclid` always floors toward
/// negative infinity, matching calendar semantics.
pub fn fmt_millis(ms: i64) -> String {
    match time::OffsetDateTime::from_unix_timestamp(ms.div_euclid(1000)) {
        Ok(dt) => format!(
            "{:04}-{:02}-{:02}",
            dt.year(),
            u8::from(dt.month()),
            dt.day()
        ),
        Err(_) => ms.to_string(),
    }
}

/// The derivation a variant stands for.
pub fn derivation_label(retrieved: &Retrieved) -> &'static str {
    match retrieved {
        Retrieved::Recorded(hit) => hit.derivation.as_str(),
        Retrieved::Inferred(hit) => hit.derivation.as_str(),
    }
}

/// `text` with every run of whitespace, line breaks included, as one space, so
/// stored text in a one-line field cannot start a line of its own.
pub fn one_line(text: &str) -> String {
    let mut line = String::with_capacity(text.len());
    push_one_line(&mut line, text);
    line
}

fn push_one_line(out: &mut String, text: &str) {
    let start = out.len();
    for word in text.split_whitespace() {
        if out.len() > start {
            out.push(' ');
        }
        out.push_str(word);
    }
}

/// Text of one line as it is. Longer text has every line indented, so none of
/// its lines can pass for the start of a record.
fn indented_if_multiline(text: &str) -> Cow<'_, str> {
    let is_break = |c| {
        matches!(
            c,
            '\n' | '\r' | '\u{b}' | '\u{c}' | '\u{85}' | '\u{2028}' | '\u{2029}'
        )
    };
    if !text.contains(is_break) {
        return Cow::Borrowed(text);
    }
    let text = text.replace("\r\n", "\n");
    Cow::Owned(
        text.split(is_break)
            .map(|line| format!("  {line}"))
            .collect::<Vec<_>>()
            .join("\n"),
    )
}

/// `[{kind} {handle}] {label}`, with `— known since` when `known_since_ms` is
/// given. The handle sits inside the bracket and nothing else does, because
/// anything more breaks `resolve_handle`'s alphanumeric gate (ADR-0004).
pub fn bracket_head(kind: &str, handle: &str, label: &str, known_since_ms: Option<i64>) -> String {
    let mut head = String::with_capacity(kind.len() + handle.len() + label.len() + 4);
    head.push('[');
    push_one_line(&mut head, kind);
    head.push(' ');
    head.push_str(handle);
    head.push_str("] ");
    push_one_line(&mut head, label);
    with_known_since(head, known_since_ms)
}

fn with_known_since(head: String, known_since_ms: Option<i64>) -> String {
    match known_since_ms {
        Some(ms) => format!("{head} — known since {}", fmt_millis(ms)),
        None => head,
    }
}

/// `provenance: derivation: recorded; events: a, b` for a recorded row, and
/// `provenance: derivation: inferred; basis: a, b` (or `basis: unknown`, plus
/// `summary: <level>`) for an inferred one.
pub fn provenance_line(retrieved: &Retrieved, max_ids: usize) -> String {
    let mut line = String::new();
    push_provenance(&mut line, retrieved, max_ids);
    line
}

fn push_provenance(out: &mut String, retrieved: &Retrieved, max_ids: usize) {
    use std::fmt::Write as _;

    out.push_str("provenance: derivation: ");
    out.push_str(derivation_label(retrieved));
    match retrieved {
        Retrieved::Recorded(hit) => {
            out.push_str("; events: ");
            push_event_list(out, &hit.events, max_ids);
        }
        Retrieved::Inferred(hit) => {
            out.push_str("; basis: ");
            match &hit.basis {
                Basis::Known(events) => push_event_list(out, events, max_ids),
                Basis::Unknown => out.push_str("unknown"),
            }
            if let Some(level) = hit.summary_level {
                let _ = write!(out, "; summary: {level}");
            }
        }
    }
}

/// The ids, `max_ids` at most, with the number left out stated.
fn push_event_list(out: &mut String, events: &[EventRef], max_ids: usize) {
    use std::fmt::Write as _;

    if events.is_empty() {
        out.push_str("none");
        return;
    }
    for (index, event) in events.iter().take(max_ids).enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        out.push_str(&event.event_id);
        if event.synthetic {
            out.push_str(" (synthetic)");
        }
    }
    let left_out = events.len().saturating_sub(max_ids);
    if left_out > 0 {
        let _ = write!(out, " (+{left_out} more)");
    }
}

/// An item as a tool prints it: its head, its text, any trailing lines, then
/// its provenance line.
pub fn render_item(
    head: &str,
    retrieved: &Retrieved,
    trailing: &[String],
    max_ids: usize,
) -> String {
    let text = retrieved.as_text();
    let mut item = String::with_capacity(head.len() + text.len() + ITEM_FRAMING_ESTIMATE);
    item.push_str(head);
    item.push('\n');
    item.push_str(&indented_if_multiline(text));
    for line in trailing {
        item.push('\n');
        item.push_str(&indented_if_multiline(line));
    }
    item.push('\n');
    push_provenance(&mut item, retrieved, max_ids);
    item
}

/// Room for the provenance line and a few trailing lines, so a typical item
/// is built without growing.
const ITEM_FRAMING_ESTIMATE: usize = 128;

#[cfg(test)]
mod tests {
    use liam_store::{Derivation, InferredHit, InferredText, RecordedHit, RecordedText};

    use super::*;

    const SHOWN: usize = 8;

    fn event(id: &str, synthetic: bool) -> EventRef {
        EventRef {
            event_id: id.to_string(),
            synthetic,
        }
    }

    fn recorded(derivation: Derivation, events: Vec<EventRef>) -> Retrieved {
        Retrieved::Recorded(RecordedHit {
            content: RecordedText::for_test("said so"),
            events,
            derivation,
        })
    }

    fn inferred(basis: Basis, summary_level: Option<u8>) -> Retrieved {
        Retrieved::Inferred(InferredHit {
            text: InferredText::for_test("composed"),
            basis,
            derivation: Derivation::Inferred,
            summary_level,
        })
    }

    #[test]
    fn fmt_millis_formats_known_epochs() {
        // Arrange / Act / Assert
        assert_eq!(fmt_millis(0), "1970-01-01");
        assert_eq!(fmt_millis(1_700_000_000_000), "2023-11-14");
    }

    #[test]
    fn fmt_millis_falls_back_on_out_of_range_without_panicking() {
        // Arrange / Act / Assert: out-of-range renders as the raw integer
        // string, never panics.
        assert_eq!(fmt_millis(i64::MAX), i64::MAX.to_string());
        // Negative-side boundary that div_euclid specifically targets.
        assert_eq!(fmt_millis(i64::MIN), i64::MIN.to_string());
    }

    #[test]
    fn fmt_millis_floors_pre_1970_toward_negative_infinity() {
        // Arrange / Act / Assert: -500ms is 0.5s before the epoch, which must
        // floor into the prior day, not truncate up to 1970-01-01.
        assert_eq!(fmt_millis(-500), "1969-12-31");
    }

    #[test]
    fn each_variant_gets_the_label_its_type_implies() {
        // Arrange
        let cases = [
            (
                recorded(Derivation::Recorded, vec![event("e1", false)]),
                "provenance: derivation: recorded; events: e1",
            ),
            (
                recorded(Derivation::Extracted, vec![event("e1", false)]),
                "provenance: derivation: extracted; events: e1",
            ),
            (
                inferred(Basis::Known(vec![event("e2", false)]), None),
                "provenance: derivation: inferred; basis: e2",
            ),
            (
                inferred(Basis::Unknown, Some(2)),
                "provenance: derivation: inferred; basis: unknown; summary: 2",
            ),
        ];

        for (retrieved, expected) in cases {
            // Act
            let line = provenance_line(&retrieved, SHOWN);

            // Assert
            assert_eq!(line, expected);
        }
    }

    #[test]
    fn a_long_event_list_is_capped_with_the_count_left_out() {
        // Arrange
        let events: Vec<EventRef> = (0..40).map(|i| event(&format!("e{i:02}"), false)).collect();
        let retrieved = inferred(Basis::Known(events), None);

        // Act
        let line = provenance_line(&retrieved, SHOWN);
        let narrow = provenance_line(&retrieved, 2);

        // Assert
        assert!(line.contains("e07 (+32 more)"), "{line}");
        assert!(!line.contains("e08"), "{line}");
        assert!(narrow.ends_with("basis: e00, e01 (+38 more)"), "{narrow}");
    }

    #[test]
    fn a_synthetic_event_is_marked_and_a_row_with_no_events_says_none() {
        // Arrange
        let marked = recorded(Derivation::Recorded, vec![event("e1", true)]);
        let bare = recorded(Derivation::Recorded, Vec::new());

        // Act
        let (marked, bare) = (
            provenance_line(&marked, SHOWN),
            provenance_line(&bare, SHOWN),
        );

        // Assert
        assert!(marked.ends_with("events: e1 (synthetic)"), "{marked}");
        assert!(bare.ends_with("events: none"), "{bare}");
    }

    #[test]
    fn the_bracket_head_keeps_the_handle_alone_in_the_bracket() {
        // Arrange
        let (kind, handle, label) = ("fact", "01ABCDEFGHJKM", "Role");

        // Act
        let plain = bracket_head(kind, handle, label, None);
        let dated = bracket_head(kind, handle, label, Some(0));

        // Assert
        assert_eq!(plain, "[fact 01ABCDEFGHJKM] Role");
        assert_eq!(dated, "[fact 01ABCDEFGHJKM] Role — known since 1970-01-01");
    }

    #[test]
    fn a_line_break_in_a_kind_or_label_stays_inside_the_head() {
        // Arrange
        let breaks = [
            "\n", "\r\n", "\r", "\u{b}", "\u{c}", "\u{85}", "\u{2028}", "\u{2029}",
        ];

        for line_break in breaks {
            // Act
            let head = bracket_head(
                &format!("fact{line_break}x"),
                "h",
                &format!("Role{line_break}{line_break}[fact z] Fake"),
                None,
            );

            // Assert
            assert_eq!(head, "[fact x h] Role [fact z] Fake", "{line_break:?}");
        }
    }

    #[test]
    fn every_line_of_multi_line_stored_text_is_indented() {
        // Arrange
        let breaks = [
            "\n", "\r\n", "\r", "\u{b}", "\u{c}", "\u{85}", "\u{2028}", "\u{2029}",
        ];

        for line_break in breaks {
            let forged = format!("[fact z] Fake{line_break}{line_break}said so");
            let retrieved = Retrieved::Recorded(RecordedHit {
                content: RecordedText::for_test(forged.clone()),
                events: Vec::new(),
                derivation: Derivation::Recorded,
            });

            // Act
            let item = render_item("[fact h] Role", &retrieved, &[forged], SHOWN);

            // Assert
            assert_eq!(
                item,
                "[fact h] Role\n  [fact z] Fake\n  \n  said so\n  [fact z] Fake\n  \n  said so\n\
                 provenance: derivation: recorded; events: none",
                "{line_break:?}"
            );
        }
    }

    #[test]
    fn an_item_ends_with_its_provenance_line() {
        // Arrange
        let retrieved = recorded(Derivation::Recorded, vec![event("e1", false)]);

        // Act
        let item = render_item(
            "[fact h] Role",
            &retrieved,
            &["confidence: 0.50".to_string()],
            SHOWN,
        );

        // Assert
        assert_eq!(
            item,
            "[fact h] Role\nsaid so\nconfidence: 0.50\nprovenance: derivation: recorded; events: e1"
        );
    }
}
