// SPDX-License-Identifier: Apache-2.0
//! The disk sizing guide must keep the write rate it tells operators to plan for.

const PLANNING_RATE: &str = "about 1 GB of database per 270,000 writes";

#[test]
fn disk_and_retention_doc_states_the_planning_write_rate() {
    // Arrange
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/operations/disk-and-retention.md"
    );

    // Act
    let doc = std::fs::read_to_string(path).expect("the disk guide exists");

    // Assert
    assert!(doc.contains(PLANNING_RATE), "missing: {PLANNING_RATE}");
}
