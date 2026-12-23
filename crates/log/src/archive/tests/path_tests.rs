// SPDX-License-Identifier: Apache-2.0
//! Where the manifest says an archived partition is, after the store moved.

use super::*;

const DATA_DIR: &str = "data";
const LOG_DIR: &str = "log";

/// The fixture log moved to `<root>/data/log`, archived into `archive`.
async fn archived_store(root: &Path, archive: &Path) -> Vec<(LogOffset, LogEvent)> {
    let env = Env::new();
    let logged = env.write(&events_by_age()).await;
    let data = root.join(DATA_DIR);
    fs::create_dir_all(&data).unwrap();
    fs::create_dir_all(archive).unwrap();
    fs::rename(env.log(), data.join(LOG_DIR)).unwrap();
    archive_partitions(&data.join(LOG_DIR), archive, POLICY, NOW, &NoFault).unwrap();
    logged
}

async fn scan_log(log: &Path) -> (Vec<(LogOffset, LogEvent)>, Option<ReaderError>) {
    drain(SequentialScanReader::local(log).unwrap().scan(None)).await
}

#[tokio::test]
async fn a_data_directory_moved_with_its_archive_still_reads_every_event() {
    // Arrange
    let root = tempfile::tempdir().unwrap();
    let logged = archived_store(root.path(), &root.path().join(DATA_DIR).join("archive")).await;
    let restored = root.path().join("restored");

    // Act
    fs::rename(root.path().join(DATA_DIR), &restored).unwrap();
    let (scanned, error) = scan_log(&restored.join(LOG_DIR)).await;

    // Assert
    assert!(error.is_none(), "{error:?}");
    assert_eq!(scanned, logged);
}

#[tokio::test]
async fn an_archive_outside_the_data_directory_is_still_found_after_the_data_moves() {
    // Arrange
    let root = tempfile::tempdir().unwrap();
    let logged = archived_store(root.path(), &root.path().join("cold")).await;
    let restored = root.path().join("nested").join("restored");
    fs::create_dir_all(root.path().join("nested")).unwrap();

    // Act
    fs::rename(root.path().join(DATA_DIR), &restored).unwrap();
    let (scanned, error) = scan_log(&restored.join(LOG_DIR)).await;

    // Assert
    assert!(error.is_none(), "{error:?}");
    assert_eq!(scanned, logged);
}

#[test]
fn a_manifest_holding_an_absolute_path_reads_it_unchanged() {
    // Arrange
    let env = Env::new();
    let listed = ArchivedPartition {
        sequence: 0,
        events: 2,
        path: env.archive().join(parquet_name(0)),
    };
    let bytes = postcard::to_stdvec(&ManifestFile {
        version: MANIFEST_VERSION,
        partitions: vec![listed.clone()],
    })
    .unwrap();
    fs::write(env.log().join(MANIFEST_FILE), bytes).unwrap();

    // Act
    let manifest = read_manifest(env.log()).unwrap();

    // Assert
    assert_eq!(manifest, vec![listed]);
}

#[tokio::test]
async fn an_outside_archive_configured_through_the_data_directory_survives_a_move() {
    // Arrange
    let root = tempfile::tempdir().unwrap();
    let archive = root.path().join(DATA_DIR).join("..").join("cold");
    fs::create_dir_all(root.path().join(DATA_DIR)).unwrap();
    let logged = archived_store(root.path(), &archive).await;
    let restored = root.path().join("nested").join("restored");
    fs::create_dir_all(root.path().join("nested")).unwrap();

    // Act
    fs::rename(root.path().join(DATA_DIR), &restored).unwrap();
    let (scanned, error) = scan_log(&restored.join(LOG_DIR)).await;

    // Assert
    assert!(error.is_none(), "{error:?}");
    assert_eq!(scanned, logged);
}
