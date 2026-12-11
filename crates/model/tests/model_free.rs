// SPDX-License-Identifier: Apache-2.0
//! What the crate offers when the `onnx` feature is off, and still offers when
//! it is on: the model id and the notice caller live outside the ONNX modules.

use liam_model::embedder::{NoticeCaller, EMBEDDER_MODEL_ID};

#[test]
fn the_model_id_resolves_without_the_runtime() {
    // Arrange / Act
    let id = EMBEDDER_MODEL_ID;

    // Assert
    assert_eq!(id, "Snowflake/snowflake-arctic-embed-m-v2.0");
}

#[test]
fn the_notice_caller_resolves_without_the_runtime() {
    // Arrange / Act
    let caller = NoticeCaller::Daemon;

    // Assert
    assert_ne!(caller, NoticeCaller::Setup);
}
