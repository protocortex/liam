// SPDX-License-Identifier: Apache-2.0
//! liam-model: embedding for liam.
//!
//! The store is model-free by design. This crate holds the `Embedder` trait
//! plus its adapters, so the daemon can embed before writing without the store
//! ever depending on a model runtime.

#[cfg(feature = "onnx")]
mod arctic;
#[cfg(feature = "onnx")]
mod blocking;
#[cfg(feature = "onnx")]
mod download_notice;
pub mod embedder;
pub mod error;
#[cfg(feature = "onnx")]
mod onnx_pinned;
#[cfg(feature = "onnx")]
mod pinned_verify;

#[cfg(feature = "onnx")]
pub use arctic::ArcticEmbedder;
pub use embedder::{Embedder, MockEmbedder, NoticeCaller, TextKind, EMBEDDER_MODEL_ID};
pub use error::{ModelError, Result};
#[cfg(feature = "onnx")]
pub use onnx_pinned::{PinnedFile, PinnedOnnxModel, ARCTIC_EMBED_M_V2};
#[cfg(feature = "onnx")]
pub use pinned_verify::verify_pinned_file;
