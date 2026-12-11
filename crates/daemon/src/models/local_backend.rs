// SPDX-License-Identifier: Apache-2.0
//! The in-process embedder behind the `onnx` feature. This is the only file
//! that knows whether the feature is on: the rest of the daemon calls these
//! functions, and a build without the feature gets errors that name it.

pub(super) use backend::{
    download_in_progress, ensure_available, files_cached, load, validate_dims,
};

#[cfg(feature = "onnx")]
mod backend {
    use std::sync::Arc;
    use std::time::Duration;

    use liam_model::{ArcticEmbedder, Embedder, NoticeCaller};

    pub fn ensure_available() -> anyhow::Result<()> {
        Ok(())
    }

    pub fn validate_dims(dims: usize) -> anyhow::Result<()> {
        Ok(ArcticEmbedder::validate_dims(dims)?)
    }

    pub fn load(
        dims: usize,
        cache_dir: &str,
        caller: NoticeCaller,
    ) -> anyhow::Result<Arc<dyn Embedder>> {
        Ok(Arc::new(ArcticEmbedder::load(dims, cache_dir, caller)?))
    }

    pub fn files_cached(cache_dir: &str) -> bool {
        ArcticEmbedder::files_cached(cache_dir)
    }

    pub fn download_in_progress(cache_dir: &str, within: Duration) -> bool {
        ArcticEmbedder::download_in_progress(cache_dir, within)
    }
}

#[cfg(not(feature = "onnx"))]
mod backend {
    use std::sync::Arc;
    use std::time::Duration;

    use liam_model::{Embedder, NoticeCaller};

    use crate::models::{LOCAL_PROVIDER, NONE_PROVIDER, ONNX_FEATURE};

    fn unavailable() -> anyhow::Error {
        anyhow::anyhow!(
            "embedder.provider = {LOCAL_PROVIDER:?} needs the {ONNX_FEATURE:?} cargo feature, \
             which this build lacks; set embedder.provider = {NONE_PROVIDER:?} or install a \
             build with the feature"
        )
    }

    pub fn ensure_available() -> anyhow::Result<()> {
        Err(unavailable())
    }

    pub fn validate_dims(_dims: usize) -> anyhow::Result<()> {
        ensure_available()
    }

    pub fn load(
        _dims: usize,
        _cache_dir: &str,
        _caller: NoticeCaller,
    ) -> anyhow::Result<Arc<dyn Embedder>> {
        Err(unavailable())
    }

    pub fn files_cached(_cache_dir: &str) -> bool {
        false
    }

    pub fn download_in_progress(_cache_dir: &str, _within: Duration) -> bool {
        false
    }
}
