// SPDX-License-Identifier: Apache-2.0
//! The internals shared by the two binaries this crate ships.
//!
//! `liamd` is the daemon that serves memory over MCP. `liam` is the
//! user-facing command line tool. They run at different times, but they have
//! to agree exactly on two things: how `liam.toml` is read, and where models
//! are stored. So those two modules live here rather than inside either
//! binary.
//!
//! That agreement is not a style preference. If the CLI resolved
//! `embedder.cache_dir` even slightly differently from the daemon, `liam
//! setup` would download several gigabytes to one directory and the
//! daemon would then re-download them to another, with nothing in either
//! process able to notice. The unexpanded-tilde bug did exactly that once
//! already, from a single missed call site.
//!
//! The store lock is shared for a third reason: `liam rebuild` rewrites the
//! projection, so it must take the same lock the daemon holds for as long as
//! it runs. The event log assembly is shared because `liamd` and `liam rebuild`
//! must build the writer, the reader and the dedup filter the same way to open
//! the same log. The stderr logging setup is shared so `liam` reports failures
//! the way the daemon does.
//!
//! The retrieval eval harness is shared for the same reason: `liam` will run
//! it from the command line and the tests run it with a mock embedder. Nothing in
//! `liamd` calls it, so the daemon does not link or initialise it.
//!
//! The delete job file is shared because a rollback in `liam upgrade` that brings
//! deleted data back reopens the jobs that `liamd` then runs.
//!
//! Everything else the daemon owns (the MCP surface, the socket transport)
//! stays private to the `liamd` binary, because the CLI has no business
//! reaching into it.

#[cfg(test)]
mod baseline;
pub mod claude_plugin;
pub mod config;
pub mod consolidation;
pub mod delete_job;
pub mod doctor;
pub mod embedder_fingerprint;
pub mod embedder_start;
pub mod encrypt_log;
pub mod event_log;
pub mod health;
pub mod idle_release;
pub mod lexical;
pub mod memory_relief;
pub mod models;
pub mod recall;
pub mod receipt;
pub mod retrieval_eval;
pub mod service;
pub mod setup;
pub mod state_dir;
pub mod store_open;
pub mod storelock;
pub mod system_ram;
pub mod telemetry;
#[cfg(test)]
mod test_events;
#[cfg(test)]
mod test_logs;
pub mod uninstall;
pub mod upgrade;
