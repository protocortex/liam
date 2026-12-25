// SPDX-License-Identifier: Apache-2.0
//! Entity page building and the maintenance tick that rebuilds stale pages.
//!
//! Nothing here depends on the MCP server: each part takes the narrow things
//! it needs, so the consolidation job can run it without one.

pub(crate) mod page;
pub(crate) mod steps;
#[cfg(test)]
pub(crate) mod test_support;
