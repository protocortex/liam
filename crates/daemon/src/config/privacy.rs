// SPDX-License-Identifier: Apache-2.0
//! The privacy policy the provider gate applies.

use std::collections::BTreeMap;

use serde::Deserialize;
#[cfg(test)]
use serde::Serialize;

/// The gate every item passes before it goes into a provider's prompt.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[cfg_attr(test, derive(Serialize))]
#[serde(default, deny_unknown_fields)]
pub struct PrivacyConfig {
    /// Scopes whose items may be sent. A scope covers its descendants:
    /// `work` covers `work/liam`. The unscoped group is the empty string.
    pub allowed_scopes: Vec<String>,
    /// Producers whose items are never sent, in any scope.
    pub local_only_sources: Vec<String>,
    /// The region each provider processes requests in, as the operator
    /// declares it.
    pub provider_regions: BTreeMap<String, String>,
    /// For a scope (and its descendants), the regions it may be sent to.
    pub attested_regions: BTreeMap<String, Vec<String>>,
}
