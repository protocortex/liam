// SPDX-License-Identifier: Apache-2.0
//! The hosted client's settings. Never read from `liam.toml`, where the `[hosted]`
//! section is a removed key, so the client only ever sees the defaults.

use std::collections::BTreeMap;

use serde::Deserialize;
#[cfg(test)]
use serde::Serialize;

use super::pins::ModelPin;
use super::pricing::{Price, Provider};

const DEFAULT_REQUEST_TIMEOUT_SECS: u64 = 60;
/// Four MiB, far above a model answer and far below a memory problem.
const DEFAULT_MAX_RESPONSE_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[cfg_attr(test, derive(Serialize))]
#[serde(default, deny_unknown_fields)]
pub struct HostedConfig {
    pub enabled: bool,
    /// The only hosts a request may go to, each written as the URL shows it:
    /// lowercase, no scheme, no port, no path.
    pub allowed_hosts: Vec<String>,
    /// How long one request may take, answer included.
    pub request_timeout_secs: u64,
    /// The most bytes of a response that are read.
    pub max_response_bytes: usize,
    /// What may leave the machine. Nothing does by default.
    pub privacy: PrivacyConfig,
    /// The dated model id each provider is pinned to.
    pub models: BTreeMap<String, String>,
    /// What each pinned model costs.
    pub prices: PricesConfig,
    /// A provider's key file, an absolute path to a file only the owner can
    /// read. A provider without one is read from the Keychain, under the
    /// service `liam-<provider>`.
    pub key_files: BTreeMap<String, String>,
}

/// `[hosted.prices]`: a versioned price table, so a recorded cost can be tied
/// to the rates it was computed with.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[cfg_attr(test, derive(Serialize))]
#[serde(default, deny_unknown_fields)]
pub struct PricesConfig {
    /// Names this table, for example the month the rates were read.
    pub version: String,
    /// Rates by pinned model id, in millionths of a dollar per million tokens.
    pub models: BTreeMap<String, Price>,
}

/// `[hosted.privacy]`: the gate every item passes before it goes into a hosted
/// prompt.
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

impl Default for HostedConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            allowed_hosts: Vec::new(),
            request_timeout_secs: DEFAULT_REQUEST_TIMEOUT_SECS,
            max_response_bytes: DEFAULT_MAX_RESPONSE_BYTES,
            privacy: PrivacyConfig::default(),
            models: BTreeMap::new(),
            prices: PricesConfig::default(),
            key_files: BTreeMap::new(),
        }
    }
}

impl HostedConfig {
    /// The pin of `provider`, if one is set.
    pub fn pin_for(&self, provider: Provider) -> Option<ModelPin> {
        let model_id = self.models.get(provider.name())?;
        ModelPin::new(provider.name(), model_id).ok()
    }

    /// The rates of a pinned model id.
    pub fn price_for(&self, model_id: &str) -> Option<Price> {
        self.prices.models.get(model_id).copied()
    }
}
