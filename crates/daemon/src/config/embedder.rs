// SPDX-License-Identifier: Apache-2.0
//! The `[embedder]` section: which provider embeds text, which model it loads
//! and where the model's files live.

use serde::{Deserialize, Serialize};

use crate::models::{unknown_provider, LOCAL_PROVIDER, MOCK_PROVIDER, NONE_PROVIDER, PROVIDERS};

/// The warning for a `device` key left in an old config.
const REMOVED_DEVICE_WARNING: &str =
    "embedder.device was removed and is ignored, the embedder always runs on the CPU: \
     delete it from your liam.toml";

/// Seconds without a request after which the adaptive profile unloads the model.
pub const DEFAULT_IDLE_UNLOAD_SECS: u64 = 300;

/// How much of the work runs without a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum EmbedderProfile {
    ModelFree,
    Hybrid,
    Adaptive,
}

impl EmbedderProfile {
    /// The spelling the config file uses for the profile.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ModelFree => "model-free",
            Self::Hybrid => "hybrid",
            Self::Adaptive => "adaptive",
        }
    }

    /// The provider a profile sets when the file has no provider line.
    fn implied_provider(self) -> &'static str {
        match self {
            Self::ModelFree => NONE_PROVIDER,
            Self::Hybrid | Self::Adaptive => LOCAL_PROVIDER,
        }
    }

    fn accepts(self, provider: &str) -> bool {
        match self {
            Self::ModelFree => provider == NONE_PROVIDER,
            Self::Hybrid | Self::Adaptive => {
                provider == LOCAL_PROVIDER || provider == MOCK_PROVIDER
            }
        }
    }
}

/// Whether a parsed config file sets `embedder.provider`.
pub fn provider_line_present(value: &toml::Value) -> bool {
    value
        .get("embedder")
        .and_then(|embedder| embedder.get("provider"))
        .is_some()
}

#[derive(Debug, Clone, Deserialize)]
#[cfg_attr(test, derive(Serialize))]
#[serde(default, deny_unknown_fields)]
pub struct EmbedderConfig {
    /// "none" (no model), "mock" (tests and dev) or "local" (in-process ONNX).
    pub provider: String,
    /// The profile the config asks for. Left out, it follows from `provider`.
    pub profile: Option<EmbedderProfile>,
    /// The Hugging Face id of the embedding model. Only arctic-embed-m-v2.0
    /// loads, so this key can be left out.
    pub model: String,
    /// Where the model's files live, under their own `models--Org--Name`
    /// subdirectory.
    pub cache_dir: String,
    /// Seconds without a request after which the adaptive profile unloads the model.
    pub idle_unload_secs: u64,
    /// The removed `embedder.device` key. Kept so an old `liam.toml` still
    /// loads, since `deny_unknown_fields` would reject it. Its value is
    /// ignored, see `removed_device_warning`.
    #[doc(hidden)]
    pub device: Option<toml::Value>,
}

impl Default for EmbedderConfig {
    fn default() -> Self {
        Self {
            provider: MOCK_PROVIDER.into(),
            profile: None,
            model: liam_model::EMBEDDER_MODEL_ID.into(),
            cache_dir: "~/.liam/models".into(),
            idle_unload_secs: DEFAULT_IDLE_UNLOAD_SECS,
            device: None,
        }
    }
}

impl EmbedderConfig {
    /// Refuses a model other than arctic-embed-m-v2.0, and stores the id
    /// spelled the way the model library spells it, since Hugging Face ids are
    /// case-insensitive.
    ///
    /// `provider_line_present` says whether the file set a provider, so a
    /// profile can fill in the provider only when the file left it out.
    pub fn validate(&mut self, provider_line_present: bool) -> anyhow::Result<()> {
        self.settle_provider(provider_line_present)?;
        anyhow::ensure!(
            self.model
                .eq_ignore_ascii_case(liam_model::EMBEDDER_MODEL_ID),
            "embedder.model = {:?} is not supported: {} is the only embedder since this \
             version. Delete the embedder.model line from your liam.toml.",
            self.model,
            liam_model::EMBEDDER_MODEL_ID
        );
        self.model = liam_model::EMBEDDER_MODEL_ID.into();
        anyhow::ensure!(
            self.idle_unload_secs >= 1 || self.resolved_profile() != EmbedderProfile::Adaptive,
            "embedder.idle_unload_secs = 0 would unload the model on every idle check under \
             embedder.profile = \"adaptive\": set it to at least 1"
        );
        Ok(())
    }

    fn settle_provider(&mut self, provider_line_present: bool) -> anyhow::Result<()> {
        match self.profile {
            Some(profile) if !provider_line_present => {
                self.provider = profile.implied_provider().into();
            }
            Some(profile) => anyhow::ensure!(
                profile.accepts(&self.provider),
                "embedder.profile = {:?} conflicts with embedder.provider = {:?}: \
                 change one of the two keys, or delete embedder.provider to take the \
                 profile's provider",
                profile.as_str(),
                self.provider
            ),
            None => {}
        }
        anyhow::ensure!(
            PROVIDERS.contains(&self.provider.as_str()),
            unknown_provider(&self.provider)
        );
        Ok(())
    }

    /// The profile in effect: the one set, or the one the provider implies.
    pub fn resolved_profile(&self) -> EmbedderProfile {
        self.profile.unwrap_or(if self.provider == NONE_PROVIDER {
            EmbedderProfile::ModelFree
        } else {
            EmbedderProfile::Hybrid
        })
    }

    /// The warning to log at start when the config still has the removed
    /// `device` key.
    pub fn removed_device_warning(&self) -> Option<&'static str> {
        self.device.as_ref().map(|_| REMOVED_DEVICE_WARNING)
    }
}

#[cfg(test)]
mod tests {
    use super::{EmbedderProfile, DEFAULT_IDLE_UNLOAD_SECS};
    use crate::config::Config;

    const OLD_MODEL_IDS: [&str; 4] = [
        "Qwen/Qwen3-Embedding-0.6B",
        "BAAI/bge-small-en-v1.5",
        "BAAI/bge-m3",
        "sentence-transformers/all-MiniLM-L6-v2",
    ];

    #[cfg(feature = "onnx")]
    const CEILINGS_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../ci/eval-ceilings.toml");
    const CONFIG_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src/config");
    const SAMPLE_CONFIG: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../liam.toml");

    fn load(toml: &str) -> anyhow::Result<Config> {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("liam.toml");
        std::fs::write(&path, toml).unwrap();
        Config::load(&path)
    }

    #[test]
    fn a_config_without_the_key_embeds_with_arctic() {
        // Act
        let loaded = load("[gc]\n").unwrap();

        // Assert
        assert_eq!(loaded.embedder.model, liam_model::EMBEDDER_MODEL_ID);
        assert_eq!(
            Config::default().embedder.model,
            "Snowflake/snowflake-arctic-embed-m-v2.0"
        );
    }

    #[test]
    fn the_arctic_id_loads_in_any_letter_case_and_is_stored_in_the_library_spelling() {
        for spelling in [
            liam_model::EMBEDDER_MODEL_ID.to_string(),
            liam_model::EMBEDDER_MODEL_ID.to_lowercase(),
        ] {
            // Arrange
            let text = format!("[embedder]\nmodel = \"{spelling}\"\n");

            // Act
            let loaded = load(&text).unwrap();

            // Assert
            assert_eq!(loaded.embedder.model, liam_model::EMBEDDER_MODEL_ID);
        }
    }

    #[test]
    fn any_other_model_stops_the_load_naming_the_value_and_the_fix() {
        for model in OLD_MODEL_IDS {
            // Arrange
            let text = format!("[embedder]\nmodel = \"{model}\"\n");

            // Act
            let error = load(&text).unwrap_err().to_string();

            // Assert
            assert!(error.contains(model), "{error}");
            assert!(
                error.contains("only embedder since this version"),
                "{error}"
            );
            assert!(error.contains("Delete the embedder.model line"), "{error}");
        }
    }

    #[test]
    fn another_model_is_refused_under_the_mock_provider_too() {
        // Arrange
        let text = "[embedder]\nprovider = \"mock\"\nmodel = \"BAAI/bge-m3\"\n";

        // Act
        let error = load(text).unwrap_err().to_string();

        // Assert
        assert!(error.contains("BAAI/bge-m3"), "{error}");
    }

    #[test]
    fn a_removed_device_key_loads_and_yields_one_warning() {
        for device in ["auto", "metal", "cuda", "cpu"] {
            // Arrange
            let text = format!("[embedder]\ndevice = \"{device}\"\n");

            // Act
            let loaded = load(&text).unwrap();

            // Assert
            let warning = loaded.embedder.removed_device_warning().unwrap();
            assert!(warning.contains("embedder.device was removed"), "{warning}");
            assert!(warning.contains("delete it"), "{warning}");
        }
    }

    #[test]
    fn a_config_without_the_device_key_has_no_warning() {
        // Act
        let loaded = load("[embedder]\nprovider = \"mock\"\n").unwrap();

        // Assert
        assert_eq!(loaded.embedder.removed_device_warning(), None);
        assert_eq!(Config::default().embedder.removed_device_warning(), None);
    }

    #[test]
    fn a_model_free_profile_without_a_provider_line_sets_the_none_provider() {
        // Arrange
        let text = "[embedder]\nprofile = \"model-free\"\n";

        // Act
        let loaded = load(text).unwrap();

        // Assert
        assert_eq!(loaded.embedder.provider, "none");
    }

    #[test]
    fn a_model_free_profile_with_the_local_provider_names_both_keys() {
        // Arrange
        let text = "[embedder]\nprofile = \"model-free\"\nprovider = \"local\"\n";

        // Act
        let error = load(text).unwrap_err().to_string();

        // Assert
        assert!(error.contains("embedder.profile"), "{error}");
        assert!(error.contains("embedder.provider"), "{error}");
        assert!(error.contains("\"model-free\""), "{error}");
        assert!(!error.contains("ModelFree"), "{error}");
    }

    #[test]
    fn an_unknown_provider_names_the_value_and_the_allowed_list() {
        // Arrange
        let text = "[embedder]\nprovider = \"nonne\"\n";

        // Act
        let error = load(text).unwrap_err().to_string();

        // Assert
        assert!(error.contains("nonne"), "{error}");
        for allowed in ["local", "mock", "none"] {
            assert!(error.contains(allowed), "{error}");
        }
    }

    #[test]
    fn a_hybrid_profile_without_a_provider_line_sets_local() {
        // Arrange
        let bare = "[embedder]\nprofile = \"hybrid\"\n";

        // Act
        let implied = load(bare).unwrap();

        // Assert
        assert_eq!(implied.embedder.provider, "local");
    }

    #[test]
    fn the_hybrid_and_adaptive_profiles_accept_the_mock_provider() {
        for profile in ["hybrid", "adaptive"] {
            // Arrange
            let text = format!("[embedder]\nprofile = \"{profile}\"\nprovider = \"mock\"\n");

            // Act
            let config = load(&text).unwrap();

            // Assert
            assert_eq!(config.embedder.provider, "mock", "{profile}");
        }
    }

    #[test]
    fn the_resolved_profile_follows_the_provider_when_none_is_set() {
        for (provider, expected) in [
            ("none", EmbedderProfile::ModelFree),
            ("local", EmbedderProfile::Hybrid),
            ("mock", EmbedderProfile::Hybrid),
        ] {
            // Arrange
            let text = format!("[embedder]\nprovider = \"{provider}\"\n");

            // Act
            let loaded = load(&text).unwrap();

            // Assert
            assert_eq!(loaded.embedder.resolved_profile(), expected);
        }
    }

    #[test]
    fn the_idle_unload_default_equals_the_constant() {
        // Act
        let loaded = load("[embedder]\nprofile = \"adaptive\"\nprovider = \"mock\"\n").unwrap();

        // Assert
        assert_eq!(loaded.embedder.idle_unload_secs, DEFAULT_IDLE_UNLOAD_SECS);
        assert_eq!(
            Config::default().embedder.idle_unload_secs,
            DEFAULT_IDLE_UNLOAD_SECS
        );
        assert_eq!(DEFAULT_IDLE_UNLOAD_SECS, 300);
    }

    #[test]
    fn a_zero_idle_unload_under_the_adaptive_profile_names_the_key() {
        // Arrange
        let text =
            "[embedder]\nprofile = \"adaptive\"\nprovider = \"mock\"\nidle_unload_secs = 0\n";

        // Act
        let error = load(text).unwrap_err().to_string();

        // Assert
        assert!(error.contains("embedder.idle_unload_secs"), "{error}");
    }

    #[test]
    fn the_other_profiles_ignore_a_zero_idle_unload() {
        for profile in ["model-free", "hybrid"] {
            // Arrange
            let text = format!("[embedder]\nprofile = \"{profile}\"\nidle_unload_secs = 0\n");

            // Act
            let loaded = load(&text).unwrap();

            // Assert
            assert_eq!(loaded.embedder.idle_unload_secs, 0, "{profile}");
        }
    }

    #[test]
    fn unparseable_toml_names_the_file() {
        // Arrange
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("liam.toml");
        std::fs::write(&path, "[embedder\nprovider = ").unwrap();

        // Act
        let error = Config::load(&path).unwrap_err().to_string();

        // Assert
        assert!(error.contains(&path.display().to_string()), "{error}");
    }

    #[cfg(feature = "onnx")]
    #[test]
    fn the_hash_in_the_ceilings_file_matches_the_pinned_model_file() {
        // Arrange
        let ceilings: toml::Table =
            toml::from_str(&std::fs::read_to_string(CEILINGS_PATH).unwrap()).unwrap();

        // Act
        let recorded = ceilings["model"]["arctic_sha256"].as_str().unwrap();

        // Assert
        assert_eq!(recorded, liam_model::ARCTIC_EMBED_M_V2.onnx.sha256);
    }

    #[test]
    fn no_embedder_enable_flag_exists_in_the_config_code_or_the_sample_config() {
        // Arrange
        let mut files: Vec<_> = std::fs::read_dir(CONFIG_DIR)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect();
        files.push(std::path::PathBuf::from(SAMPLE_CONFIG));
        files.push(std::path::PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/src/config.rs"
        )));

        // Built from parts so this test's own source never matches.
        let needles = [
            ["embedder", "_enabled"].concat(),
            ["enable", "_embedder"].concat(),
        ];

        // Act
        let hits: Vec<String> = files
            .iter()
            .filter(|path| {
                path.extension()
                    .is_some_and(|ext| ext == "rs" || ext == "toml")
            })
            .flat_map(|path| {
                let text = std::fs::read_to_string(path).unwrap();
                text.lines()
                    .filter(|line| {
                        let line = line.to_lowercase();
                        needles.iter().any(|needle| line.contains(needle.as_str()))
                            || (line.trim_start().starts_with("enabled") && line.contains("embed"))
                    })
                    .map(|line| format!("{}: {line}", path.display()))
                    .collect::<Vec<_>>()
            })
            .collect();

        // Assert
        assert!(hits.is_empty(), "{hits:?}");
    }
}
