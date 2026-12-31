//! Model architecture detection & registry for ArcFall's general serving engine.
//!
//! Currently implements `ModelArch::Qwen4Moe`; additional architectures (Llama, Qwen3, Mixtral,
//! DeepSeek, Gemma, etc.) plug into this dispatch enum without modifying CLI or HTTP server logic.

use crate::{ArcFallError, Result};
use serde::Deserialize;
use std::fmt;
use std::path::Path;

/// Detected model architecture from `config.json` or GGUF `general.architecture`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelArch {
    /// Qwen4 Hybrid GDN + QSA Sparse MoE (`qwen4_moe` / `qwen4_moe_text` / GGUF `qwen4exp`).
    Qwen4Moe,
    /// Recognized architecture name that does not yet have an engine implementation.
    Unsupported(String),
}

impl fmt::Display for ModelArch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Qwen4Moe => write!(f, "qwen4_moe"),
            Self::Unsupported(name) => write!(f, "{name}"),
        }
    }
}

#[derive(Deserialize)]
struct PartialConfigJson {
    #[serde(default)]
    model_type: String,
    #[serde(default)]
    architectures: Vec<String>,
    #[serde(default)]
    text_config: Option<PartialTextConfig>,
}

#[derive(Deserialize)]
struct PartialTextConfig {
    #[serde(default)]
    model_type: String,
}

impl ModelArch {
    /// Detects the model architecture from `<model_dir>/config.json`.
    pub fn detect_from_dir(model_dir: &Path) -> Result<Self> {
        let cfg_path = model_dir.join("config.json");
        let raw = std::fs::read_to_string(&cfg_path).map_err(|e| {
            ArcFallError::InvalidModel(format!("read {}: {e}", cfg_path.display()))
        })?;
        let parsed: PartialConfigJson = serde_json::from_str(&raw).map_err(|e| {
            ArcFallError::InvalidModel(format!("parse {}: {e}", cfg_path.display()))
        })?;

        let mt = parsed.model_type.to_ascii_lowercase();
        let text_mt = parsed
            .text_config
            .as_ref()
            .map(|t| t.model_type.to_ascii_lowercase())
            .unwrap_or_default();

        if mt.starts_with("qwen4")
            || text_mt.starts_with("qwen4")
            || parsed
                .architectures
                .iter()
                .any(|a| a.to_ascii_lowercase().contains("qwen4"))
        {
            return Ok(Self::Qwen4Moe);
        }

        let label = if !parsed.model_type.is_empty() {
            parsed.model_type
        } else if let Some(first) = parsed.architectures.first() {
            first.clone()
        } else {
            "unknown".to_string()
        };
        Ok(Self::Unsupported(label))
    }

    /// Maps a GGUF `general.architecture` metadata string to `ModelArch`.
    pub fn from_gguf_arch(arch: &str) -> Self {
        match arch.trim().to_ascii_lowercase().as_str() {
            "qwen4exp" | "qwen4moe" | "qwen4" => Self::Qwen4Moe,
            other => Self::Unsupported(other.to_string()),
        }
    }
}
