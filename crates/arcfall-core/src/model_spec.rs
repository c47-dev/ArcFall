//! Architecture-agnostic model specification (`ModelSpec`) parsed from HuggingFace `config.json`.
//!
//! Replaces per-model config structs with a single composable description of normalization,
//! residual connections, per-layer attention, per-layer FFN, and output head math so one
//! unified ArcFall engine can execute Qwen4 MoE, Muse-Glimmer, Llama, Qwen3, Gemma, etc.

use crate::{ArcFallError, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

/// RMSNorm variant used at a specific point in the model.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum NormKind {
    /// Standard RMSNorm: `x * rsqrt(mean(x^2) + eps) * w` (Llama, Qwen3, DeepSeek, Muse final_norm).
    Rms { eps: f32 },
    /// Centered `1 + w` RMSNorm: `x * rsqrt(mean(x^2) + eps) * (1 + w)` (Qwen4, Gemma, Muse layers).
    CenteredRms { eps: f32 },
    /// Weightless RMSNorm: `x * rsqrt(mean(x^2) + eps)` (Muse embed_norm / weightless QK norm).
    WeightlessRms { eps: f32 },
}

impl NormKind {
    #[inline]
    pub const fn eps(&self) -> f32 {
        match *self {
            Self::Rms { eps } | Self::CenteredRms { eps } | Self::WeightlessRms { eps } => eps,
        }
    }
}

/// Residual connection pattern across transformer blocks.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ResidualKind {
    /// Standard `h = h + post_norm(out)` (Llama/Qwen3: `None`; Gemma/Muse: `Some(...)`).
    Standard {
        post_attn_norm: Option<NormKind>,
        post_ffn_norm: Option<NormKind>,
    },
    /// Qwen4 multi-stream `GatedResidual` hyper-connection (`hc_count=4, hc_lowrank=256`).
    HyperConnection {
        hc_count: usize,
        hc_lowrank: usize,
    },
}

/// Rotary position embedding parameters (`theta == 0.0` disables RoPE = NoPE).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RopeSpec {
    pub theta: f32,
    pub partial_rotary_factor: f32,
}

impl RopeSpec {
    #[inline]
    pub const fn nope() -> Self {
        Self {
            theta: 0.0,
            partial_rotary_factor: 1.0,
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.theta > 0.0
    }
}

/// Per-head QK normalization specification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct QkNormSpec {
    pub kind: NormKind,
    /// Optional extra Q multiplier applied after Q norm (`1.0` default; `3.87` for Muse-Glimmer).
    pub q_scale: f32,
}

/// Per-layer attention mechanism.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum AttnKind {
    /// Standard or sliding-window GQA (`window == 0` => full causal attention).
    Gqa {
        window: usize,
        rope: RopeSpec,
        qk_norm: Option<QkNormSpec>,
        /// Sigmoid output gate on attention output (`att *= sigmoid(gate_proj(x))`).
        attn_gate: bool,
    },
    /// Qwen4 Sparse Attention with KPool-4 compressed-key indexer.
    Qsa {
        rope: RopeSpec,
        indexer_budget: usize,
        indexer_compress_ratio: usize,
        indexer_head_dim: usize,
        indexer_n_heads: usize,
        indexer_kv_heads: usize,
    },
    /// Qwen4 Gated DeltaNet linear attention.
    Gdn {
        conv_kernel: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        k_head_dim: usize,
        v_head_dim: usize,
        silu_gate: bool,
    },
}

/// Per-layer feed-forward network mechanism.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum FfnKind {
    /// Standard dense SwiGLU MLP.
    DenseSwiGlu { intermediate_size: usize },
    /// Sparse Mixture-of-Experts with optional shared expert (`shared_intermediate_size == 0` if none).
    SparseMoe {
        num_experts: usize,
        top_k: usize,
        moe_intermediate_size: usize,
        shared_intermediate_size: usize,
        norm_topk_prob: bool,
    },
}

/// Output `lm_head` projection & post-processing parameters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HeadSpec {
    pub tie_word_embeddings: bool,
    pub output_multiplier: f32,
    pub final_logit_softcap: f32,
}

impl Default for HeadSpec {
    fn default() -> Self {
        Self {
            tie_word_embeddings: false,
            output_multiplier: 1.0,
            final_logit_softcap: 0.0,
        }
    }
}

/// Complete architecture-agnostic model specification parsed from `config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSpec {
    pub arch_name: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub max_position_embeddings: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub embed_norm: Option<NormKind>,
    pub pre_attn_norm: NormKind,
    pub pre_ffn_norm: NormKind,
    pub final_norm: NormKind,
    pub residual: ResidualKind,
    pub layer_attn: Vec<AttnKind>,
    pub layer_ffn: Vec<FfnKind>,
    pub head: HeadSpec,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub stop_token_ids: Vec<u32>,
}

impl ModelSpec {
    /// Parses `<dir>/config.json` (and optional `generation_config.json`) into a unified `ModelSpec`.
    pub fn from_model_dir(dir: &Path) -> Result<Self> {
        let cfg_path = dir.join("config.json");
        let raw = fs::read_to_string(&cfg_path).map_err(|e| {
            ArcFallError::InvalidModel(format!("read {}: {e}", cfg_path.display()))
        })?;
        let root: serde_json::Value = serde_json::from_str(&raw).map_err(|e| {
            ArcFallError::InvalidModel(format!("parse {}: {e}", cfg_path.display()))
        })?;

        let root_mt = root
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let tc = root.get("text_config").unwrap_or(&root);
        let text_mt = tc
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or(&root_mt)
            .to_ascii_lowercase();
        let arch_name = if !root_mt.is_empty() {
            root_mt.clone()
        } else if !text_mt.is_empty() {
            text_mt.clone()
        } else {
            root.get("architectures")
                .and_then(|v| v.as_array())
                .and_then(|a| a.first())
                .and_then(|v| v.as_str())
                .unwrap_or("unknown")
                .to_string()
        };

        let vocab_size = get_usize(tc, "vocab_size", 0);
        let hidden_size = get_usize(tc, "hidden_size", 0);
        let num_hidden_layers = get_usize(tc, "num_hidden_layers", 0);
        if vocab_size == 0 || hidden_size == 0 || num_hidden_layers == 0 {
            return Err(ArcFallError::InvalidModel(format!(
                "invalid model dimensions in {}: vocab={} hidden={} layers={}",
                cfg_path.display(),
                vocab_size,
                hidden_size,
                num_hidden_layers
            )));
        }

        let max_position_embeddings = get_usize(tc, "max_position_embeddings", 32_768);
        let num_attention_heads = get_usize(tc, "num_attention_heads", 16);
        let num_key_value_heads = get_usize(tc, "num_key_value_heads", num_attention_heads);
        let head_dim = get_usize(tc, "head_dim", hidden_size / num_attention_heads.max(1));
        let rms_eps = get_f32(tc, "rms_norm_eps", 1e-6);

        let bos_token_id = get_u32(tc, "bos_token_id", get_u32(&root, "bos_token_id", 1));
        let mut stop_token_ids = parse_eos_ids(tc.get("eos_token_id").or_else(|| root.get("eos_token_id")));
        if let Ok(gen_raw) = fs::read_to_string(dir.join("generation_config.json")) {
            if let Ok(gen_val) = serde_json::from_str::<serde_json::Value>(&gen_raw) {
                for id in parse_eos_ids(gen_val.get("eos_token_id")) {
                    if !stop_token_ids.contains(&id) {
                        stop_token_ids.push(id);
                    }
                }
            }
        }
        let eos_token_id = stop_token_ids.first().copied().unwrap_or(2);

        let tie_word_embeddings = get_bool(
            tc,
            "tie_word_embeddings",
            get_bool(&root, "tie_word_embeddings", false),
        );
        let output_multiplier = get_f32(tc, "output_multiplier", 1.0);
        let final_logit_softcap = get_f32(tc, "final_logit_softcapping", 0.0);
        let head = HeadSpec {
            tie_word_embeddings,
            output_multiplier,
            final_logit_softcap,
        };

        let is_qwen4 = arch_name.starts_with("qwen4") || text_mt.starts_with("qwen4");
        let is_muse = arch_name.starts_with("muse_glimmer") || text_mt.starts_with("muse_glimmer");

        if is_qwen4 {
            let hc_count = get_usize(tc, "hc_count", 4);
            let hc_lowrank = get_usize(tc, "hc_lowrank", 256);
            let rope_theta = tc
                .get("rope_parameters")
                .and_then(|r| r.get("rope_theta"))
                .and_then(|v| v.as_f64())
                .map(|v| v as f32)
                .unwrap_or_else(|| get_f32(tc, "rope_theta", 10_000_000.0));
            let partial_rotary_factor = tc
                .get("rope_parameters")
                .and_then(|r| r.get("partial_rotary_factor"))
                .and_then(|v| v.as_f64())
                .map(|v| v as f32)
                .unwrap_or_else(|| get_f32(tc, "partial_rotary_factor", 0.25));
            let rope = RopeSpec {
                theta: rope_theta,
                partial_rotary_factor,
            };
            let qsa_spec = AttnKind::Qsa {
                rope,
                indexer_budget: get_usize(tc, "indexer_budget", 2048),
                indexer_compress_ratio: get_usize(tc, "indexer_compress_ratio", 4),
                indexer_head_dim: get_usize(tc, "indexer_head_dim", 128),
                indexer_n_heads: get_usize(tc, "indexer_n_heads", 4),
                indexer_kv_heads: get_usize(tc, "indexer_kv_heads", 1),
            };
            let gdn_spec = AttnKind::Gdn {
                conv_kernel: get_usize(tc, "linear_conv_kernel_dim", 4),
                num_k_heads: get_usize(tc, "linear_num_key_heads", 16),
                num_v_heads: get_usize(tc, "linear_num_value_heads", 32),
                k_head_dim: get_usize(tc, "linear_key_head_dim", 128),
                v_head_dim: get_usize(tc, "linear_value_head_dim", 128),
                silu_gate: tc
                    .get("output_gate_type")
                    .and_then(|v| v.as_str())
                    .map(|s| s.eq_ignore_ascii_case("silu"))
                    .unwrap_or(false),
            };
            let layer_types = parse_str_array(tc.get("layer_types"));
            let layer_attn = (0..num_hidden_layers)
                .map(|i| {
                    let is_full = layer_types
                        .get(i)
                        .map(|s| s == "full_attention")
                        .unwrap_or((i + 1) % 4 == 0);
                    if is_full { qsa_spec } else { gdn_spec }
                })
                .collect();
            let moe_ffn = FfnKind::SparseMoe {
                num_experts: get_usize(tc, "num_experts", 256),
                top_k: get_usize(tc, "num_experts_per_tok", 8),
                moe_intermediate_size: get_usize(tc, "moe_intermediate_size", 512),
                shared_intermediate_size: get_usize(tc, "shared_expert_intermediate_size", 512),
                norm_topk_prob: get_bool(tc, "norm_topk_prob", true),
            };
            let norm = NormKind::CenteredRms { eps: rms_eps };
            return Ok(Self {
                arch_name,
                vocab_size,
                hidden_size,
                num_hidden_layers,
                max_position_embeddings,
                num_attention_heads,
                num_key_value_heads,
                head_dim,
                embed_norm: None,
                pre_attn_norm: norm,
                pre_ffn_norm: norm,
                final_norm: norm,
                residual: ResidualKind::HyperConnection {
                    hc_count,
                    hc_lowrank,
                },
                layer_attn,
                layer_ffn: vec![moe_ffn; num_hidden_layers],
                head,
                bos_token_id,
                eos_token_id,
                stop_token_ids,
            });
        }

        if is_muse {
            let post_eps = get_f32(tc, "post_norm_eps", 1e-8);
            let qk_scale = get_f32(tc, "qk_scale_factor", 3.87);
            let sliding_window = get_usize(tc, "sliding_window", 2048);
            let default_theta = tc
                .get("rope_parameters")
                .and_then(|r| r.get("rope_theta"))
                .and_then(|v| v.as_f64())
                .map(|v| v as f32)
                .unwrap_or_else(|| get_f32(tc, "rope_theta", 500_000.0));
            let layer_types = parse_str_array(tc.get("layer_types"));
            let layer_thetas = parse_f32_array(tc.get("layer_rope_theta"));
            let qk_norm = Some(QkNormSpec {
                kind: NormKind::WeightlessRms { eps: rms_eps },
                q_scale: qk_scale,
            });
            let layer_attn = (0..num_hidden_layers)
                .map(|i| {
                    let is_sliding = layer_types
                        .get(i)
                        .map(|s| s == "sliding_attention")
                        .unwrap_or((i + 1) % 4 != 0);
                    let theta = layer_thetas
                        .get(i)
                        .copied()
                        .unwrap_or(if is_sliding { default_theta } else { 0.0 });
                    AttnKind::Gqa {
                        window: if is_sliding { sliding_window } else { 0 },
                        rope: RopeSpec {
                            theta,
                            partial_rotary_factor: 1.0,
                        },
                        qk_norm,
                        attn_gate: true,
                    }
                })
                .collect();
            let intermediate_size = get_usize(tc, "intermediate_size", hidden_size * 3);
            let pre_norm = NormKind::CenteredRms { eps: rms_eps };
            let post_norm = NormKind::CenteredRms { eps: post_eps };
            return Ok(Self {
                arch_name,
                vocab_size,
                hidden_size,
                num_hidden_layers,
                max_position_embeddings,
                num_attention_heads,
                num_key_value_heads,
                head_dim,
                embed_norm: Some(NormKind::WeightlessRms { eps: rms_eps }),
                pre_attn_norm: pre_norm,
                pre_ffn_norm: pre_norm,
                final_norm: NormKind::Rms { eps: rms_eps },
                residual: ResidualKind::Standard {
                    post_attn_norm: Some(post_norm),
                    post_ffn_norm: Some(post_norm),
                },
                layer_attn,
                layer_ffn: vec![FfnKind::DenseSwiGlu { intermediate_size }; num_hidden_layers],
                head,
                bos_token_id,
                eos_token_id,
                stop_token_ids,
            });
        }

        // Standard Transformer GQA (Llama, Qwen2, Qwen3, Mistral, Gemma2/3, etc.)
        let is_gemma = arch_name.starts_with("gemma") || text_mt.starts_with("gemma");
        let is_qwen3 = arch_name.starts_with("qwen3") || text_mt.starts_with("qwen3");
        let rope_theta = tc
            .get("rope_parameters")
            .and_then(|r| r.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or_else(|| get_f32(tc, "rope_theta", 500_000.0));
        let partial_rotary_factor = get_f32(tc, "partial_rotary_factor", 1.0);
        let sliding_window = get_usize(tc, "sliding_window", 0);
        let layer_types = parse_str_array(tc.get("layer_types"));
        let norm = if is_gemma {
            NormKind::CenteredRms { eps: rms_eps }
        } else {
            NormKind::Rms { eps: rms_eps }
        };
        let qk_norm = if is_qwen3 || is_gemma {
            Some(QkNormSpec {
                kind: norm,
                q_scale: 1.0,
            })
        } else {
            None
        };
        let layer_attn = (0..num_hidden_layers)
            .map(|i| {
                let is_sliding = layer_types
                    .get(i)
                    .map(|s| s == "sliding_attention")
                    .unwrap_or(false);
                AttnKind::Gqa {
                    window: if is_sliding { sliding_window } else { 0 },
                    rope: RopeSpec {
                        theta: rope_theta,
                        partial_rotary_factor,
                    },
                    qk_norm,
                    attn_gate: false,
                }
            })
            .collect();
        let intermediate_size = get_usize(tc, "intermediate_size", hidden_size * 4);
        let residual = if is_gemma {
            ResidualKind::Standard {
                post_attn_norm: Some(norm),
                post_ffn_norm: Some(norm),
            }
        } else {
            ResidualKind::Standard {
                post_attn_norm: None,
                post_ffn_norm: None,
            }
        };

        Ok(Self {
            arch_name,
            vocab_size,
            hidden_size,
            num_hidden_layers,
            max_position_embeddings,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            embed_norm: None,
            pre_attn_norm: norm,
            pre_ffn_norm: norm,
            final_norm: norm,
            residual,
            layer_attn,
            layer_ffn: vec![FfnKind::DenseSwiGlu { intermediate_size }; num_hidden_layers],
            head,
            bos_token_id,
            eos_token_id,
            stop_token_ids,
        })
    }

    #[inline]
    pub const fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    #[inline]
    pub const fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    #[inline]
    pub fn has_moe(&self) -> bool {
        self.layer_ffn
            .iter()
            .any(|f| matches!(f, FfnKind::SparseMoe { .. }))
    }

    #[inline]
    pub fn kv_layer_count(&self) -> usize {
        self.layer_attn
            .iter()
            .filter(|a| matches!(a, AttnKind::Gqa { .. } | AttnKind::Qsa { .. }))
            .count()
    }

    #[inline]
    pub fn gdn_layer_count(&self) -> usize {
        self.layer_attn
            .iter()
            .filter(|a| matches!(a, AttnKind::Gdn { .. }))
            .count()
    }
}

fn get_usize(v: &serde_json::Value, key: &str, default: usize) -> usize {
    v.get(key)
        .and_then(|x| x.as_u64())
        .map(|x| x as usize)
        .unwrap_or(default)
}

fn get_u32(v: &serde_json::Value, key: &str, default: u32) -> u32 {
    v.get(key)
        .and_then(|x| x.as_u64())
        .map(|x| x as u32)
        .unwrap_or(default)
}

fn get_f32(v: &serde_json::Value, key: &str, default: f32) -> f32 {
    v.get(key)
        .and_then(|x| x.as_f64())
        .map(|x| x as f32)
        .unwrap_or(default)
}

fn get_bool(v: &serde_json::Value, key: &str, default: bool) -> bool {
    v.get(key).and_then(|x| x.as_bool()).unwrap_or(default)
}

fn parse_eos_ids(v: Option<&serde_json::Value>) -> Vec<u32> {
    match v {
        Some(serde_json::Value::Number(n)) => n.as_u64().map(|x| vec![x as u32]).unwrap_or_default(),
        Some(serde_json::Value::Array(arr)) => arr
            .iter()
            .filter_map(|x| x.as_u64().map(|u| u as u32))
            .collect(),
        _ => Vec::new(),
    }
}

fn parse_str_array(v: Option<&serde_json::Value>) -> Vec<String> {
    match v {
        Some(serde_json::Value::Array(arr)) => arr
            .iter()
            .filter_map(|x| x.as_str().map(|s| s.to_string()))
            .collect(),
        _ => Vec::new(),
    }
}

fn parse_f32_array(v: Option<&serde_json::Value>) -> Vec<f32> {
    match v {
        Some(serde_json::Value::Array(arr)) => arr
            .iter()
            .filter_map(|x| x.as_f64().map(|f| f as f32))
            .collect(),
        _ => Vec::new(),
    }
}
