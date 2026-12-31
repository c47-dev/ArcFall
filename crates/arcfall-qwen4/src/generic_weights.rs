//! Architecture-agnostic dense Transformer weight loader driven by `arcfall_core::ModelSpec`.
//!
//! Directly reuses Qwen4's `ShardedSafetensors`, `Uploader`, and unified `arcfall_core::LinearWeight`
//! so any Dense GQA model (Llama, Qwen2/3, Gemma, Muse-Glimmer, etc. — BF16, F32, or ModelOpt NVFP4)
//! loads into the exact same GPU weight representation with Host-RAM `embed_tokens` (0 VRAM).

use crate::packer::ShardedSafetensors;
use crate::weights::{f16_bits_to_f32, f32_to_f16_bits, DensePrecision, Uploader};
use arcfall_core::{
    ArcFallError, AttnKind, ComputeBackend, DeviceBuf, LinearWeight, ModelSpec, NormKind,
    ResidualKind, Result, Stream,
};
use arcfall_io::quant::{bf16_to_f32, decode_fp8_e4m3fn};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const FP4_E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Per-layer GPU weights for a standard/sliding/NoPE/gated GQA + Dense SwiGLU Transformer layer.
pub struct GqaLayerWeights {
    pub input_ln: DeviceBuf,
    pub post_attn_ln: Option<DeviceBuf>,
    pub pre_ffn_ln: DeviceBuf,
    pub post_ffn_ln: Option<DeviceBuf>,
    pub q_proj: LinearWeight,
    pub k_proj: LinearWeight,
    pub v_proj: LinearWeight,
    pub o_proj: LinearWeight,
    pub gate_proj: Option<LinearWeight>,
    pub q_norm: Option<DeviceBuf>,
    pub k_norm: Option<DeviceBuf>,
    pub mlp_gate: LinearWeight,
    pub mlp_up: LinearWeight,
    pub mlp_down: LinearWeight,
}

/// Host-RAM embedding table (0 VRAM) supporting both BF16 and ModelOpt NVFP4 checkpoints.
pub enum EmbedTable {
    Bf16(Vec<u16>),
    Nvfp4 {
        w: Vec<u8>,
        s: Vec<u8>,
        outer_scale: f32,
    },
}

/// Complete GPU weights for any `ModelSpec` dense GQA model (`embed_tokens` in Host RAM, 0 VRAM).
pub struct GenericDenseWeights<B: ComputeBackend> {
    backend: Arc<B>,
    pub spec: ModelSpec,
    /// Host RAM `embed_tokens [vocab_size, hidden_size]` (0 VRAM).
    pub embed_tokens: EmbedTable,
    pub layers: Vec<GqaLayerWeights>,
    pub final_norm: DeviceBuf,
    pub lm_head: LinearWeight,
    /// Pre-filled `[head_dim]` constant vectors (`q_scale` / `1.0`) when `QkNormSpec` is `WeightlessRms`,
    /// enabling direct reuse of the fused `dspark_qk_norm_rope` kernel.
    pub qk_qw_const: Option<DeviceBuf>,
    pub qk_kw_const: Option<DeviceBuf>,
    pub vram_bytes: usize,
}

#[inline]
fn encode_q3_group32(vals: &[f32; 32]) -> (u32, u32, u32, u16) {
    let mut amax = 0.0f32;
    for &v in vals {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    let sc_h = f32_to_f16_bits((amax / 3.5).max(1e-7));
    let sc = f16_bits_to_f32(sc_h).max(1e-7);
    let inv = 1.0 / sc;
    let mut lo0 = 0u32;
    let mut lo1 = 0u32;
    let mut sgn = 0u32;
    for i in 0..32 {
        let v = vals[i];
        let byte_idx = (i & 3) * 8;
        let plane = i >> 2;
        if v.is_sign_negative() {
            sgn |= 1u32 << (byte_idx + (7 - plane));
        }
        let a = v.abs() * inv;
        let mag: u32 = if a < 1.0 {
            0
        } else if a < 2.0 {
            1
        } else if a < 3.0 {
            2
        } else {
            3
        };
        if i < 16 {
            lo0 |= mag << (byte_idx + 2 * plane);
        } else {
            lo1 |= mag << (byte_idx + 2 * (plane - 4));
        }
    }
    (lo0, lo1, sgn, sc_h)
}

/// Parallel load-time transcode: ModelOpt NVFP4 (group-16) -> 16-row coalesced Q3_0 (3.5 bpw, group-32).
fn quantize_nvfp4_to_q3_0(
    w_nvfp4: &[u8],
    s_nvfp4: &[u8],
    outer_scale: f32,
    n_rows: usize,
    k_cols: usize,
) -> (Vec<u8>, Vec<u8>) {
    debug_assert!(n_rows % 16 == 0 && k_cols % 64 == 0);
    let n_tiles = n_rows / 16;
    let n_grp = k_cols / 32;
    let w_row_in = k_cols / 2;
    let s_row_in = k_cols / 16;
    let tile_w_bytes = n_grp * 192;
    let tile_s_bytes = n_grp * 32;
    let mut w_out = vec![0u8; n_tiles * tile_w_bytes];
    let mut s_out = vec![0u8; n_tiles * tile_s_bytes];

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .min(8);
    let tiles_per_t = n_tiles.div_ceil(n_threads).max(1);
    std::thread::scope(|sc| {
        let mut wr = w_out.as_mut_slice();
        let mut sr = s_out.as_mut_slice();
        let mut t0 = 0usize;
        while t0 < n_tiles {
            let take = tiles_per_t.min(n_tiles - t0);
            let (wc, w_rest) = wr.split_at_mut(take * tile_w_bytes);
            let (sc_chunk, s_rest) = sr.split_at_mut(take * tile_s_bytes);
            wr = w_rest;
            sr = s_rest;
            let r_start = t0 * 16;
            let w_src = &w_nvfp4[r_start * w_row_in..(r_start + take * 16) * w_row_in];
            let s_src = &s_nvfp4[r_start * s_row_in..(r_start + take * 16) * s_row_in];
            sc.spawn(move || {
                let mut vals = [0.0f32; 32];
                for ti in 0..take {
                    let wt = &mut wc[ti * tile_w_bytes..(ti + 1) * tile_w_bytes];
                    let st = &mut sc_chunk[ti * tile_s_bytes..(ti + 1) * tile_s_bytes];
                    for ln in 0..16 {
                        let r = ti * 16 + ln;
                        let wi = &w_src[r * w_row_in..(r + 1) * w_row_in];
                        let si = &s_src[r * s_row_in..(r + 1) * s_row_in];
                        for g in 0..n_grp {
                            let sc0 = decode_fp8_e4m3fn(si[g * 2]) * outer_scale;
                            let sc1 = decode_fp8_e4m3fn(si[g * 2 + 1]) * outer_scale;
                            let wb = g * 16;
                            for j in 0..8 {
                                let byte = wi[wb + j];
                                vals[2 * j] = FP4_E2M1[(byte & 0x0F) as usize] * sc0;
                                vals[2 * j + 1] = FP4_E2M1[((byte >> 4) & 0x0F) as usize] * sc0;
                            }
                            for j in 0..8 {
                                let byte = wi[wb + 8 + j];
                                vals[16 + 2 * j] = FP4_E2M1[(byte & 0x0F) as usize] * sc1;
                                vals[16 + 2 * j + 1] = FP4_E2M1[((byte >> 4) & 0x0F) as usize] * sc1;
                            }
                            let (lo0, lo1, sgn, sc_h) = encode_q3_group32(&vals);
                            let go = g * 192;
                            wt[go + ln * 8..go + ln * 8 + 4].copy_from_slice(&lo0.to_le_bytes());
                            wt[go + ln * 8 + 4..go + ln * 8 + 8].copy_from_slice(&lo1.to_le_bytes());
                            wt[go + 128 + ln * 4..go + 128 + ln * 4 + 4]
                                .copy_from_slice(&sgn.to_le_bytes());
                            st[g * 32 + ln * 2..g * 32 + ln * 2 + 2]
                                .copy_from_slice(&sc_h.to_le_bytes());
                        }
                    }
                }
            });
            t0 += take;
        }
    });
    (w_out, s_out)
}

/// Parallel load-time quantizer: BF16 -> 16-row coalesced Q3_0 (3.5 bpw, group-32).
pub(crate) fn quantize_bf16_to_q3_0(
    raw_bf16: &[u8],
    n_rows: usize,
    k_cols: usize,
) -> (Vec<u8>, Vec<u8>) {
    debug_assert!(n_rows % 16 == 0 && k_cols % 64 == 0);
    let n_tiles = n_rows / 16;
    let n_grp = k_cols / 32;
    let tile_w_bytes = n_grp * 192;
    let tile_s_bytes = n_grp * 32;
    let mut w_out = vec![0u8; n_tiles * tile_w_bytes];
    let mut s_out = vec![0u8; n_tiles * tile_s_bytes];

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .min(8);
    let tiles_per_t = n_tiles.div_ceil(n_threads).max(1);
    std::thread::scope(|sc| {
        let mut wr = w_out.as_mut_slice();
        let mut sr = s_out.as_mut_slice();
        let mut t0 = 0usize;
        while t0 < n_tiles {
            let take = tiles_per_t.min(n_tiles - t0);
            let (wc, w_rest) = wr.split_at_mut(take * tile_w_bytes);
            let (sc_chunk, s_rest) = sr.split_at_mut(take * tile_s_bytes);
            wr = w_rest;
            sr = s_rest;
            let r_start = t0 * 16;
            let row_bytes = k_cols * 2;
            let src_chunk = &raw_bf16[r_start * row_bytes..(r_start + take * 16) * row_bytes];
            sc.spawn(move || {
                let mut vals = [0.0f32; 32];
                for ti in 0..take {
                    let wt = &mut wc[ti * tile_w_bytes..(ti + 1) * tile_w_bytes];
                    let st = &mut sc_chunk[ti * tile_s_bytes..(ti + 1) * tile_s_bytes];
                    for ln in 0..16 {
                        let r = ti * 16 + ln;
                        let ri = &src_chunk[r * row_bytes..(r + 1) * row_bytes];
                        for g in 0..n_grp {
                            let base = g * 64;
                            for j in 0..32 {
                                vals[j] = bf16_to_f32(u16::from_le_bytes([
                                    ri[base + 2 * j],
                                    ri[base + 2 * j + 1],
                                ]));
                            }
                            let (lo0, lo1, sgn, sc_h) = encode_q3_group32(&vals);
                            let go = g * 192;
                            wt[go + ln * 8..go + ln * 8 + 4].copy_from_slice(&lo0.to_le_bytes());
                            wt[go + ln * 8 + 4..go + ln * 8 + 8].copy_from_slice(&lo1.to_le_bytes());
                            wt[go + 128 + ln * 4..go + 128 + ln * 4 + 4]
                                .copy_from_slice(&sgn.to_le_bytes());
                            st[g * 32 + ln * 2..g * 32 + ln * 2 + 2]
                                .copy_from_slice(&sc_h.to_le_bytes());
                        }
                    }
                }
            });
            t0 += take;
        }
    });
    (w_out, s_out)
}

/// Loads a linear projection `<base>.weight` automatically supporting ModelOpt NVFP4
/// (`<base>.weight` U8 + `<base>.weight_scale` + `<base>.weight_scale_2`) or standard BF16/F32
/// via Qwen4's `Uploader::upload_linear`.
fn load_linear_auto<B: ComputeBackend>(
    up: &mut Uploader<'_, B>,
    st: &mut ShardedSafetensors,
    base: &str,
    dense_prec: DensePrecision,
    use_q3: bool,
) -> Result<LinearWeight> {
    let w_name = format!("{base}.weight");
    let s_name = format!("{base}.weight_scale");
    let s2_name = format!("{base}.weight_scale_2");

    if st.has_tensor(&s_name) {
        let (dtype, shape, w_raw) = st.read_tensor_bytes(&w_name)?;
        if dtype != "U8" || shape.len() != 2 {
            return Err(ArcFallError::InvalidModel(format!(
                "expected U8 2D NVFP4 tensor for '{w_name}', got {dtype} {shape:?}"
            )));
        }
        let n_rows = shape[0];
        let k_cols = shape[1] * 2;
        let (_sd, _ss, s_raw) = st.read_tensor_bytes(&s_name)?;
        let outer_scale = if st.has_tensor(&s2_name) {
            st.read_scalar_f32(&s2_name)?
        } else {
            1.0
        };
        if use_q3 && n_rows % 16 == 0 && k_cols % 64 == 0 {
            let (wq3, sq3) = quantize_nvfp4_to_q3_0(&w_raw, &s_raw, outer_scale, n_rows, k_cols);
            let w = up.upload_bytes(&wq3)?;
            let scales = up.upload_bytes(&sq3)?;
            return Ok(LinearWeight::Q3 {
                w,
                scales,
                n_rows,
                k_cols,
            });
        }
        let w = up.upload_bytes(&w_raw)?;
        let scales = up.upload_bytes(&s_raw)?;
        return Ok(LinearWeight::Nvfp4 {
            w,
            scales,
            outer_scale,
            n_rows,
            k_cols,
        });
    }

    up.upload_linear(st, &w_name, dense_prec, false)
}

impl<B: ComputeBackend> GenericDenseWeights<B> {
    pub fn load(
        backend: Arc<B>,
        spec: ModelSpec,
        model_dir: &Path,
        dense_prec: DensePrecision,
        mlp_q3: bool,
        stream: Stream,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let mut st = ShardedSafetensors::open(model_dir)?;
        let mut up = Uploader::new(&*backend, stream)?;

        // Auto-detect prefix (`model.language_model.` for VLM checkpoints vs `model.` for text-only).
        let pfx = if st.has_tensor("model.language_model.embed_tokens.weight") {
            "model.language_model"
        } else {
            "model"
        };

        // 1. Host RAM embed_tokens [vocab_size, hidden_size] (BF16 or ModelOpt NVFP4, 0 VRAM!).
        let emb_base = format!("{pfx}.embed_tokens");
        let emb_name = format!("{emb_base}.weight");
        let emb_s_name = format!("{emb_base}.weight_scale");
        let (embed_tokens, emb_ram_bytes) = if st.has_tensor(&emb_s_name) {
            let (_d, shape, w) = st.read_tensor_bytes(&emb_name)?;
            if shape != [spec.vocab_size, spec.hidden_size / 2] {
                return Err(ArcFallError::InvalidModel(format!(
                    "{emb_name} NVFP4 shape mismatch: {:?} != [{}, {}]",
                    shape,
                    spec.vocab_size,
                    spec.hidden_size / 2
                )));
            }
            let (_sd, _ss, s) = st.read_tensor_bytes(&emb_s_name)?;
            let outer_scale = if st.has_tensor(&format!("{emb_base}.weight_scale_2")) {
                st.read_scalar_f32(&format!("{emb_base}.weight_scale_2"))?
            } else {
                1.0
            };
            let bytes = w.len() + s.len();
            (EmbedTable::Nvfp4 { w, s, outer_scale }, bytes)
        } else {
            let (et_dtype, et_shape, et_raw) = st.read_tensor_bytes(&emb_name)?;
            if et_shape != [spec.vocab_size, spec.hidden_size] {
                return Err(ArcFallError::InvalidModel(format!(
                    "{emb_name} shape mismatch: {:?} != [{}, {}]",
                    et_shape, spec.vocab_size, spec.hidden_size
                )));
            }
            let bf16: Vec<u16> = match et_dtype.as_str() {
                "BF16" => et_raw
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect(),
                "F32" => et_raw
                    .chunks_exact(4)
                    .map(|c| {
                        let f = f32::from_le_bytes(c.try_into().unwrap());
                        ((f.to_bits() + 0x7FFF + ((f.to_bits() >> 16) & 1)) >> 16) as u16
                    })
                    .collect(),
                other => {
                    return Err(ArcFallError::InvalidModel(format!(
                        "unsupported embed_tokens dtype '{other}'"
                    )));
                }
            };
            let bytes = bf16.len() * 2;
            (EmbedTable::Bf16(bf16), bytes)
        };

        let (has_post_attn, has_post_ffn) = match spec.residual {
            ResidualKind::Standard {
                post_attn_norm,
                post_ffn_norm,
            } => (post_attn_norm.is_some(), post_ffn_norm.is_some()),
            ResidualKind::HyperConnection { .. } => {
                return Err(ArcFallError::InvalidModel(
                    "GenericDenseWeights only loads ResidualKind::Standard models".into(),
                ));
            }
        };

        let attn_q3 = std::env::var("ARCFALL_ATTN_Q3")
            .ok()
            .map(|v| v == "1")
            .unwrap_or(false);
        let mut qk_weightless_scale: Option<f32> = None;
        let mut layers = Vec::with_capacity(spec.num_hidden_layers);

        for l in 0..spec.num_hidden_layers {
            let lp = format!("{pfx}.layers.{l}");
            let input_ln = up.upload_tensor_f32(&mut st, &format!("{lp}.input_layernorm.weight"))?;

            let (post_attn_ln, pre_ffn_ln) = if has_post_attn {
                let pa = up.upload_tensor_f32(
                    &mut st,
                    &format!("{lp}.post_attention_layernorm.weight"),
                )?;
                let pf = up.upload_tensor_f32(
                    &mut st,
                    &format!("{lp}.pre_feedforward_layernorm.weight"),
                )?;
                (Some(pa), pf)
            } else {
                let pf = up.upload_tensor_f32(
                    &mut st,
                    &format!("{lp}.post_attention_layernorm.weight"),
                )?;
                (None, pf)
            };
            let post_ffn_ln = if has_post_ffn {
                Some(up.upload_tensor_f32(
                    &mut st,
                    &format!("{lp}.post_feedforward_layernorm.weight"),
                )?)
            } else {
                None
            };

            let (attn_gate, qk_norm) = match spec.layer_attn[l] {
                AttnKind::Gqa {
                    attn_gate,
                    qk_norm,
                    ..
                } => (attn_gate, qk_norm),
                other => {
                    return Err(ArcFallError::InvalidModel(format!(
                        "GenericDenseWeights layer {l}: unsupported AttnKind {other:?}"
                    )));
                }
            };

            let ap = format!("{lp}.self_attn");
            let q_proj = load_linear_auto(&mut up, &mut st, &format!("{ap}.q_proj"), dense_prec, attn_q3)?;
            let k_proj = load_linear_auto(&mut up, &mut st, &format!("{ap}.k_proj"), dense_prec, attn_q3)?;
            let v_proj = load_linear_auto(&mut up, &mut st, &format!("{ap}.v_proj"), dense_prec, attn_q3)?;
            let o_proj = load_linear_auto(&mut up, &mut st, &format!("{ap}.o_proj"), dense_prec, attn_q3)?;
            let gate_proj = if attn_gate {
                Some(load_linear_auto(
                    &mut up,
                    &mut st,
                    &format!("{ap}.gate_proj"),
                    dense_prec,
                    attn_q3,
                )?)
            } else {
                None
            };

            let (q_norm, k_norm) = match qk_norm {
                Some(qn) => match qn.kind {
                    NormKind::WeightlessRms { .. } => {
                        qk_weightless_scale = Some(qn.q_scale);
                        (None, None)
                    }
                    NormKind::Rms { .. } | NormKind::CenteredRms { .. } => (
                        Some(up.upload_tensor_f32(&mut st, &format!("{ap}.q_norm.weight"))?),
                        Some(up.upload_tensor_f32(&mut st, &format!("{ap}.k_norm.weight"))?),
                    ),
                },
                None => (None, None),
            };

            let mp = format!("{lp}.mlp");
            let mlp_gate = load_linear_auto(&mut up, &mut st, &format!("{mp}.gate_proj"), dense_prec, mlp_q3)?;
            let mlp_up = load_linear_auto(&mut up, &mut st, &format!("{mp}.up_proj"), dense_prec, mlp_q3)?;
            let mlp_down = load_linear_auto(&mut up, &mut st, &format!("{mp}.down_proj"), dense_prec, mlp_q3)?;

            layers.push(GqaLayerWeights {
                input_ln,
                post_attn_ln,
                pre_ffn_ln,
                post_ffn_ln,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                gate_proj,
                q_norm,
                k_norm,
                mlp_gate,
                mlp_up,
                mlp_down,
            });
        }

        let final_norm = up.upload_tensor_f32(&mut st, &format!("{pfx}.norm.weight"))?;
        let lm_head_base = if st.has_tensor("lm_head.weight") {
            "lm_head"
        } else if st.has_tensor(&format!("{pfx}.lm_head.weight")) {
            &format!("{pfx}.lm_head")
        } else {
            &format!("{pfx}.embed_tokens")
        };
        let lm_head = load_linear_auto(&mut up, &mut st, lm_head_base, dense_prec, false)?;

        let (qk_qw_const, qk_kw_const) = if let Some(q_scale) = qk_weightless_scale {
            let qw = vec![q_scale; spec.head_dim];
            let kw = vec![1.0f32; spec.head_dim];
            (Some(up.upload_f32(&qw)?), Some(up.upload_f32(&kw)?))
        } else {
            (None, None)
        };

        let vram_bytes = up.vram_bytes;
        drop(up);

        eprintln!(
            "[arcfall-weights] Loaded {} ({}L, mlp_q3={}) in {:.2}s: {:.2} GiB VRAM (+ {:.0} MiB RAM embed_tokens)",
            spec.arch_name,
            spec.num_hidden_layers,
            mlp_q3,
            t0.elapsed().as_secs_f64(),
            vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            emb_ram_bytes as f64 / (1024.0 * 1024.0),
        );

        Ok(Self {
            backend,
            spec,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            qk_qw_const,
            qk_kw_const,
            vram_bytes,
        })
    }

    /// Looks up `tokens` from Host RAM `embed_tokens` into `out [tokens.len() * hidden_size]`,
    /// optionally applying `spec.embed_norm` (`WeightlessRms`) inline on CPU (0 extra GPU kernel).
    pub fn lookup_embeddings(&self, tokens: &[u32], out: &mut [f32], apply_embed_norm: bool) {
        let h = self.spec.hidden_size;
        let vocab = self.spec.vocab_size;
        let norm_eps = if apply_embed_norm {
            self.spec.embed_norm.map(|n| n.eps())
        } else {
            None
        };
        for (r, &tok) in tokens.iter().enumerate() {
            let tid = (tok as usize).min(vocab - 1);
            let dst = &mut out[r * h..(r + 1) * h];
            match &self.embed_tokens {
                EmbedTable::Bf16(tbl) => {
                    let src = &tbl[tid * h..(tid + 1) * h];
                    for (d, &b) in dst.iter_mut().zip(src.iter()) {
                        *d = bf16_to_f32(b);
                    }
                }
                EmbedTable::Nvfp4 { w, s, outer_scale } => {
                    let w_row = &w[tid * (h / 2)..(tid + 1) * (h / 2)];
                    let s_row = &s[tid * (h / 16)..(tid + 1) * (h / 16)];
                    for (b, &sc_b) in s_row.iter().enumerate() {
                        let sc = decode_fp8_e4m3fn(sc_b) * *outer_scale;
                        let wb = b * 8;
                        let ob = b * 16;
                        for j in 0..8 {
                            let byte = w_row[wb + j];
                            dst[ob + 2 * j] = FP4_E2M1[(byte & 0x0F) as usize] * sc;
                            dst[ob + 2 * j + 1] = FP4_E2M1[((byte >> 4) & 0x0F) as usize] * sc;
                        }
                    }
                }
            }
            if let Some(eps) = norm_eps {
                let mut sum_sq = 0.0f32;
                for &v in dst.iter() {
                    sum_sq += v * v;
                }
                let inv = 1.0 / (sum_sq / (h as f32) + eps).sqrt();
                for d in dst.iter_mut() {
                    *d *= inv;
                }
            }
        }
    }
}

impl<B: ComputeBackend> Drop for GenericDenseWeights<B> {
    fn drop(&mut self) {
        let b = &*self.backend;
        for ly in &self.layers {
            let _ = b.free_device(ly.input_ln);
            if let Some(x) = ly.post_attn_ln {
                let _ = b.free_device(x);
            }
            let _ = b.free_device(ly.pre_ffn_ln);
            if let Some(x) = ly.post_ffn_ln {
                let _ = b.free_device(x);
            }
            ly.q_proj.free(b);
            ly.k_proj.free(b);
            ly.v_proj.free(b);
            ly.o_proj.free(b);
            if let Some(ref g) = ly.gate_proj {
                g.free(b);
            }
            if let Some(x) = ly.q_norm {
                let _ = b.free_device(x);
            }
            if let Some(x) = ly.k_norm {
                let _ = b.free_device(x);
            }
            ly.mlp_gate.free(b);
            ly.mlp_up.free(b);
            ly.mlp_down.free(b);
        }
        let _ = b.free_device(self.final_norm);
        self.lm_head.free(b);
        if let Some(x) = self.qk_qw_const {
            let _ = b.free_device(x);
        }
        if let Some(x) = self.qk_kw_const {
            let _ = b.free_device(x);
        }
    }
}
