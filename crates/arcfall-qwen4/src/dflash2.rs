//! Generalized DFlash 2 block-diffusion drafter driven by `DFlash2Spec` (parsed from `config.json`)
//! and unified `arcfall_core::LinearWeight` + `matmul_multi_rows`:
//! - Supports Qwen4-35B-A3B (`block=8, D=2048, HQ=16, HK=2, taps=[19,23,27,31,35]`),
//!   Muse-Glimmer-1.5-30B (`block=16, D=6656, HQ=32, HK=8, taps=[1,13,25,37,49]`),
//!   and any future DFlash2 drafter without duplicating drafter code.
//! - Uses `arcfall_core::LinearWeight` + `matmul_multi_rows` (shared Qwen4 Tensor Core dispatch).
//! - Memory optimized for 16 GB cards: FP8 backbone + sliding-window FP8 KV ring; both BF16
//!   codebooks stay in ordinary Host RAM (0 VRAM).

use crate::generic_weights::quantize_bf16_to_q3_0;
use crate::kv_pager::{d2h_via_pinned, h2d_via_pinned};
use crate::weights::Qwen4DenseWeights;
use arcfall_core::{
    matmul_multi_rows, ArcFallError, ComputeBackend, DeviceBuf, LinearWeight, PinnedBuf, Result,
    Stream,
};
use arcfall_io::dense_loader::{read_f32_vec, read_fp8_matrix, read_raw_bytes};
use arcfall_io::quant::bf16_to_f32;
use arcfall_io::safetensors::inspect_safetensors_header;
use std::fs::{self, File};
use std::path::Path;
use std::sync::Arc;

pub const QWEN4_DFLASH_BLOCK: usize = 8;
pub const QWEN4_DFLASH_TAP_LAYERS: [usize; 5] = [19, 23, 27, 31, 35];

const MAX_ATTN_SPLITS: usize = 16;

/// Complete configuration for any DFlash2 block-diffusion drafter (`config.json`).
#[derive(Debug, Clone)]
pub struct DFlash2Spec {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub block_size: usize,
    pub target_layer_ids: Vec<usize>,
    pub conv_group_size: usize,
    pub sliding_window: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub mask_token_id: u32,
    pub selector_rank: usize,
    pub top_k: usize,
}

impl DFlash2Spec {
    /// Default parameters matching `RadixArk/Qwen4-35B-A3B-Dflash2`.
    pub fn qwen4_default() -> Self {
        Self {
            num_layers: 5,
            hidden_size: 2048,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 128,
            intermediate_size: 6144,
            block_size: QWEN4_DFLASH_BLOCK,
            target_layer_ids: QWEN4_DFLASH_TAP_LAYERS.to_vec(),
            conv_group_size: 16,
            sliding_window: 2048,
            rope_theta: 10_000_000.0,
            rms_norm_eps: 1e-6,
            mask_token_id: 248_077,
            selector_rank: 256,
            top_k: 16,
        }
    }

    /// Parses `<dir>/config.json` (falling back to `qwen4_default()` when `config.json` is absent).
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let cfg_path = if dir.is_file() {
            dir.parent().unwrap_or(dir).join("config.json")
        } else {
            dir.join("config.json")
        };
        if !cfg_path.exists() {
            return Ok(Self::qwen4_default());
        }
        let raw = fs::read_to_string(&cfg_path).map_err(|e| {
            ArcFallError::InvalidModel(format!("read {}: {e}", cfg_path.display()))
        })?;
        let root: serde_json::Value = serde_json::from_str(&raw).map_err(|e| {
            ArcFallError::InvalidModel(format!("parse {}: {e}", cfg_path.display()))
        })?;
        let def = Self::qwen4_default();
        let df = root.get("dflash_config");

        let get_u = |v: &serde_json::Value, k: &str, d: usize| {
            v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize).unwrap_or(d)
        };
        let get_f = |v: &serde_json::Value, k: &str, d: f32| {
            v.get(k).and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(d)
        };

        let hidden_size = get_u(&root, "hidden_size", def.hidden_size);
        let num_attention_heads = get_u(&root, "num_attention_heads", def.num_attention_heads);
        let num_key_value_heads = get_u(&root, "num_key_value_heads", def.num_key_value_heads);
        let head_dim = get_u(
            &root,
            "head_dim",
            hidden_size / num_attention_heads.max(1),
        );
        let rope_theta = root
            .get("rope_parameters")
            .and_then(|r| r.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or_else(|| get_f(&root, "rope_theta", def.rope_theta));

        let block_size = df
            .and_then(|d| d.get("block_size"))
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .unwrap_or(def.block_size);
        let mask_token_id = df
            .and_then(|d| d.get("mask_token_id"))
            .and_then(|x| x.as_u64())
            .map(|x| x as u32)
            .unwrap_or(def.mask_token_id);
        let conv_group_size = df
            .and_then(|d| d.get("conv_group_size"))
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .unwrap_or(def.conv_group_size);
        let selector_rank = df
            .and_then(|d| d.get("selector_rank"))
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .unwrap_or(def.selector_rank);
        let top_k = df
            .and_then(|d| d.get("selector_top_k"))
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .unwrap_or(def.top_k);
        let target_layer_ids = df
            .and_then(|d| d.get("target_layer_ids"))
            .and_then(|x| x.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_u64().map(|u| u as usize))
                    .collect::<Vec<_>>()
            })
            .filter(|v| !v.is_empty())
            .unwrap_or(def.target_layer_ids);

        Ok(Self {
            num_layers: get_u(&root, "num_hidden_layers", def.num_layers),
            hidden_size,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            intermediate_size: get_u(&root, "intermediate_size", def.intermediate_size),
            block_size,
            target_layer_ids,
            conv_group_size,
            sliding_window: get_u(&root, "sliding_window", def.sliding_window),
            rope_theta,
            rms_norm_eps: get_f(&root, "rms_norm_eps", def.rms_norm_eps),
            mask_token_id,
            selector_rank,
            top_k,
        })
    }

    #[inline]
    pub fn ring_size(&self) -> usize {
        self.sliding_window + self.block_size.max(16)
    }

    #[inline]
    pub fn conv_proj_out(&self) -> usize {
        4 * (self.hidden_size / self.conv_group_size.max(1))
    }
}

struct DFlash2LayerKv {
    kc: DeviceBuf,
    ks: DeviceBuf,
    vc: DeviceBuf,
    vs: DeviceBuf,
}

/// Host-RAM snapshot of one lane's DFlash2 sliding-window FP8 KV ring.
pub struct DFlash2KvSnapshot {
    pub data: Vec<u8>,
}

impl DFlash2KvSnapshot {
    pub fn host_bytes(&self) -> usize {
        self.data.len()
    }
}

struct DFlash2Layer {
    in_ln: DeviceBuf,
    post_ln: DeviceBuf,
    attn_conv_base: DeviceBuf,
    attn_conv_proj: LinearWeight,
    mlp_conv_base: DeviceBuf,
    mlp_conv_proj: LinearWeight,
    q: LinearWeight,
    k: LinearWeight,
    v: LinearWeight,
    o: LinearWeight,
    gate: LinearWeight,
    up: LinearWeight,
    down: LinearWeight,
    q_norm: DeviceBuf,
    k_norm: DeviceBuf,
    /// Per-lane sliding-window FP8 KV rings (`len == num_lanes`).
    kv_lanes: Vec<DFlash2LayerKv>,
}

struct Scratch {
    res: DeviceBuf,
    xn: DeviceBuf,
    xn_conv: DeviceBuf,
    tmp: DeviceBuf,
    conv_coeff: DeviceBuf,
    q: DeviceBuf,
    kb: DeviceBuf,
    vb: DeviceBuf,
    att: DeviceBuf,
    part_o: DeviceBuf,
    part_m: DeviceBuf,
    part_l: DeviceBuf,
    g: DeviceBuf,
    u: DeviceBuf,
    ctx_c: DeviceBuf,
    ctx_tmp: DeviceBuf,
    ctx_k: DeviceBuf,
    ctx_v: DeviceBuf,
    base: DeviceBuf,
    part_val: DeviceBuf,
    part_idx: DeviceBuf,
    sel_out: DeviceBuf,
    topk_val: DeviceBuf,
    topk_idx: DeviceBuf,
    h_proj: DeviceBuf,
    pinned: PinnedBuf,
}

/// Architecture-agnostic DFlash2 block-diffusion drafter.
pub struct DFlash2Drafter<B: ComputeBackend> {
    backend: Arc<B>,
    pub spec: DFlash2Spec,
    fc: Vec<LinearWeight>,
    hidden_norm: DeviceBuf,
    layers: Vec<DFlash2Layer>,
    norm_w: DeviceBuf,
    mask_embed_gpu: DeviceBuf,
    sel_hidden_proj: LinearWeight,
    pred_cb: Vec<u8>,
    succ_cb: Vec<u8>,
    vocab: usize,
    chunk: usize,
    sc: Scratch,
    /// Reusable host D2H staging buffer for `(topk_val, topk_idx, h_proj)` (0 per-step heap allocs).
    sel_raw: Vec<u8>,
    pub vram_bytes: usize,
}

/// Backward-compatible alias used by `Qwen4Engine`.
pub type Qwen4DFlash2Drafter<B> = DFlash2Drafter<B>;

impl<B: ComputeBackend> DFlash2Drafter<B> {
    /// Loads a Qwen4 DFlash2 drafter (convenience wrapper preserving `Qwen4Engine` call signature).
    pub fn load(
        backend: Arc<B>,
        dir: &Path,
        dense: &Qwen4DenseWeights<B>,
        vocab: usize,
        chunk: usize,
        num_lanes: usize,
        stream: Stream,
    ) -> Result<Self> {
        let spec = DFlash2Spec::from_dir(dir)?;
        Self::load_with_spec(
            backend,
            dir,
            spec,
            vocab,
            chunk,
            num_lanes,
            |ids, out| dense.lookup_embeddings(ids, out),
            stream,
        )
    }

    /// Loads any DFlash2 drafter described by `spec`, decoupling embedding lookup from any
    /// model-specific weight struct.
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_spec<F>(
        backend: Arc<B>,
        dir: &Path,
        spec: DFlash2Spec,
        vocab: usize,
        chunk: usize,
        num_lanes: usize,
        mut embed_lookup: F,
        stream: Stream,
    ) -> Result<Self>
    where
        F: FnMut(&[u32], &mut [f32]),
    {
        let num_lanes = num_lanes.max(1);
        let d = spec.hidden_size;
        let hq = spec.num_attention_heads;
        let hk = spec.num_key_value_heads;
        let hd = spec.head_dim;
        let ff = spec.intermediate_size;
        let blk = spec.block_size;
        let n_taps = spec.target_layer_ids.len();
        let ring = spec.ring_size();
        let conv_proj_out = spec.conv_proj_out();
        let top_k = spec.top_k;
        let r_rank = spec.selector_rank;

        let st_path = if dir.is_file() {
            dir.to_path_buf()
        } else {
            dir.join("model.safetensors")
        };
        let hdr = inspect_safetensors_header(&st_path)?;
        let base = 8u64 + hdr.header_len;
        let mut f = File::open(&st_path)?;
        let pinned_up = backend.alloc_pinned(32 * 1024 * 1024)?;
        let mut vram = 0usize;

        let upload_bytes = |bytes: &[u8], vram: &mut usize| -> Result<DeviceBuf> {
            let dev = backend.alloc_device(bytes.len().max(16))?;
            *vram += bytes.len().max(16);
            let mut off = 0usize;
            while off < bytes.len() {
                let take = (bytes.len() - off).min(pinned_up.size_bytes);
                unsafe {
                    let dst = backend.pinned_as_mut_slice(pinned_up)?;
                    dst[..take].copy_from_slice(&bytes[off..off + take]);
                }
                backend.memcpy_h2d_async(dev, off, pinned_up, 0, take, stream)?;
                backend.sync_stream(stream)?;
                off += take;
            }
            Ok(dev)
        };
        let upload_f32 = |vals: &[f32], vram: &mut usize| -> Result<DeviceBuf> {
            let raw = unsafe {
                std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4)
            };
            upload_bytes(raw, vram)
        };
        let load_vec = |f: &mut File, name: &str, vram: &mut usize| -> Result<DeviceBuf> {
            let v = read_f32_vec(f, &hdr, base, name)?;
            upload_f32(&v, vram)
        };
        let load_fp8 = |f: &mut File, name: &str, vram: &mut usize| -> Result<LinearWeight> {
            let m = read_fp8_matrix(f, &hdr, base, name)?;
            let w = upload_bytes(&m.data, vram)?;
            let scales = upload_f32(&m.row_scales, vram)?;
            Ok(LinearWeight::Fp8 {
                w,
                scales,
                n_rows: m.n_rows,
                k_cols: m.k_cols,
            })
        };

        let use_q3 = d >= 4096;
        let load_mat = |f: &mut File, name: &str, vram: &mut usize| -> Result<LinearWeight> {
            if use_q3 {
                let info = hdr.tensors.get(name).ok_or_else(|| {
                    ArcFallError::InvalidModel(format!("missing dflash2 tensor {name}"))
                })?;
                let n_rows = info.shape[0];
                let k_cols = info.shape[1];
                if n_rows % 16 == 0 && k_cols % 64 == 0 {
                    let raw = read_raw_bytes(f, &hdr, base, name)?;
                    let (wb, sb) = quantize_bf16_to_q3_0(&raw, n_rows, k_cols);
                    let w = upload_bytes(&wb, vram)?;
                    let scales = upload_bytes(&sb, vram)?;
                    return Ok(LinearWeight::Q3 {
                        w,
                        scales,
                        n_rows,
                        k_cols,
                    });
                }
            }
            load_fp8(f, name, vram)
        };

        // Split `fc.weight [D, n_taps*D]` into `n_taps` `[D, D]` blocks (Q3_0 for D>=4096, FP8 for D<4096).
        let mut fc = Vec::with_capacity(n_taps);
        if use_q3 && d % 64 == 0 {
            let fc_raw = read_raw_bytes(&mut f, &hdr, base, "fc.weight")?;
            for t in 0..n_taps {
                let mut sub_bf16 = vec![0u8; d * d * 2];
                for r in 0..d {
                    let src = &fc_raw[(r * n_taps * d + t * d) * 2..(r * n_taps * d + (t + 1) * d) * 2];
                    sub_bf16[r * d * 2..(r + 1) * d * 2].copy_from_slice(src);
                }
                let (wb, sb) = quantize_bf16_to_q3_0(&sub_bf16, d, d);
                let w = upload_bytes(&wb, &mut vram)?;
                let scales = upload_bytes(&sb, &mut vram)?;
                fc.push(LinearWeight::Q3 {
                    w,
                    scales,
                    n_rows: d,
                    k_cols: d,
                });
            }
        } else {
            let fc_full = read_fp8_matrix(&mut f, &hdr, base, "fc.weight")?;
            if fc_full.n_rows != d || fc_full.k_cols != n_taps * d {
                return Err(ArcFallError::InvalidModel(format!(
                    "DFlash2 fc.weight shape [{}, {}] != [{}, {}]",
                    fc_full.n_rows,
                    fc_full.k_cols,
                    d,
                    n_taps * d
                )));
            }
            for t in 0..n_taps {
                let mut sub = vec![0u8; d * d];
                for r in 0..d {
                    let src = &fc_full.data[r * (n_taps * d) + t * d..r * (n_taps * d) + (t + 1) * d];
                    sub[r * d..(r + 1) * d].copy_from_slice(src);
                }
                let w = upload_bytes(&sub, &mut vram)?;
                let scales = upload_f32(&fc_full.row_scales, &mut vram)?;
                fc.push(LinearWeight::Fp8 {
                    w,
                    scales,
                    n_rows: d,
                    k_cols: d,
                });
            }
        }

        let hidden_norm = load_vec(&mut f, "hidden_norm.weight", &mut vram)?;
        let norm_w = load_vec(&mut f, "norm.weight", &mut vram)?;

        let mut layers = Vec::with_capacity(spec.num_layers);
        for l in 0..spec.num_layers {
            let p = format!("layers.{l}");
            let in_ln = load_vec(&mut f, &format!("{p}.input_layernorm.weight"), &mut vram)?;
            let post_ln = load_vec(
                &mut f,
                &format!("{p}.post_attention_layernorm.weight"),
                &mut vram,
            )?;
            let attn_conv_base =
                load_vec(&mut f, &format!("{p}.attention_conv.base_kernel"), &mut vram)?;
            let attn_conv_proj = load_fp8(
                &mut f,
                &format!("{p}.attention_conv.kernel_projection.weight"),
                &mut vram,
            )?;
            let mlp_conv_base = load_vec(&mut f, &format!("{p}.mlp_conv.base_kernel"), &mut vram)?;
            let mlp_conv_proj = load_fp8(
                &mut f,
                &format!("{p}.mlp_conv.kernel_projection.weight"),
                &mut vram,
            )?;
            let q = load_mat(&mut f, &format!("{p}.self_attn.q_proj.weight"), &mut vram)?;
            let k = load_mat(&mut f, &format!("{p}.self_attn.k_proj.weight"), &mut vram)?;
            let v = load_mat(&mut f, &format!("{p}.self_attn.v_proj.weight"), &mut vram)?;
            let o = load_mat(&mut f, &format!("{p}.self_attn.o_proj.weight"), &mut vram)?;
            let gate = load_mat(&mut f, &format!("{p}.mlp.gate_proj.weight"), &mut vram)?;
            let up = load_mat(&mut f, &format!("{p}.mlp.up_proj.weight"), &mut vram)?;
            let down = load_mat(&mut f, &format!("{p}.mlp.down_proj.weight"), &mut vram)?;
            let q_norm = load_vec(&mut f, &format!("{p}.self_attn.q_norm.weight"), &mut vram)?;
            let k_norm = load_vec(&mut f, &format!("{p}.self_attn.k_norm.weight"), &mut vram)?;

            let mut kv_lanes = Vec::with_capacity(num_lanes);
            for _ in 0..num_lanes {
                let kc = backend.alloc_device(ring * hk * hd)?;
                let ks = backend.alloc_device(ring * hk * 4)?;
                let vc = backend.alloc_device(ring * hk * hd)?;
                let vs = backend.alloc_device(ring * hk * 4)?;
                vram += ring * hk * (2 * hd + 8);
                kv_lanes.push(DFlash2LayerKv { kc, ks, vc, vs });
            }

            layers.push(DFlash2Layer {
                in_ln,
                post_ln,
                attn_conv_base,
                attn_conv_proj,
                mlp_conv_base,
                mlp_conv_proj,
                q,
                k,
                v,
                o,
                gate,
                up,
                down,
                q_norm,
                k_norm,
                kv_lanes,
            });
        }

        let sel_hidden_proj = load_fp8(
            &mut f,
            "candidate_selector.hidden_projection.weight",
            &mut vram,
        )?;
        let pred_cb = read_raw_bytes(&mut f, &hdr, base, "candidate_selector.predecessor_codebook")?;
        let succ_cb = read_raw_bytes(&mut f, &hdr, base, "candidate_selector.successor_codebook")?;

        // Upload `(block_size - 1)` repeated mask embeddings -> 1 D2D copy per draft!
        let mut mask_f32 = vec![0.0f32; d];
        embed_lookup(&[spec.mask_token_id], &mut mask_f32);
        let mut mask_rep = Vec::with_capacity((blk - 1) * d);
        for _ in 1..blk {
            mask_rep.extend_from_slice(&mask_f32);
        }
        let mask_embed_gpu = upload_f32(&mask_rep, &mut vram)?;

        let _ = backend.free_pinned(pinned_up);

        let num_topk_blocks = vocab.div_ceil(4096).max(1);
        let topk_val_bytes = (blk - 1) * top_k * 4;
        let topk_idx_bytes = (blk - 1) * top_k * 4;
        let h_proj_bytes = (blk - 1) * r_rank * 4;
        let sel_total_bytes = topk_val_bytes + topk_idx_bytes + h_proj_bytes;
        let sel_out = backend.alloc_device(sel_total_bytes)?;
        vram += sel_total_bytes;
        let topk_val = sel_out.slice(0, topk_val_bytes);
        let topk_idx = sel_out.slice(topk_val_bytes, topk_idx_bytes);
        let h_proj = sel_out.slice(topk_val_bytes + topk_idx_bytes, h_proj_bytes);

        let mut a = |n: usize| -> Result<DeviceBuf> {
            let b = backend.alloc_device(n * 4)?;
            vram += n * 4;
            Ok(b)
        };

        let sc = Scratch {
            res: a(blk * d)?,
            xn: a(blk * d)?,
            xn_conv: a(blk * d)?,
            tmp: a(blk * d)?,
            conv_coeff: a(blk * conv_proj_out)?,
            q: a(blk * hq * hd)?,
            kb: a(blk * hk * hd)?,
            vb: a(blk * hk * hd)?,
            att: a(blk * hq * hd)?,
            part_o: a(blk * hq * MAX_ATTN_SPLITS * hd)?,
            part_m: a(blk * hq * MAX_ATTN_SPLITS)?,
            part_l: a(blk * hq * MAX_ATTN_SPLITS)?,
            g: a(blk * ff)?,
            u: a(blk * ff)?,
            ctx_c: a(chunk * d)?,
            ctx_tmp: a(chunk * d)?,
            ctx_k: a(chunk * hk * hd)?,
            ctx_v: a(chunk * hk * hd)?,
            base: a((blk - 1) * vocab)?,
            part_val: a((blk - 1) * num_topk_blocks * top_k)?,
            part_idx: a((blk - 1) * num_topk_blocks * top_k)?,
            sel_out,
            topk_val,
            topk_idx,
            h_proj,
            pinned: backend.alloc_pinned(blk * d * 4)?,
        };

        eprintln!(
            "[dflash2] Loaded {}L FP8 drafter (D={}, block={}, taps={:?}): {:.1} MiB VRAM (+ {:.0} MiB RAM codebooks)",
            spec.num_layers,
            d,
            blk,
            spec.target_layer_ids,
            vram as f64 / (1024.0 * 1024.0),
            (pred_cb.len() + succ_cb.len()) as f64 / (1024.0 * 1024.0),
        );

        Ok(Self {
            backend,
            spec,
            fc,
            hidden_norm,
            layers,
            norm_w,
            mask_embed_gpu,
            sel_hidden_proj,
            pred_cb,
            succ_cb,
            vocab,
            chunk,
            sc,
            sel_raw: vec![0u8; sel_total_bytes],
            vram_bytes: vram,
        })
    }

    /// Commits `m` newly accepted target hidden taps `[5][m, D]` at positions `pos0..pos0+m`
    /// into lane `0`'s DFlash2 sliding-window FP8 KV cache.
    pub fn commit_context(
        &mut self,
        taps: &[DeviceBuf; 5],
        pos0: usize,
        m: usize,
        stream: Stream,
    ) -> Result<()> {
        self.commit_context_slice(0, taps, pos0, m, stream)
    }

    /// Commits `m` newly accepted target hidden taps `[5][m, D]` at positions `pos0..pos0+m`
    /// into `lane`'s DFlash2 sliding-window FP8 KV cache.
    pub fn commit_context_lane(
        &mut self,
        lane: usize,
        taps: &[DeviceBuf; 5],
        pos0: usize,
        m: usize,
        stream: Stream,
    ) -> Result<()> {
        self.commit_context_slice(lane, taps, pos0, m, stream)
    }

    /// Generic tap-slice commit supporting any `n_taps == self.fc.len()`.
    pub fn commit_context_slice(
        &mut self,
        lane: usize,
        taps: &[DeviceBuf],
        pos0: usize,
        m: usize,
        stream: Stream,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        let b = &*self.backend;
        let sc = &self.sc;
        let d = self.spec.hidden_size;
        let hk = self.spec.num_key_value_heads;
        let ring = self.spec.ring_size();
        let theta = self.spec.rope_theta;
        let eps = self.spec.rms_norm_eps;

        let mut off = 0usize;
        while off < m {
            let take = (m - off).min(self.chunk);
            for (t, fc_w) in self.fc.iter().enumerate() {
                let src = taps[t].slice(off * d * 4, take * d * 4);
                let dst = if t == 0 { sc.ctx_c } else { sc.ctx_tmp };
                matmul_multi_rows(b, &[(fc_w, src, dst)], take, stream)?;
                if t > 0 {
                    b.vec_add(sc.ctx_c, sc.ctx_c, sc.ctx_tmp, take * d, stream)?;
                }
            }
            b.rms_norm(sc.ctx_c, sc.ctx_c, self.hidden_norm, take, d, eps, stream)?;

            for ly in &self.layers {
                let kv = &ly.kv_lanes[lane];
                matmul_multi_rows(
                    b,
                    &[(&ly.k, sc.ctx_c, sc.ctx_k), (&ly.v, sc.ctx_c, sc.ctx_v)],
                    take,
                    stream,
                )?;
                b.dspark_head_norm_rope(sc.ctx_k, ly.k_norm, hk, take, pos0 + off, theta, eps, stream)?;
                b.dspark_ctx_store_fp8(
                    kv.kc,
                    kv.ks,
                    kv.vc,
                    kv.vs,
                    sc.ctx_k,
                    sc.ctx_v,
                    pos0 + off,
                    take,
                    ring,
                    hk,
                    false,
                    None,
                    stream,
                )?;
            }
            off += take;
        }
        Ok(())
    }

    /// Runs the shared DFlash2 GPU backbone + target `lm_head` + Top-K + selector projection,
    /// populating `self.sel_raw` with `(topk_val, topk_idx, h_proj)`.
    #[allow(clippy::too_many_arguments)]
    fn run_draft_backbone<F>(
        &mut self,
        lane: usize,
        lm_head: &LinearWeight,
        mut embed_lookup: F,
        anchor: u32,
        p: usize,
        n: usize,
        stream: Stream,
    ) -> Result<()>
    where
        F: FnMut(&[u32], &mut [f32]),
    {
        let b = &*self.backend;
        let sc = &self.sc;
        let d = self.spec.hidden_size;
        let hq = self.spec.num_attention_heads;
        let hk = self.spec.num_key_value_heads;
        let hd = self.spec.head_dim;
        let ff = self.spec.intermediate_size;
        let blk = self.spec.block_size;
        let conv_g = self.spec.conv_group_size;
        let window = self.spec.sliding_window;
        let ring = self.spec.ring_size();
        let theta = self.spec.rope_theta;
        let eps = self.spec.rms_norm_eps;

        unsafe {
            let dst = b.pinned_as_mut_slice(sc.pinned)?;
            let f32_sl = std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut f32, d);
            embed_lookup(&[anchor], f32_sl);
        }
        b.memcpy_h2d_async(sc.res, 0, sc.pinned, 0, d * 4, stream)?;
        b.vec_copy(
            sc.res.slice(d * 4, (blk - 1) * d * 4),
            self.mask_embed_gpu,
            (blk - 1) * d,
            stream,
        )?;
        b.rms_norm(sc.xn, sc.res, self.layers[0].in_ln, blk, d, eps, stream)?;

        let scale = 1.0 / (hd as f32).sqrt();
        for (l, ly) in self.layers.iter().enumerate() {
            matmul_multi_rows(b, &[(&ly.attn_conv_proj, sc.xn, sc.conv_coeff)], blk, stream)?;
            b.dflash2_conv_prepare(
                sc.xn_conv,
                sc.xn,
                sc.conv_coeff,
                ly.attn_conv_base,
                blk,
                d,
                conv_g,
                stream,
            )?;
            matmul_multi_rows(
                b,
                &[
                    (&ly.q, sc.xn_conv, sc.q),
                    (&ly.k, sc.xn_conv, sc.kb),
                    (&ly.v, sc.xn_conv, sc.vb),
                ],
                blk,
                stream,
            )?;
            b.dspark_qk_norm_rope(sc.q, sc.kb, ly.q_norm, ly.k_norm, hq, hk, blk, p, theta, eps, stream)?;
            let kv = &ly.kv_lanes[lane];
            b.dflash2_attn_fp8(
                sc.att,
                sc.part_o,
                sc.part_m,
                sc.part_l,
                sc.q,
                sc.kb,
                sc.vb,
                kv.kc,
                kv.ks,
                kv.vc,
                kv.vs,
                blk,
                p,
                window,
                ring,
                hq,
                hk,
                blk,
                scale,
                false,
                None,
                stream,
            )?;
            matmul_multi_rows(b, &[(&ly.o, sc.att, sc.tmp)], blk, stream)?;
            b.dflash2_conv_finish_add_rmsnorm(
                sc.res,
                sc.xn,
                sc.tmp,
                sc.conv_coeff,
                ly.attn_conv_base,
                ly.post_ln,
                blk,
                d,
                conv_g,
                eps,
                stream,
            )?;

            matmul_multi_rows(b, &[(&ly.mlp_conv_proj, sc.xn, sc.conv_coeff)], blk, stream)?;
            b.dflash2_conv_prepare(
                sc.xn_conv,
                sc.xn,
                sc.conv_coeff,
                ly.mlp_conv_base,
                blk,
                d,
                conv_g,
                stream,
            )?;
            matmul_multi_rows(
                b,
                &[(&ly.gate, sc.xn_conv, sc.g), (&ly.up, sc.xn_conv, sc.u)],
                blk,
                stream,
            )?;
            b.silu_mul(sc.g, sc.g, sc.u, blk * ff, stream)?;
            matmul_multi_rows(b, &[(&ly.down, sc.g, sc.tmp)], blk, stream)?;
            let next_ln = if l + 1 < self.layers.len() {
                self.layers[l + 1].in_ln
            } else {
                self.norm_w
            };
            b.dflash2_conv_finish_add_rmsnorm(
                sc.res,
                sc.xn,
                sc.tmp,
                sc.conv_coeff,
                ly.mlp_conv_base,
                next_ln,
                blk,
                d,
                conv_g,
                eps,
                stream,
            )?;
        }

        // Unary logits via target `lm_head` on rows 1..=n, exact Top-K, and selector projection.
        let hb = sc.xn.slice(d * 4, n * d * 4);
        lm_head.matmul_rows(b, sc.base, hb, n, stream)?;
        b.topk16_rows(
            sc.topk_val,
            sc.topk_idx,
            sc.part_val,
            sc.part_idx,
            sc.base,
            n,
            self.vocab,
            stream,
        )?;
        matmul_multi_rows(b, &[(&self.sel_hidden_proj, hb, sc.h_proj)], n, stream)?;
        b.memcpy_d2h_sync(&mut self.sel_raw, sc.sel_out, 0, stream)?;
        Ok(())
    }

    /// Drafts `n` (`1..block_size`) greedy candidate tokens following `anchor` at position `p` on lane `0`.
    pub fn draft_tokens(
        &mut self,
        dense: &Qwen4DenseWeights<B>,
        anchor: u32,
        p: usize,
        n: usize,
        stream: Stream,
    ) -> Result<Vec<u32>> {
        self.draft_tokens_lane(0, dense, anchor, p, n, stream)
    }

    /// Drafts `n` (`1..block_size`) greedy candidate tokens on `lane` (Qwen4 wrapper).
    pub fn draft_tokens_lane(
        &mut self,
        lane: usize,
        dense: &Qwen4DenseWeights<B>,
        anchor: u32,
        p: usize,
        n: usize,
        stream: Stream,
    ) -> Result<Vec<u32>> {
        self.draft_tokens_generic(
            lane,
            &dense.lm_head,
            |ids, out| dense.lookup_embeddings(ids, out),
            anchor,
            p,
            n,
            stream,
        )
    }

    /// Architecture-agnostic greedy DFlash2 drafting (works with any target model's `lm_head` + embedding table).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_tokens_generic<F>(
        &mut self,
        lane: usize,
        lm_head: &LinearWeight,
        embed_lookup: F,
        anchor: u32,
        p: usize,
        n: usize,
        stream: Stream,
    ) -> Result<Vec<u32>>
    where
        F: FnMut(&[u32], &mut [f32]),
    {
        let blk = self.spec.block_size;
        let top_k = self.spec.top_k;
        let r_rank = self.spec.selector_rank;
        let n = n.clamp(1, blk - 1);

        self.run_draft_backbone(lane, lm_head, embed_lookup, anchor, p, n, stream)?;

        let val_off = 0usize;
        let idx_off = (blk - 1) * top_k * 4;
        let hp_off = idx_off + (blk - 1) * top_k * 4;
        let raw = &self.sel_raw;
        let rd_f32 = |off: usize| f32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
        let rd_u32 = |off: usize| u32::from_le_bytes(raw[off..off + 4].try_into().unwrap());

        let mut out = Vec::with_capacity(n);
        let mut pred = anchor as usize;
        let mut q_vec = vec![0.0f32; r_rank];
        for pos in 0..n {
            let pred_base = pred * r_rank * 2;
            let hp_row = hp_off + pos * r_rank * 4;
            for r in 0..r_rank {
                let p_bits = u16::from_le_bytes([
                    self.pred_cb[pred_base + 2 * r],
                    self.pred_cb[pred_base + 2 * r + 1],
                ]);
                q_vec[r] = bf16_to_f32(p_bits) * rd_f32(hp_row + r * 4);
            }
            let mut best_id = 0u32;
            let mut best_score = f32::NEG_INFINITY;
            for c in 0..top_k {
                let slot = pos * top_k + c;
                let cid = rd_u32(idx_off + slot * 4);
                let unary = rd_f32(val_off + slot * 4);
                let succ_base = cid as usize * r_rank * 2;
                let mut acc = 0.0f32;
                for r in 0..r_rank {
                    let s_bits = u16::from_le_bytes([
                        self.succ_cb[succ_base + 2 * r],
                        self.succ_cb[succ_base + 2 * r + 1],
                    ]);
                    acc += q_vec[r] * bf16_to_f32(s_bits);
                }
                let sc_tot = unary + acc;
                if sc_tot > best_score {
                    best_score = sc_tot;
                    best_id = cid;
                }
            }
            out.push(best_id);
            pred = best_id as usize;
        }
        Ok(out)
    }

    /// Sampled DFlash2 drafting for lossless Leviathan speculative sampling (Qwen4 wrapper).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_tokens_sampled_lane(
        &mut self,
        lane: usize,
        dense: &Qwen4DenseWeights<B>,
        anchor: u32,
        p: usize,
        n: usize,
        temperature: f32,
        top_p: f32,
        top_k: usize,
        rng_state: &mut u64,
        stream: Stream,
    ) -> Result<(Vec<u32>, Vec<Vec<(u32, f32)>>)> {
        self.draft_tokens_sampled_generic(
            lane,
            &dense.lm_head,
            |ids, out| dense.lookup_embeddings(ids, out),
            anchor,
            p,
            n,
            temperature,
            top_p,
            top_k,
            rng_state,
            stream,
        )
    }

    /// Architecture-agnostic sampled DFlash2 drafting returning `(draft_ids, q_dists)`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_tokens_sampled_generic<F>(
        &mut self,
        lane: usize,
        lm_head: &LinearWeight,
        embed_lookup: F,
        anchor: u32,
        p: usize,
        n: usize,
        temperature: f32,
        top_p: f32,
        top_k_req: usize,
        rng_state: &mut u64,
        stream: Stream,
    ) -> Result<(Vec<u32>, Vec<Vec<(u32, f32)>>)>
    where
        F: FnMut(&[u32], &mut [f32]),
    {
        let blk = self.spec.block_size;
        let top_k = self.spec.top_k;
        let r_rank = self.spec.selector_rank;
        let n = n.clamp(1, blk - 1);

        self.run_draft_backbone(lane, lm_head, embed_lookup, anchor, p, n, stream)?;

        let val_off = 0usize;
        let idx_off = (blk - 1) * top_k * 4;
        let hp_off = idx_off + (blk - 1) * top_k * 4;
        let raw = &self.sel_raw;
        let rd_f32 = |off: usize| f32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
        let rd_u32 = |off: usize| u32::from_le_bytes(raw[off..off + 4].try_into().unwrap());

        let inv_t = 1.0 / temperature.max(1e-4);
        let eff_k = if top_k_req > 0 { top_k_req.min(top_k) } else { top_k };
        let mut out = Vec::with_capacity(n);
        let mut q_dists = Vec::with_capacity(n);
        let mut pred = anchor as usize;
        let mut q_vec = vec![0.0f32; r_rank];

        let next_u = |st: &mut u64| -> f32 {
            let mut x = *st;
            if x == 0 {
                x = 0x9E37_79B9_7F4A_7C15;
            }
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            *st = x;
            ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / ((1u64 << 24) as f32)
        };

        for pos in 0..n {
            let pred_base = pred * r_rank * 2;
            let hp_row = hp_off + pos * r_rank * 4;
            for r in 0..r_rank {
                let p_bits = u16::from_le_bytes([
                    self.pred_cb[pred_base + 2 * r],
                    self.pred_cb[pred_base + 2 * r + 1],
                ]);
                q_vec[r] = bf16_to_f32(p_bits) * rd_f32(hp_row + r * 4);
            }
            let mut cands: Vec<(u32, f32)> = Vec::with_capacity(top_k);
            let mut max_s = f32::NEG_INFINITY;
            for c in 0..top_k {
                let slot = pos * top_k + c;
                let cid = rd_u32(idx_off + slot * 4);
                let unary = rd_f32(val_off + slot * 4);
                let succ_base = cid as usize * r_rank * 2;
                let mut acc = 0.0f32;
                for r in 0..r_rank {
                    let s_bits = u16::from_le_bytes([
                        self.succ_cb[succ_base + 2 * r],
                        self.succ_cb[succ_base + 2 * r + 1],
                    ]);
                    acc += q_vec[r] * bf16_to_f32(s_bits);
                }
                let sc_tot = unary + acc;
                if sc_tot > max_s {
                    max_s = sc_tot;
                }
                cands.push((cid, sc_tot));
            }
            cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            cands.truncate(eff_k.max(1));
            let mut sum = 0.0f32;
            for (_, v) in &mut cands {
                *v = ((*v - max_s) * inv_t).exp();
                sum += *v;
            }
            let inv_sum = 1.0 / sum.max(1e-12);
            let mut cdf = 0.0f32;
            let mut cut = cands.len();
            for (i, (_, pr)) in cands.iter_mut().enumerate() {
                *pr *= inv_sum;
                cdf += *pr;
                if top_p < 1.0 && cdf >= top_p {
                    cut = i + 1;
                    break;
                }
            }
            cands.truncate(cut.max(1));
            let renorm: f32 = cands.iter().map(|(_, pr)| *pr).sum();
            let inv_r = 1.0 / renorm.max(1e-12);
            for (_, pr) in &mut cands {
                *pr *= inv_r;
            }

            let u = next_u(rng_state);
            let mut acc_p = 0.0f32;
            let mut chosen = cands[0].0;
            for &(cid, pr) in &cands {
                acc_p += pr;
                chosen = cid;
                if acc_p >= u {
                    break;
                }
            }
            out.push(chosen);
            q_dists.push(cands);
            pred = chosen as usize;
        }
        Ok((out, q_dists))
    }

    /// Captures one lane's DFlash2 sliding-window FP8 KV ring to Host RAM.
    pub fn capture_kv_lane(
        &self,
        lane: usize,
        pinned: PinnedBuf,
        stream: Stream,
    ) -> Result<DFlash2KvSnapshot> {
        let ring = self.spec.ring_size();
        let hk = self.spec.num_key_value_heads;
        let hd = self.spec.head_dim;
        let kc_b = ring * hk * hd;
        let ks_b = ring * hk * 4;
        let per_layer = 2 * (kc_b + ks_b);
        let mut data = vec![0u8; self.layers.len() * per_layer];
        let mut off = 0usize;
        for ly in &self.layers {
            let kv = &ly.kv_lanes[lane];
            d2h_via_pinned(&*self.backend, &mut data[off..off + kc_b], kv.kc, 0, pinned, stream)?;
            off += kc_b;
            d2h_via_pinned(&*self.backend, &mut data[off..off + ks_b], kv.ks, 0, pinned, stream)?;
            off += ks_b;
            d2h_via_pinned(&*self.backend, &mut data[off..off + kc_b], kv.vc, 0, pinned, stream)?;
            off += kc_b;
            d2h_via_pinned(&*self.backend, &mut data[off..off + ks_b], kv.vs, 0, pinned, stream)?;
            off += ks_b;
        }
        Ok(DFlash2KvSnapshot { data })
    }

    /// Restores one lane's DFlash2 sliding-window FP8 KV ring from Host RAM.
    pub fn restore_kv_lane(
        &self,
        lane: usize,
        snap: &DFlash2KvSnapshot,
        pinned: PinnedBuf,
        stream: Stream,
    ) -> Result<()> {
        let ring = self.spec.ring_size();
        let hk = self.spec.num_key_value_heads;
        let hd = self.spec.head_dim;
        let kc_b = ring * hk * hd;
        let ks_b = ring * hk * 4;
        let mut off = 0usize;
        for ly in &self.layers {
            let kv = &ly.kv_lanes[lane];
            h2d_via_pinned(&*self.backend, kv.kc, 0, &snap.data[off..off + kc_b], pinned, stream)?;
            off += kc_b;
            h2d_via_pinned(&*self.backend, kv.ks, 0, &snap.data[off..off + ks_b], pinned, stream)?;
            off += ks_b;
            h2d_via_pinned(&*self.backend, kv.vc, 0, &snap.data[off..off + kc_b], pinned, stream)?;
            off += kc_b;
            h2d_via_pinned(&*self.backend, kv.vs, 0, &snap.data[off..off + ks_b], pinned, stream)?;
            off += ks_b;
        }
        Ok(())
    }
}

impl<B: ComputeBackend> Drop for DFlash2Drafter<B> {
    fn drop(&mut self) {
        let b = &*self.backend;
        for m in &self.fc {
            m.free(b);
        }
        let _ = b.free_device(self.hidden_norm);
        let _ = b.free_device(self.norm_w);
        let _ = b.free_device(self.mask_embed_gpu);
        self.sel_hidden_proj.free(b);
        for ly in &self.layers {
            let _ = b.free_device(ly.in_ln);
            let _ = b.free_device(ly.post_ln);
            let _ = b.free_device(ly.attn_conv_base);
            ly.attn_conv_proj.free(b);
            let _ = b.free_device(ly.mlp_conv_base);
            ly.mlp_conv_proj.free(b);
            ly.q.free(b);
            ly.k.free(b);
            ly.v.free(b);
            ly.o.free(b);
            ly.gate.free(b);
            ly.up.free(b);
            ly.down.free(b);
            let _ = b.free_device(ly.q_norm);
            let _ = b.free_device(ly.k_norm);
            for kv in &ly.kv_lanes {
                let _ = b.free_device(kv.kc);
                let _ = b.free_device(kv.ks);
                let _ = b.free_device(kv.vc);
                let _ = b.free_device(kv.vs);
            }
        }
        let bufs = [
            self.sc.res,
            self.sc.xn,
            self.sc.xn_conv,
            self.sc.tmp,
            self.sc.conv_coeff,
            self.sc.q,
            self.sc.kb,
            self.sc.vb,
            self.sc.att,
            self.sc.part_o,
            self.sc.part_m,
            self.sc.part_l,
            self.sc.g,
            self.sc.u,
            self.sc.ctx_c,
            self.sc.ctx_tmp,
            self.sc.ctx_k,
            self.sc.ctx_v,
            self.sc.base,
            self.sc.part_val,
            self.sc.part_idx,
            self.sc.sel_out,
        ];
        for buf in bufs {
            let _ = b.free_device(buf);
        }
        let _ = b.free_pinned(self.sc.pinned);
    }
}
