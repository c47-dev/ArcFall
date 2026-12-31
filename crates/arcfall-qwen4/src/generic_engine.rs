//! Architecture-agnostic Dense GQA Transformer Engine (`GenericDenseEngine<B>`) driven by
//! `arcfall_core::ModelSpec`, directly inheriting Qwen4's core serving optimizations:
//! - Unified `LinearWeight` + `matmul_multi_rows` (`Q/K/V[/Gate]` & `MLP gate/up` batched projections)
//! - Fused SwiGLU + down projection (`LinearWeight::matmul_swiglu_rows`)
//! - CPU embedding lookup -> upfront H2D DMA -> 0 CPU-sync forward pass (single HIP Graph per step)
//! - Hybrid sliding-window / full-causal FP8 KV cache
//! - Optional generalized `DFlash2Drafter` speculative decoding (for any model with a DFlash2 drafter)

use crate::dflash2::{DFlash2Drafter, DFlash2Spec};
use crate::engine::sample_from_logits;
use crate::generic_weights::GenericDenseWeights;
use crate::weights::DensePrecision;
use arcfall_core::backend::PrefillAttnParams;
use arcfall_core::{
    matmul_multi_rows, ArcFallError, AttnKind, ComputeBackend, DeviceBuf, LinearWeight, ModelSpec,
    NormKind, PinnedBuf, QueueKind, ResidualKind, Result, Stream,
};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

const MAX_ATTN_SPLITS: usize = 16;

/// Configuration for `GenericDenseEngine`.
#[derive(Debug, Clone)]
pub struct GenericEngineConfig {
    pub model_dir: PathBuf,
    pub dflash2_dir: Option<PathBuf>,
    pub max_seq: usize,
    pub prefill_chunk: usize,
    pub dense_precision: DensePrecision,
    /// `None` = auto-decide from available VRAM whether to transcode NVFP4 MLP layers to Q3_0
    /// so all layers stay 100% VRAM-resident with 0 PCIe streaming.
    pub mlp_q3: Option<bool>,
}

impl GenericEngineConfig {
    pub fn new(model_dir: impl Into<PathBuf>) -> Self {
        Self {
            model_dir: model_dir.into(),
            dflash2_dir: None,
            max_seq: 16_384,
            prefill_chunk: 512,
            dense_precision: DensePrecision::Fp8,
            mlp_q3: None,
        }
    }
}

/// Generation timing and speculative decoding statistics.
#[derive(Debug, Clone, Default)]
pub struct GenericGenStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub prefill_tps: f64,
    pub decode_tps: f64,
    pub spec_steps: usize,
    pub spec_accepted_total: usize,
    pub spec_avg_accept: f64,
    pub draft_ms_total: f64,
    pub verify_ms_total: f64,
}

struct LayerKv {
    kc: DeviceBuf,
    ks: DeviceBuf,
    vc: DeviceBuf,
    vs: DeviceBuf,
    max_seq: usize,
    is_local: bool,
}

/// Unified Dense GQA Transformer Engine for any `ModelSpec`.
pub struct GenericDenseEngine<B: ComputeBackend> {
    backend: Arc<B>,
    pub spec: ModelSpec,
    pub weights: GenericDenseWeights<B>,
    pub drafter: Option<DFlash2Drafter<B>>,
    kv: Vec<LayerKv>,
    stream: Stream,
    pub max_seq: usize,
    chunk: usize,
    pub pos: usize,
    pub kv_vram_bytes: usize,
    // Reusable GPU scratch buffers
    h: DeviceBuf,
    xn: DeviceBuf,
    q: DeviceBuf,
    k: DeviceBuf,
    v: DeviceBuf,
    gate_attn: Option<DeviceBuf>,
    att: DeviceBuf,
    tmp: DeviceBuf,
    mlp_g: DeviceBuf,
    mlp_u: DeviceBuf,
    part_o: DeviceBuf,
    part_m: DeviceBuf,
    part_l: DeviceBuf,
    logits: DeviceBuf,
    argmax_out: DeviceBuf,
    argmax_scratch: DeviceBuf,
    taps: Option<Vec<DeviceBuf>>,
    pinned_emb: PinnedBuf,
    logits_host: Vec<f32>,
}

impl<B: ComputeBackend> GenericDenseEngine<B> {
    pub fn load(backend: Arc<B>, ecfg: GenericEngineConfig) -> Result<Self> {
        let spec = ModelSpec::from_model_dir(&ecfg.model_dir)?;
        let df_spec = match &ecfg.dflash2_dir {
            Some(dir) if dir.exists() => Some(DFlash2Spec::from_dir(dir)?),
            _ => None,
        };
        let block_size = df_spec.as_ref().map_or(1, |s| s.block_size);
        let chunk = ecfg.prefill_chunk.max(block_size).max(16);
        let max_seq = ecfg.max_seq.min(spec.max_position_embeddings);
        let stream = backend.create_stream(QueueKind::Compute)?;

        // Compute KV cache footprint before deciding weight quantization budget.
        let per_tok_kv = spec.num_key_value_heads * (2 * spec.head_dim + 8);
        let mut kv_bytes = 0usize;
        for a in &spec.layer_attn {
            let cap = match *a {
                AttnKind::Gqa { window, .. } if window > 0 => window + chunk + 32,
                _ => max_seq,
            };
            kv_bytes += cap * per_tok_kv;
        }

        let vram_budget_bytes: usize = if let Some((_used, avail)) = backend.resident_vram_info() {
            (avail as usize).saturating_sub(320 * 1024 * 1024)
        } else {
            let info = backend.device_info()?;
            info.total_vram_bytes.saturating_sub(1536 * 1024 * 1024)
        };

        // Estimate NVFP4 footprint to auto-enable Q3_0 MLP if needed to stay 100% VRAM-resident.
        let mlp_q3 = match ecfg.mlp_q3 {
            Some(v) => v,
            None => {
                if let Ok(v) = std::env::var("ARCFALL_MLP_Q3") {
                    v != "0"
                } else {
                    let est_nvfp4_bytes = spec.num_hidden_layers * (260 * 1024 * 1024)
                        + kv_bytes
                        + 900 * 1024 * 1024
                        + if df_spec.is_some() { 1300 * 1024 * 1024 } else { 0 };
                    est_nvfp4_bytes > vram_budget_bytes
                }
            }
        };

        let weights = GenericDenseWeights::load(
            backend.clone(),
            spec.clone(),
            &ecfg.model_dir,
            ecfg.dense_precision,
            mlp_q3,
            stream,
        )?;

        // Allocate FP8 KV cache for all layers
        let mut kv = Vec::with_capacity(spec.num_hidden_layers);
        let mut kv_vram_bytes = 0usize;
        for a in &spec.layer_attn {
            let (is_local, seq_cap) = match *a {
                AttnKind::Gqa { window, .. } if window > 0 => (true, window + chunk + 32),
                _ => (false, max_seq),
            };
            let kc_b = seq_cap * spec.num_key_value_heads * spec.head_dim;
            let ks_b = seq_cap * spec.num_key_value_heads * 4;
            let kc = backend.alloc_device(kc_b)?;
            let ks = backend.alloc_device(ks_b)?;
            let vc = backend.alloc_device(kc_b)?;
            let vs = backend.alloc_device(ks_b)?;
            kv_vram_bytes += 2 * (kc_b + ks_b);
            kv.push(LayerKv {
                kc,
                ks,
                vc,
                vs,
                max_seq: seq_cap,
                is_local,
            });
        }

        let d = spec.hidden_size;
        let qd = spec.q_dim();
        let kvd = spec.kv_dim();
        let max_ff = spec
            .layer_ffn
            .iter()
            .map(|f| match *f {
                arcfall_core::FfnKind::DenseSwiGlu { intermediate_size } => intermediate_size,
                arcfall_core::FfnKind::SparseMoe {
                    moe_intermediate_size,
                    ..
                } => moe_intermediate_size,
            })
            .max()
            .unwrap_or(d * 4);
        let has_any_gate = spec
            .layer_attn
            .iter()
            .any(|a| matches!(*a, AttnKind::Gqa { attn_gate: true, .. }));

        let a = |n: usize| backend.alloc_device(n * 4);
        let h = a(chunk * d)?;
        let xn = a(chunk * d)?;
        let q = a(chunk * qd)?;
        let k = a(chunk * kvd)?;
        let v = a(chunk * kvd)?;
        let gate_attn = if has_any_gate {
            Some(a(chunk * qd)?)
        } else {
            None
        };
        let att = a(chunk * qd)?;
        let tmp = a(chunk * d)?;
        let mlp_g = a(chunk * max_ff)?;
        let mlp_u = a(chunk * max_ff)?;
        let part_o = a(block_size.max(16) * spec.num_attention_heads * MAX_ATTN_SPLITS * spec.head_dim)?;
        let part_m = a(block_size.max(16) * spec.num_attention_heads * MAX_ATTN_SPLITS)?;
        let part_l = a(block_size.max(16) * spec.num_attention_heads * MAX_ATTN_SPLITS)?;
        let logits_rows = block_size.max(1);
        let logits = a(logits_rows * spec.vocab_size)?;
        let argmax_out = backend.alloc_device(logits_rows * 4)?;
        let argmax_scratch = backend.alloc_device(logits_rows * 64 * 8)?;
        let pinned_emb = backend.alloc_pinned(chunk * d * 4)?;

        let (drafter, taps) = match (ecfg.dflash2_dir.as_deref(), df_spec) {
            (Some(dir), Some(ds)) => {
                let n_taps = ds.target_layer_ids.len();
                let df = DFlash2Drafter::load_with_spec(
                    backend.clone(),
                    dir,
                    ds,
                    spec.vocab_size,
                    chunk,
                    1,
                    |ids, out| weights.lookup_embeddings(ids, out, false),
                    stream,
                )?;
                let mut tap_bufs = Vec::with_capacity(n_taps);
                for _ in 0..n_taps {
                    tap_bufs.push(a(chunk * d)?);
                }
                (Some(df), Some(tap_bufs))
            }
            _ => (None, None),
        };

        Ok(Self {
            backend,
            spec,
            weights,
            drafter,
            kv,
            stream,
            max_seq,
            chunk,
            pos: 0,
            kv_vram_bytes,
            h,
            xn,
            q,
            k,
            v,
            gate_attn,
            att,
            tmp,
            mlp_g,
            mlp_u,
            part_o,
            part_m,
            part_l,
            logits,
            argmax_out,
            argmax_scratch,
            taps,
            pinned_emb,
            logits_host: Vec::new(),
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }

    fn apply_norm(
        &self,
        kind: NormKind,
        dst: DeviceBuf,
        src: DeviceBuf,
        w: Option<DeviceBuf>,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        let b = &*self.backend;
        match kind {
            NormKind::Rms { eps } => {
                let weight = w.ok_or_else(|| ArcFallError::InvalidModel("missing Rms norm weight".into()))?;
                b.rms_norm(dst, src, weight, rows, dim, eps, self.stream)
            }
            NormKind::CenteredRms { eps } => {
                let weight = w.ok_or_else(|| {
                    ArcFallError::InvalidModel("missing CenteredRms norm weight".into())
                })?;
                b.qwen4_rmsnorm_1plus(dst, src, weight, rows, 1, dim, false, eps, self.stream)
            }
            NormKind::WeightlessRms { eps } => {
                if dst != src {
                    b.vec_copy(dst, src, rows * dim, self.stream)?;
                }
                b.value_norm_no_gamma(dst, rows, dim, eps, self.stream)
            }
        }
    }

    fn forward_chunk(
        &mut self,
        token_ids: &[u32],
        pos0: usize,
        compute_all_logits: bool,
    ) -> Result<()> {
        let rows = token_ids.len();
        debug_assert!(rows > 0 && rows <= self.chunk);
        let b = &*self.backend;
        let d = self.spec.hidden_size;
        let qd = self.spec.q_dim();
        let hd = self.spec.head_dim;
        let hq = self.spec.num_attention_heads;
        let hk = self.spec.num_key_value_heads;
        let inv_sqrt_d = 1.0 / (hd as f32).sqrt();
        let block_size = self.drafter.as_ref().map_or(1, |df| df.spec.block_size);

        let (post_attn_norm_kind, post_ffn_norm_kind) = match self.spec.residual {
            ResidualKind::Standard {
                post_attn_norm,
                post_ffn_norm,
            } => (post_attn_norm, post_ffn_norm),
            ResidualKind::HyperConnection { .. } => {
                return Err(ArcFallError::Unsupported(
                    "HyperConnection residual uses Qwen4Engine".into(),
                ));
            }
        };

        // 1. CPU embedding lookup (+ optional embed_norm) -> single H2D DMA upfront
        unsafe {
            let dst = b.pinned_as_mut_slice(self.pinned_emb)?;
            let f32_sl = std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut f32, rows * d);
            self.weights.lookup_embeddings(token_ids, f32_sl, true);
        }
        b.memcpy_h2d_async(self.h, 0, self.pinned_emb, 0, rows * d * 4, self.stream)?;

        // 2. Transformer layers (0 CPU-sync -> captures cleanly into single HIP Graph!)
        for l in 0..self.spec.num_hidden_layers {
            let ly = &self.weights.layers[l];
            self.apply_norm(
                self.spec.pre_attn_norm,
                self.xn,
                self.h,
                Some(ly.input_ln),
                rows,
                d,
            )?;

            let AttnKind::Gqa {
                window,
                rope,
                qk_norm,
                ..
            } = self.spec.layer_attn[l]
            else {
                return Err(ArcFallError::Unsupported(format!(
                    "layer {l}: non-GQA attention not supported in GenericDenseEngine"
                )));
            };

            // Q, K, V [, Gate] batched via Qwen4's `matmul_multi_rows`
            let mut qkv_items: Vec<(&LinearWeight, DeviceBuf, DeviceBuf)> = Vec::with_capacity(4);
            qkv_items.push((&ly.q_proj, self.xn, self.q));
            qkv_items.push((&ly.k_proj, self.xn, self.k));
            qkv_items.push((&ly.v_proj, self.xn, self.v));
            if let (Some(ref gp), Some(gbuf)) = (&ly.gate_proj, self.gate_attn) {
                qkv_items.push((gp, self.xn, gbuf));
            }
            matmul_multi_rows(b, &qkv_items, rows, self.stream)?;

            // QK-Norm + RoPE / NoPE
            match (qk_norm, rope.is_enabled()) {
                (Some(qn), true) => {
                    let (qw, kw) = match qn.kind {
                        NormKind::WeightlessRms { .. } => (
                            self.weights.qk_qw_const.unwrap(),
                            self.weights.qk_kw_const.unwrap(),
                        ),
                        NormKind::Rms { .. } | NormKind::CenteredRms { .. } => {
                            (ly.q_norm.unwrap(), ly.k_norm.unwrap())
                        }
                    };
                    b.dspark_qk_norm_rope(
                        self.q,
                        self.k,
                        qw,
                        kw,
                        hq,
                        hk,
                        rows,
                        pos0,
                        rope.theta,
                        qn.kind.eps(),
                        self.stream,
                    )?;
                }
                (Some(qn), false) => match qn.kind {
                    NormKind::WeightlessRms { eps } => {
                        b.value_norm_no_gamma(self.q, rows * hq, hd, eps, self.stream)?;
                        if (qn.q_scale - 1.0).abs() > 1e-6 {
                            b.vec_scale(self.q, qn.q_scale, rows * qd, self.stream)?;
                        }
                        b.value_norm_no_gamma(self.k, rows * hk, hd, eps, self.stream)?;
                    }
                    other => {
                        self.apply_norm(other, self.q, self.q, ly.q_norm, rows * hq, hd)?;
                        self.apply_norm(other, self.k, self.k, ly.k_norm, rows * hk, hd)?;
                    }
                },
                (None, true) => {
                    return Err(ArcFallError::Unsupported(
                        "plain RoPE without QK-norm is not yet wired in GenericDenseEngine".into(),
                    ));
                }
                (None, false) => {}
            }

            // FP8 KV store + FlashAttention prefill/decode split
            let lkv = &self.kv[l];
            b.kv_store_fp8_rows(
                lkv.kc,
                lkv.ks,
                lkv.vc,
                lkv.vs,
                self.k,
                self.v,
                hk,
                lkv.max_seq,
                hd,
                pos0,
                rows,
                lkv.is_local,
                None,
                false,
                self.stream,
            )?;

            let pp = PrefillAttnParams {
                page_table: None,
                n_q_heads: hq,
                n_kv_heads: hk,
                max_seq: lkv.max_seq,
                window,
                pos0,
                rows,
                rel_extent: 0,
                inv_sqrt_d,
                v_q4: false,
                v_tiles: None,
                decode_rows: rows <= block_size.max(16),
                rel_factors: None,
                d_rel: 0,
            };
            b.attn_prefill_fp8_split(
                self.att,
                self.part_o,
                self.part_m,
                self.part_l,
                self.q,
                lkv.kc,
                lkv.ks,
                lkv.vc,
                lkv.vs,
                None,
                None,
                pp,
                self.stream,
            )?;

            if let Some(gbuf) = self.gate_attn {
                if ly.gate_proj.is_some() {
                    b.gate_attn_sigmoid_mul(self.att, self.att, gbuf, rows * qd, self.stream)?;
                }
            }
            ly.o_proj.matmul_rows(b, self.tmp, self.att, rows, self.stream)?;

            if let Some(p_kind) = post_attn_norm_kind {
                self.apply_norm(p_kind, self.xn, self.tmp, ly.post_attn_ln, rows, d)?;
                b.vec_add(self.h, self.h, self.xn, rows * d, self.stream)?;
            } else {
                b.vec_add(self.h, self.h, self.tmp, rows * d, self.stream)?;
            }

            // Pre-FFN norm + SwiGLU MLP (batched gate+up via `matmul_multi_rows`, fused down via `matmul_swiglu_rows`)
            self.apply_norm(
                self.spec.pre_ffn_norm,
                self.xn,
                self.h,
                Some(ly.pre_ffn_ln),
                rows,
                d,
            )?;
            matmul_multi_rows(
                b,
                &[
                    (&ly.mlp_gate, self.xn, self.mlp_g),
                    (&ly.mlp_up, self.xn, self.mlp_u),
                ],
                rows,
                self.stream,
            )?;
            ly.mlp_down
                .matmul_swiglu_rows(b, self.tmp, self.mlp_g, self.mlp_u, rows, self.stream)?;

            if let Some(p_kind) = post_ffn_norm_kind {
                self.apply_norm(p_kind, self.xn, self.tmp, ly.post_ffn_ln, rows, d)?;
                b.vec_add(self.h, self.h, self.xn, rows * d, self.stream)?;
            } else {
                b.vec_add(self.h, self.h, self.tmp, rows * d, self.stream)?;
            }

            // Capture DFlash2 target taps if drafter is active
            if let (Some(df), Some(taps)) = (&self.drafter, &self.taps) {
                if let Some(ti) = df.spec.target_layer_ids.iter().position(|&id| id == l) {
                    b.vec_copy(taps[ti], self.h, rows * d, self.stream)?;
                }
            }
        }

        // 3. Final norm + lm_head (with fused output_multiplier + optional softcap)
        let (logit_rows, h_src) = if compute_all_logits {
            (rows, self.h)
        } else {
            (1, self.h.slice((rows - 1) * d * 4, d * 4))
        };
        self.apply_norm(
            self.spec.final_norm,
            self.xn,
            h_src,
            Some(self.weights.final_norm),
            logit_rows,
            d,
        )?;
        self.weights.lm_head.matmul_scaled_rows(
            b,
            self.logits,
            self.xn,
            self.spec.head.output_multiplier,
            logit_rows,
            self.stream,
        )?;
        if self.spec.head.final_logit_softcap > 0.0 {
            b.final_logit_softcap(
                self.logits,
                logit_rows * self.spec.vocab_size,
                self.spec.head.final_logit_softcap,
                self.stream,
            )?;
        }
        Ok(())
    }

    fn sample_rows(
        &mut self,
        rows: usize,
        temperature: f32,
        top_p: f32,
        top_k: usize,
        rng_state: &mut u64,
    ) -> Result<Vec<u32>> {
        let b = &*self.backend;
        if temperature <= 1e-5 {
            b.argmax_rows_fast(
                self.argmax_out,
                self.argmax_scratch,
                self.logits,
                rows,
                self.spec.vocab_size,
                self.stream,
            )?;
            let mut raw = vec![0u8; rows * 4];
            b.memcpy_d2h_sync(&mut raw, self.argmax_out, 0, self.stream)?;
            return Ok(raw
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect());
        }
        let n_elems = rows * self.spec.vocab_size;
        self.logits_host.resize(n_elems, 0.0);
        let dst_bytes = unsafe {
            std::slice::from_raw_parts_mut(self.logits_host.as_mut_ptr() as *mut u8, n_elems * 4)
        };
        b.memcpy_d2h_sync(dst_bytes, self.logits, 0, self.stream)?;
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            let row = &self.logits_host[r * self.spec.vocab_size..(r + 1) * self.spec.vocab_size];
            out.push(sample_from_logits(row, temperature, top_p, top_k, rng_state));
        }
        Ok(out)
    }

    /// Runs chunked prefill + autoregressive (or DFlash2 speculative) generation.
    #[allow(clippy::too_many_arguments)]
    pub fn generate<F>(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        top_k: usize,
        seed: u64,
        stop_tokens: &[u32],
        mut on_token: F,
    ) -> Result<(Vec<u32>, GenericGenStats)>
    where
        F: FnMut(u32),
    {
        self.reset();
        let mut stats = GenericGenStats {
            prompt_tokens: prompt_ids.len(),
            ..Default::default()
        };
        if prompt_ids.is_empty() || max_new_tokens == 0 {
            return Ok((Vec::new(), stats));
        }

        let mut rng_state = seed.max(1);

        // 1. Chunked Prefill
        let t_prefill = Instant::now();
        let df_commit_start = self
            .drafter
            .as_ref()
            .map_or(usize::MAX, |df| prompt_ids.len().saturating_sub(df.spec.sliding_window));
        let mut off = 0usize;
        while off < prompt_ids.len() {
            let take = (prompt_ids.len() - off).min(self.chunk);
            let is_last = off + take == prompt_ids.len();
            self.forward_chunk(&prompt_ids[off..off + take], off, false)?;
            if off + take > df_commit_start {
                if let (Some(df), Some(taps)) = (&mut self.drafter, &self.taps) {
                    df.commit_context_slice(0, taps, off, take, self.stream)?;
                }
            }
            if is_last {
                self.backend.sync_stream(self.stream)?;
            }
            off += take;
        }
        self.pos = prompt_ids.len();
        let first_tok = self.sample_rows(1, temperature, top_p, top_k, &mut rng_state)?[0];
        stats.prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        stats.prefill_tps = (prompt_ids.len() as f64) / (stats.prefill_ms / 1000.0).max(1e-6);

        let mut generated = Vec::with_capacity(max_new_tokens);
        generated.push(first_tok);
        on_token(first_tok);
        if stop_tokens.contains(&first_tok) || generated.len() >= max_new_tokens {
            stats.generated_tokens = generated.len();
            return Ok((generated, stats));
        }

        // 2. Decode loop (DFlash2 speculative when drafter loaded & greedy, else 1-tok decode)
        let t_decode = Instant::now();
        let mut cur_tok = first_tok;
        let blk = self.drafter.as_ref().map_or(1, |df| df.spec.block_size);

        while generated.len() < max_new_tokens && self.pos + blk < self.max_seq {
            if self.drafter.is_some() && temperature <= 1e-5 {
                let remaining = max_new_tokens - generated.len();
                let n_draft = (blk - 1).min(remaining);
                if n_draft >= 1 {
                    let td = Instant::now();
                    let draft = self.drafter.as_mut().unwrap().draft_tokens_generic(
                        0,
                        &self.weights.lm_head,
                        |ids, out| self.weights.lookup_embeddings(ids, out, false),
                        cur_tok,
                        self.pos,
                        n_draft,
                        self.stream,
                    )?;
                    stats.draft_ms_total += td.elapsed().as_secs_f64() * 1000.0;

                    let mut block_ids = Vec::with_capacity(1 + draft.len());
                    block_ids.push(cur_tok);
                    block_ids.extend_from_slice(&draft);

                    let tv = Instant::now();
                    self.forward_chunk(&block_ids, self.pos, true)?;
                    let verified = self.sample_rows(block_ids.len(), 0.0, 1.0, 0, &mut rng_state)?;
                    stats.verify_ms_total += tv.elapsed().as_secs_f64() * 1000.0;

                    let mut accepted = 0usize;
                    while accepted < draft.len() && verified[accepted] == draft[accepted] {
                        accepted += 1;
                    }
                    let bonus = verified[accepted];
                    let commit_n = accepted + 1;

                    if let (Some(df), Some(taps)) = (&mut self.drafter, &self.taps) {
                        df.commit_context_slice(0, taps, self.pos, commit_n, self.stream)?;
                    }
                    self.pos += commit_n;
                    stats.spec_steps += 1;
                    stats.spec_accepted_total += commit_n;

                    let mut hit_stop = false;
                    for &tok in &draft[..accepted] {
                        generated.push(tok);
                        on_token(tok);
                        if stop_tokens.contains(&tok) || generated.len() >= max_new_tokens {
                            hit_stop = true;
                            break;
                        }
                    }
                    if !hit_stop && generated.len() < max_new_tokens {
                        generated.push(bonus);
                        on_token(bonus);
                        cur_tok = bonus;
                        if stop_tokens.contains(&bonus) {
                            hit_stop = true;
                        }
                    }
                    if hit_stop {
                        break;
                    }
                    continue;
                }
            }

            self.forward_chunk(&[cur_tok], self.pos, false)?;
            let next_tok = self.sample_rows(1, temperature, top_p, top_k, &mut rng_state)?[0];
            self.pos += 1;
            generated.push(next_tok);
            on_token(next_tok);
            cur_tok = next_tok;
            if stop_tokens.contains(&next_tok) {
                break;
            }
        }

        stats.decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        stats.generated_tokens = generated.len();
        let decode_toks = generated.len().saturating_sub(1);
        stats.decode_tps = (decode_toks as f64) / (stats.decode_ms / 1000.0).max(1e-6);
        if stats.spec_steps > 0 {
            stats.spec_avg_accept =
                (stats.spec_accepted_total as f64) / (stats.spec_steps as f64);
        }
        Ok((generated, stats))
    }
}

impl<B: ComputeBackend> Drop for GenericDenseEngine<B> {
    fn drop(&mut self) {
        let b = &*self.backend;
        for lkv in &self.kv {
            let _ = b.free_device(lkv.kc);
            let _ = b.free_device(lkv.ks);
            let _ = b.free_device(lkv.vc);
            let _ = b.free_device(lkv.vs);
        }
        let bufs = [
            self.h,
            self.xn,
            self.q,
            self.k,
            self.v,
            self.att,
            self.tmp,
            self.mlp_g,
            self.mlp_u,
            self.part_o,
            self.part_m,
            self.part_l,
            self.logits,
            self.argmax_out,
            self.argmax_scratch,
        ];
        for buf in bufs {
            let _ = b.free_device(buf);
        }
        if let Some(g) = self.gate_attn {
            let _ = b.free_device(g);
        }
        if let Some(ref taps) = self.taps {
            for &t in taps {
                let _ = b.free_device(t);
            }
        }
        let _ = b.free_pinned(self.pinned_emb);
        let _ = b.destroy_stream(self.stream);
    }
}
