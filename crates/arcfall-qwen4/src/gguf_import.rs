//! Direct GGUF -> ArcFall converter (`arcfall import-gguf <gguf-path> <out-dir>`).
//!
//! Converts any Qwen4-35B-A3B GGUF (single file or multi-shard directory, e.g.
//! `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_XL`) directly into a ready-to-serve ArcFall model directory:
//! 1. `model.safetensors` (~4.8 GiB): all 40 layers' dense weights + `embed_tokens` + `lm_head` +
//!    native `blk.40` MTP drafter weights (in standard HuggingFace Qwen4 tensor naming & layout,
//!    reversing llama.cpp's GDN v-head permutation, `1+w` norm shift, and `-exp(A_log)` transform).
//! 2. `experts_nvfp4.stide` (~16.91 GiB): streams all 40 x 256 routed MoE experts directly from
//!    GGUF (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/etc.) -> multi-threaded dequant -> NVFP4 quantization ->
//!    4 KB-aligned `STIDE001` slabs with zero intermediate BF16 dump.
//! 3. `ple_ngram.bin` (~19.1 GiB): streams `per_layer_token_embd.weight` (`IQ4_NL`/etc.) straight
//!    into an FP8 E4M3FN NVMe table with exact two-pass per-tensor dynamic range scaling.
//! 4. Copies `config.json` & tokenizer files from `--base-dir` (or auto-detected local Qwen4 dir).

use crate::config::{Qwen4Config, Qwen4LayerKind};
use crate::ple::{PleNgramMeta, PleRowFormat};
use arcfall_core::{ArcFallError, Result};
use arcfall_io::gguf::{dequantize_slice, GgufSet};
use arcfall_io::quant::{decode_fp8_e4m3fn, f32_to_bf16, f32_to_fp8_e4m3fn, FP8_E4M3FN_MAX};
use arcfall_io::stide_pack::{ExpertSlabHeader, ExpertSlabLayout, STIDE_MAGIC};
use arcfall_io::win_direct_io::{align_up, SECTOR_ALIGN};
use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Summary returned by `import_qwen4_gguf`.
#[derive(Debug, Clone)]
pub struct Qwen4GgufImportStats {
    pub dense_tensors: usize,
    pub safetensors_bytes: u64,
    pub experts_packed: usize,
    pub stide_bytes: u64,
    pub ple_rows: u64,
    pub ple_bytes: u64,
    pub has_mtp: bool,
    pub elapsed_secs: f64,
}

/// Maps HF GDN v-head index `h` (`0..32`, ordered `(k_head, sub)`) -> GGUF index `g` (`(sub, k_head)`).
#[inline(always)]
fn hf_vhead_to_gguf(h: usize, num_k_heads: usize, num_v_heads: usize) -> usize {
    let ratio = num_v_heads / num_k_heads; // 2
    let k = h / ratio;
    let sub = h % ratio;
    sub * num_k_heads + k
}

/// Quantizes an `f32` `[rows, cols]` (`cols % 16 == 0`) matrix into NVFP4 packed weights
/// (`[rows, cols/2]`), FP8 E4M3FN 16-elem block scales (`[rows, cols/16]`), and tensor `outer_scale`.
fn quantize_f32_to_nvfp4(vals: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>, f32) {
    debug_assert_eq!(vals.len(), rows * cols);
    debug_assert_eq!(cols % 16, 0);

    let mut tensor_amax = 0.0f32;
    for &v in vals {
        let a = v.abs();
        if a > tensor_amax {
            tensor_amax = a;
        }
    }
    let outer_scale = if tensor_amax > 0.0 {
        (tensor_amax / (6.0 * 448.0)).max(1e-30)
    } else {
        1.0
    };
    let inv_outer_6 = 1.0 / (6.0 * outer_scale);

    let blocks_per_row = cols / 16;
    let mut w_out = vec![0u8; rows * (cols / 2)];
    let mut s_out = vec![0u8; rows * blocks_per_row];

    #[inline(always)]
    fn quant_e2m1(v: f32) -> u8 {
        let sign = if v < 0.0 { 8u8 } else { 0u8 };
        let a = v.abs();
        let mag = if a < 0.25 {
            0u8
        } else if a < 0.75 {
            1u8
        } else if a < 1.25 {
            2u8
        } else if a < 1.75 {
            3u8
        } else if a < 2.50 {
            4u8
        } else if a < 3.50 {
            5u8
        } else if a < 5.00 {
            6u8
        } else {
            7u8
        };
        sign | mag
    }

    for r in 0..rows {
        let row_v = &vals[r * cols..(r + 1) * cols];
        let row_w = &mut w_out[r * (cols / 2)..(r + 1) * (cols / 2)];
        let row_s = &mut s_out[r * blocks_per_row..(r + 1) * blocks_per_row];
        for b in 0..blocks_per_row {
            let base = b * 16;
            let mut blk_amax = 0.0f32;
            for j in 0..16 {
                let a = row_v[base + j].abs();
                if a > blk_amax {
                    blk_amax = a;
                }
            }
            let s_u8 = f32_to_fp8_e4m3fn(blk_amax * inv_outer_6);
            row_s[b] = s_u8;
            let eff_s = decode_fp8_e4m3fn(s_u8) * outer_scale;
            let inv_s = if eff_s > 0.0 { 1.0 / eff_s } else { 0.0 };
            for k in 0..8 {
                let lo = quant_e2m1(row_v[base + 2 * k] * inv_s);
                let hi = quant_e2m1(row_v[base + 2 * k + 1] * inv_s);
                row_w[b * 8 + k] = lo | (hi << 4);
            }
        }
    }
    (w_out, s_out, outer_scale)
}

#[inline]
fn f32_slice_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    out
}

#[inline]
fn f32_slice_to_f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Planned entry in `model.safetensors`.
struct StEntry {
    name: String,
    dtype: &'static str, // "BF16" or "F32"
    shape: Vec<usize>,
    byte_len: usize,
    source: StSource,
}

enum StSource {
    /// Direct 1:1 tensor copy/dequant from GGUF.
    Direct {
        gguf_name: String,
        sub_one: bool,
    },
    /// Row slice `[row_start..row_start + row_count]` of a 2D GGUF tensor.
    RowSlice {
        gguf_name: String,
        row_start: usize,
        row_count: usize,
        cols: usize,
    },
    /// Column slice `[col_start..col_start + col_count]` of a 2D GGUF tensor `[rows, total_cols]`.
    ColSlice {
        gguf_name: String,
        rows: usize,
        total_cols: usize,
        col_start: usize,
        col_count: usize,
    },
    /// Row concatenation of two 2D GGUF tensors (e.g. `indexer.q_proj` + `indexer.k_proj`).
    RowConcat {
        gguf_a: String,
        gguf_b: String,
    },
    /// GDN `in_proj_qkv`: rows `0..4096` (QK) + rows `4096..8192` (V, v-head unpermuted).
    GdnQkv {
        gguf_name: String,
        num_k_heads: usize,
        num_v_heads: usize,
        head_v_dim: usize,
        cols: usize,
    },
    /// GDN `in_proj_z`: rows `8192..12288` of `attn_qkv_gate`, v-head unpermuted.
    GdnZ {
        gguf_name: String,
        row_start: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        head_v_dim: usize,
        cols: usize,
    },
    /// GDN `in_proj_b` / `in_proj_a`: 32 rows from `ssm_beta_alpha`, v-head unpermuted.
    GdnBetaAlpha {
        gguf_name: String,
        row_start: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        cols: usize,
    },
    /// GDN `conv1d.weight`: rows `0..4096` unchanged, rows `4096..8192` v-head unpermuted.
    GdnConv1d {
        gguf_name: String,
        num_k_heads: usize,
        num_v_heads: usize,
        head_v_dim: usize,
    },
    /// GDN `A_log`: 32 elements from `ssm_a`, v-head unpermuted and `ln(-x)`.
    GdnALog {
        gguf_name: String,
        num_k_heads: usize,
        num_v_heads: usize,
    },
    /// GDN `dt_bias`: 32 elements from `ssm_dt.bias`, v-head unpermuted.
    GdnDtBias {
        gguf_name: String,
        num_k_heads: usize,
        num_v_heads: usize,
    },
    /// GDN `out_proj`: `[2048, 4096]`, columns unpermuted across 32 v-heads x 128.
    GdnOutProj {
        gguf_name: String,
        num_k_heads: usize,
        num_v_heads: usize,
        head_v_dim: usize,
    },
    /// MTP `gate_up_proj [256, 2*inter, H]` interleaved per expert from `blk.40.ffn_gate_exps` + `ffn_up_exps`.
    MtpGateUpExps {
        gate_name: String,
        up_name: String,
        n_exp: usize,
        inter: usize,
        h: usize,
    },
}

fn find_base_config_dir(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        if p.join("config.json").exists() {
            return Some(p.to_path_buf());
        }
    }
    let mut candidates = vec![
        PathBuf::from("models/Qwen4-35B-A3B-NVFP4"),
        PathBuf::from("../models/Qwen4-35B-A3B-NVFP4"),
        PathBuf::from("../SmallTide/models/Qwen4-35B-A3B-NVFP4"),
        PathBuf::from("SmallTide/models/Qwen4-35B-A3B-NVFP4"),
    ];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for ancestor in dir.ancestors().take(4) {
                candidates.push(ancestor.join("models/Qwen4-35B-A3B-NVFP4"));
                candidates.push(ancestor.join("SmallTide/models/Qwen4-35B-A3B-NVFP4"));
            }
        }
    }
    candidates.into_iter().find(|p| p.join("config.json").exists())
}

fn copy_metadata_files(base_dir: &Path, out_dir: &Path) -> Result<()> {
    for fname in [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "chat_template.jinja",
    ] {
        let src = base_dir.join(fname);
        if src.exists() {
            std::fs::copy(&src, out_dir.join(fname))?;
        }
    }
    let compat_src = base_dir.join("tokenizer-compat").join("tokenizer.json");
    if compat_src.exists() && !out_dir.join("tokenizer.json").exists() {
        let compat_dst_dir = out_dir.join("tokenizer-compat");
        std::fs::create_dir_all(&compat_dst_dir)?;
        std::fs::copy(&compat_src, compat_dst_dir.join("tokenizer.json"))?;
    }
    Ok(())
}

/// Converts a Qwen4-35B-A3B GGUF (file or directory) into a full ArcFall model directory.
pub fn import_qwen4_gguf(
    gguf_path: &Path,
    out_dir: &Path,
    base_dir: Option<&Path>,
    force: bool,
) -> Result<Qwen4GgufImportStats> {
    let t0 = Instant::now();
    std::fs::create_dir_all(out_dir)?;

    // 1. Ensure config.json & tokenizer files are present in out_dir.
    if !out_dir.join("config.json").exists() {
        let src_cfg_dir = find_base_config_dir(base_dir).ok_or_else(|| {
            ArcFallError::InvalidModel(
                "could not locate Qwen4 config.json & tokenizer.json; pass --base-dir <hf-qwen4-dir>".into(),
            )
        })?;
        eprintln!(
            "[gguf-import] Copying config & tokenizer from {}",
            src_cfg_dir.display()
        );
        copy_metadata_files(&src_cfg_dir, out_dir)?;
    }

    let cfg = Qwen4Config::from_model_dir(out_dir)?;
    eprintln!("[gguf-import] Opening GGUF archive at {}...", gguf_path.display());
    let gguf = GgufSet::open(gguf_path)?;
    eprintln!(
        "[gguf-import] Loaded {} shard(s), {} tensors (arch={})",
        gguf.shard_paths.len(),
        gguf.tensors.len(),
        gguf.kv_str("general.architecture").unwrap_or("unknown")
    );

    let has_mtp = gguf.has_tensor("blk.40.nextn.eh_proj.weight");

    // 2. Write dense + MTP `model.safetensors`.
    let st_path = out_dir.join("model.safetensors");
    let (dense_tensors, safetensors_bytes) = if force || !st_path.exists() {
        write_dense_safetensors(&cfg, &gguf, has_mtp, &st_path)?
    } else {
        let len = std::fs::metadata(&st_path)?.len();
        eprintln!(
            "[gguf-import] Skipping existing {} ({:.2} GiB)",
            st_path.display(),
            len as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        (0, len)
    };

    // 3. Stream routed experts -> `experts_nvfp4.stide`.
    let stide_path = out_dir.join("experts_nvfp4.stide");
    let total_experts = cfg.total_experts();
    let stide_bytes = if force || !stide_path.exists() {
        pack_gguf_experts_nvfp4(&cfg, &gguf, &stide_path)?
    } else {
        let len = std::fs::metadata(&stide_path)?.len();
        eprintln!(
            "[gguf-import] Skipping existing {} ({:.2} GiB)",
            stide_path.display(),
            len as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        len
    };

    // 4. Stream PLE n-gram table -> `ple_ngram.bin`.
    let ple_path = out_dir.join("ple_ngram.bin");
    let (ple_rows, ple_bytes) = if gguf.has_tensor("per_layer_token_embd.weight") {
        if force || !ple_path.exists() {
            pack_gguf_ple_bin(&cfg, &gguf, &ple_path)?
        } else {
            let len = std::fs::metadata(&ple_path)?.len();
            let store = crate::ple::PleNgramStore::open(&ple_path, 1)?;
            eprintln!(
                "[gguf-import] Skipping existing {} ({} rows, {:.2} GiB)",
                ple_path.display(),
                store.meta.num_rows,
                len as f64 / (1024.0 * 1024.0 * 1024.0)
            );
            (store.meta.num_rows, len)
        }
    } else {
        eprintln!("[gguf-import] Warning: per_layer_token_embd.weight not found in GGUF; skipping ple_ngram.bin");
        (0, 0)
    };

    Ok(Qwen4GgufImportStats {
        dense_tensors,
        safetensors_bytes,
        experts_packed: total_experts,
        stide_bytes,
        ple_rows,
        ple_bytes,
        has_mtp,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

fn push_hc(
    entries: &mut Vec<StEntry>,
    hf_pfx: &str,
    gguf_norm: String,
    gguf_down_inject: Option<String>,
    gguf_down_only: Option<String>,
    gguf_up: String,
    hc_h: usize,
    hc_lr: usize,
    hc_cnt: usize,
) {
    entries.push(StEntry {
        name: format!("{hf_pfx}.hc_norm.weight"),
        dtype: "F32",
        shape: vec![hc_h],
        byte_len: hc_h * 4,
        source: StSource::Direct {
            gguf_name: gguf_norm,
            sub_one: true,
        },
    });
    if let Some(di) = gguf_down_inject {
        entries.push(StEntry {
            name: format!("{hf_pfx}.input_mix_weight_down.weight"),
            dtype: "BF16",
            shape: vec![hc_lr, hc_h],
            byte_len: hc_lr * hc_h * 2,
            source: StSource::RowSlice {
                gguf_name: di.clone(),
                row_start: 0,
                row_count: hc_lr,
                cols: hc_h,
            },
        });
        entries.push(StEntry {
            name: format!("{hf_pfx}.block_inject_weight.weight"),
            dtype: "BF16",
            shape: vec![hc_cnt, hc_h],
            byte_len: hc_cnt * hc_h * 2,
            source: StSource::RowSlice {
                gguf_name: di,
                row_start: hc_lr,
                row_count: hc_cnt,
                cols: hc_h,
            },
        });
    } else if let Some(d_only) = gguf_down_only {
        entries.push(StEntry {
            name: format!("{hf_pfx}.input_mix_weight_down.weight"),
            dtype: "BF16",
            shape: vec![hc_lr, hc_h],
            byte_len: hc_lr * hc_h * 2,
            source: StSource::Direct {
                gguf_name: d_only,
                sub_one: false,
            },
        });
    }
    entries.push(StEntry {
        name: format!("{hf_pfx}.input_mix_weight_up.weight"),
        dtype: "BF16",
        shape: vec![hc_h, hc_lr],
        byte_len: hc_h * hc_lr * 2,
        source: StSource::Direct {
            gguf_name: gguf_up,
            sub_one: false,
        },
    });
}

fn push_qsa(entries: &mut Vec<StEntry>, hf_ap: &str, blk: usize, cfg: &Qwen4Config) {
    let h = cfg.hidden_size;
    let q_out = cfg.num_attention_heads * cfg.head_dim * 2; // 8192
    let kv_out = cfg.num_key_value_heads * cfg.head_dim; // 512
    let o_in = cfg.num_attention_heads * cfg.head_dim; // 4096
    let idx_q = cfg.indexer_n_heads * cfg.indexer_head_dim; // 512
    let idx_k = cfg.indexer_kv_heads * cfg.indexer_head_dim; // 128

    entries.push(StEntry {
        name: format!("{hf_ap}.q_proj.weight"),
        dtype: "BF16",
        shape: vec![q_out, h],
        byte_len: q_out * h * 2,
        source: StSource::Direct {
            gguf_name: format!("blk.{blk}.attn_q.weight"),
            sub_one: false,
        },
    });
    entries.push(StEntry {
        name: format!("{hf_ap}.k_proj.weight"),
        dtype: "BF16",
        shape: vec![kv_out, h],
        byte_len: kv_out * h * 2,
        source: StSource::Direct {
            gguf_name: format!("blk.{blk}.attn_k.weight"),
            sub_one: false,
        },
    });
    entries.push(StEntry {
        name: format!("{hf_ap}.v_proj.weight"),
        dtype: "BF16",
        shape: vec![kv_out, h],
        byte_len: kv_out * h * 2,
        source: StSource::Direct {
            gguf_name: format!("blk.{blk}.attn_v.weight"),
            sub_one: false,
        },
    });
    entries.push(StEntry {
        name: format!("{hf_ap}.o_proj.weight"),
        dtype: "BF16",
        shape: vec![h, o_in],
        byte_len: h * o_in * 2,
        source: StSource::Direct {
            gguf_name: format!("blk.{blk}.attn_output.weight"),
            sub_one: false,
        },
    });
    entries.push(StEntry {
        name: format!("{hf_ap}.q_norm.weight"),
        dtype: "F32",
        shape: vec![cfg.head_dim],
        byte_len: cfg.head_dim * 4,
        source: StSource::Direct {
            gguf_name: format!("blk.{blk}.attn_q_norm.weight"),
            sub_one: true,
        },
    });
    entries.push(StEntry {
        name: format!("{hf_ap}.k_norm.weight"),
        dtype: "F32",
        shape: vec![cfg.head_dim],
        byte_len: cfg.head_dim * 4,
        source: StSource::Direct {
            gguf_name: format!("blk.{blk}.attn_k_norm.weight"),
            sub_one: true,
        },
    });
    entries.push(StEntry {
        name: format!("{hf_ap}.indexer.index_qk_proj.weight"),
        dtype: "BF16",
        shape: vec![idx_q + idx_k, h],
        byte_len: (idx_q + idx_k) * h * 2,
        source: StSource::RowConcat {
            gguf_a: format!("blk.{blk}.indexer.q_proj.weight"),
            gguf_b: format!("blk.{blk}.indexer.k_proj.weight"),
        },
    });
    entries.push(StEntry {
        name: format!("{hf_ap}.indexer.q_layernorm.weight"),
        dtype: "F32",
        shape: vec![cfg.indexer_head_dim],
        byte_len: cfg.indexer_head_dim * 4,
        source: StSource::Direct {
            gguf_name: format!("blk.{blk}.indexer.q_norm.weight"),
            sub_one: true,
        },
    });
    entries.push(StEntry {
        name: format!("{hf_ap}.indexer.k_layernorm.weight"),
        dtype: "F32",
        shape: vec![cfg.indexer_head_dim],
        byte_len: cfg.indexer_head_dim * 4,
        source: StSource::Direct {
            gguf_name: format!("blk.{blk}.indexer.k_norm.weight"),
            sub_one: true,
        },
    });
}

fn push_moe_dense(entries: &mut Vec<StEntry>, hf_mp: &str, blk: usize, cfg: &Qwen4Config) {
    let h = cfg.hidden_size;
    let inter = cfg.shared_expert_intermediate_size;
    let n_exp = cfg.num_experts;
    entries.push(StEntry {
        name: format!("{hf_mp}.gate.weight"),
        dtype: "F32",
        shape: vec![n_exp, h],
        byte_len: n_exp * h * 4,
        source: StSource::Direct {
            gguf_name: format!("blk.{blk}.ffn_gate_inp.weight"),
            sub_one: false,
        },
    });
    entries.push(StEntry {
        name: format!("{hf_mp}.shared_expert.gate_proj.weight"),
        dtype: "BF16",
        shape: vec![inter, h],
        byte_len: inter * h * 2,
        source: StSource::Direct {
            gguf_name: format!("blk.{blk}.ffn_gate_shexp.weight"),
            sub_one: false,
        },
    });
    entries.push(StEntry {
        name: format!("{hf_mp}.shared_expert.up_proj.weight"),
        dtype: "BF16",
        shape: vec![inter, h],
        byte_len: inter * h * 2,
        source: StSource::Direct {
            gguf_name: format!("blk.{blk}.ffn_up_shexp.weight"),
            sub_one: false,
        },
    });
    entries.push(StEntry {
        name: format!("{hf_mp}.shared_expert.down_proj.weight"),
        dtype: "BF16",
        shape: vec![h, inter],
        byte_len: h * inter * 2,
        source: StSource::Direct {
            gguf_name: format!("blk.{blk}.ffn_down_shexp.weight"),
            sub_one: false,
        },
    });
    entries.push(StEntry {
        name: format!("{hf_mp}.shared_expert_gate.weight"),
        dtype: "F32",
        shape: vec![1, h],
        byte_len: h * 4,
        source: StSource::Direct {
            gguf_name: format!("blk.{blk}.ffn_gate_inp_shexp.weight"),
            sub_one: false,
        },
    });
}

fn write_dense_safetensors(
    cfg: &Qwen4Config,
    gguf: &GgufSet,
    has_mtp: bool,
    out_path: &Path,
) -> Result<(usize, u64)> {
    let t0 = Instant::now();
    let h = cfg.hidden_size;
    let hc_h = cfg.hc_hidden_size(); // 8192
    let hc_lr = cfg.hc_lowrank; // 256
    let hc_cnt = cfg.hc_count; // 4
    let n_k = cfg.linear_num_key_heads; // 16
    let n_v = cfg.linear_num_value_heads; // 32
    let d_v = cfg.linear_value_head_dim; // 128
    let conv_ch = 2 * n_k * cfg.linear_key_head_dim + n_v * d_v; // 8192

    let mut entries = Vec::with_capacity(600);

    // 1. Embeddings
    entries.push(StEntry {
        name: "model.language_model.embed_tokens.weight".into(),
        dtype: "BF16",
        shape: vec![cfg.vocab_size, h],
        byte_len: cfg.vocab_size * h * 2,
        source: StSource::Direct {
            gguf_name: "token_embd.weight".into(),
            sub_one: false,
        },
    });

    // 2. 40 Transformer Layers
    for l in 0..cfg.num_hidden_layers {
        let lp = format!("model.language_model.layers.{l}");
        if cfg.has_ple(l) {
            let pp = format!("{lp}.ple");
            entries.push(StEntry {
                name: format!("{pp}.key_proj.weight"),
                dtype: "BF16",
                shape: vec![hc_h, h],
                byte_len: hc_h * h * 2,
                source: StSource::Direct {
                    gguf_name: format!("blk.{l}.ple_key.weight"),
                    sub_one: false,
                },
            });
            entries.push(StEntry {
                name: format!("{pp}.value_proj.weight"),
                dtype: "BF16",
                shape: vec![h, h],
                byte_len: h * h * 2,
                source: StSource::Direct {
                    gguf_name: format!("blk.{l}.ple_value.weight"),
                    sub_one: false,
                },
            });
            for (hf_n, gg_n) in [
                ("norm_key", "ple_norm_key"),
                ("norm_query", "ple_norm_query"),
                ("norm_conv", "ple_norm_conv"),
            ] {
                entries.push(StEntry {
                    name: format!("{pp}.{hf_n}.weight"),
                    dtype: "F32",
                    shape: vec![hc_h],
                    byte_len: hc_h * 4,
                    source: StSource::Direct {
                        gguf_name: format!("blk.{l}.{gg_n}.weight"),
                        sub_one: true,
                    },
                });
            }
            entries.push(StEntry {
                name: format!("{pp}.conv1d.weight"),
                dtype: "F32",
                shape: vec![hc_h, 1, cfg.ple_conv_kernel_size],
                byte_len: hc_h * cfg.ple_conv_kernel_size * 4,
                source: StSource::Direct {
                    gguf_name: format!("blk.{l}.ple_conv1d.weight"),
                    sub_one: false,
                },
            });
        }

        push_hc(
            &mut entries,
            &format!("{lp}.attn_hyper_connection"),
            format!("blk.{l}.hc_attn_norm.weight"),
            Some(format!("blk.{l}.hc_attn_down_inject.weight")),
            None,
            format!("blk.{l}.hc_attn_up.weight"),
            hc_h,
            hc_lr,
            hc_cnt,
        );

        match cfg.layer_kinds[l] {
            Qwen4LayerKind::LinearAttention => {
                let ap = format!("{lp}.linear_attn");
                entries.push(StEntry {
                    name: format!("{ap}.in_proj_qkv.weight"),
                    dtype: "BF16",
                    shape: vec![conv_ch, h],
                    byte_len: conv_ch * h * 2,
                    source: StSource::GdnQkv {
                        gguf_name: format!("blk.{l}.attn_qkv_gate.weight"),
                        num_k_heads: n_k,
                        num_v_heads: n_v,
                        head_v_dim: d_v,
                        cols: h,
                    },
                });
                entries.push(StEntry {
                    name: format!("{ap}.in_proj_z.weight"),
                    dtype: "BF16",
                    shape: vec![n_v * d_v, h],
                    byte_len: n_v * d_v * h * 2,
                    source: StSource::GdnZ {
                        gguf_name: format!("blk.{l}.attn_qkv_gate.weight"),
                        row_start: conv_ch,
                        num_k_heads: n_k,
                        num_v_heads: n_v,
                        head_v_dim: d_v,
                        cols: h,
                    },
                });
                entries.push(StEntry {
                    name: format!("{ap}.in_proj_b.weight"),
                    dtype: "BF16",
                    shape: vec![n_v, h],
                    byte_len: n_v * h * 2,
                    source: StSource::GdnBetaAlpha {
                        gguf_name: format!("blk.{l}.ssm_beta_alpha.weight"),
                        row_start: 0,
                        num_k_heads: n_k,
                        num_v_heads: n_v,
                        cols: h,
                    },
                });
                entries.push(StEntry {
                    name: format!("{ap}.in_proj_a.weight"),
                    dtype: "BF16",
                    shape: vec![n_v, h],
                    byte_len: n_v * h * 2,
                    source: StSource::GdnBetaAlpha {
                        gguf_name: format!("blk.{l}.ssm_beta_alpha.weight"),
                        row_start: n_v,
                        num_k_heads: n_k,
                        num_v_heads: n_v,
                        cols: h,
                    },
                });
                entries.push(StEntry {
                    name: format!("{ap}.conv1d.weight"),
                    dtype: "F32",
                    shape: vec![conv_ch, 1, cfg.linear_conv_kernel_dim],
                    byte_len: conv_ch * cfg.linear_conv_kernel_dim * 4,
                    source: StSource::GdnConv1d {
                        gguf_name: format!("blk.{l}.ssm_conv1d.weight"),
                        num_k_heads: n_k,
                        num_v_heads: n_v,
                        head_v_dim: d_v,
                    },
                });
                entries.push(StEntry {
                    name: format!("{ap}.A_log"),
                    dtype: "F32",
                    shape: vec![n_v],
                    byte_len: n_v * 4,
                    source: StSource::GdnALog {
                        gguf_name: format!("blk.{l}.ssm_a"),
                        num_k_heads: n_k,
                        num_v_heads: n_v,
                    },
                });
                entries.push(StEntry {
                    name: format!("{ap}.dt_bias"),
                    dtype: "F32",
                    shape: vec![n_v],
                    byte_len: n_v * 4,
                    source: StSource::GdnDtBias {
                        gguf_name: format!("blk.{l}.ssm_dt.bias"),
                        num_k_heads: n_k,
                        num_v_heads: n_v,
                    },
                });
                entries.push(StEntry {
                    name: format!("{ap}.norm.weight"),
                    dtype: "F32",
                    shape: vec![d_v],
                    byte_len: d_v * 4,
                    source: StSource::Direct {
                        gguf_name: format!("blk.{l}.ssm_norm.weight"),
                        sub_one: false, // ssm_norm is 1-centered in both HF & GGUF!
                    },
                });
                entries.push(StEntry {
                    name: format!("{ap}.out_proj.weight"),
                    dtype: "BF16",
                    shape: vec![h, n_v * d_v],
                    byte_len: h * n_v * d_v * 2,
                    source: StSource::GdnOutProj {
                        gguf_name: format!("blk.{l}.ssm_out.weight"),
                        num_k_heads: n_k,
                        num_v_heads: n_v,
                        head_v_dim: d_v,
                    },
                });
            }
            Qwen4LayerKind::FullAttention => {
                push_qsa(&mut entries, &format!("{lp}.self_attn"), l, cfg);
            }
        }

        push_hc(
            &mut entries,
            &format!("{lp}.mlp_hyper_connection"),
            format!("blk.{l}.hc_ffn_norm.weight"),
            Some(format!("blk.{l}.hc_ffn_down_inject.weight")),
            None,
            format!("blk.{l}.hc_ffn_up.weight"),
            hc_h,
            hc_lr,
            hc_cnt,
        );
        push_moe_dense(&mut entries, &format!("{lp}.mlp"), l, cfg);
    }

    // 3. Final HC Mixer & LM Head
    push_hc(
        &mut entries,
        "model.language_model.hyper_connection_mixer",
        "output_hc_norm.weight".into(),
        None,
        Some("output_hc_down.weight".into()),
        "output_hc_up.weight".into(),
        hc_h,
        hc_lr,
        hc_cnt,
    );
    entries.push(StEntry {
        name: "lm_head.weight".into(),
        dtype: "BF16",
        shape: vec![cfg.vocab_size, h],
        byte_len: cfg.vocab_size * h * 2,
        source: StSource::Direct {
            gguf_name: "output.weight".into(),
            sub_one: false,
        },
    });

    // 4. Native MTP Drafter (`blk.40.*`, if present)
    if has_mtp {
        let blk = cfg.num_hidden_layers; // 40
        entries.push(StEntry {
            name: "mtp.pre_fc_norm_embedding.weight".into(),
            dtype: "F32",
            shape: vec![h],
            byte_len: h * 4,
            source: StSource::Direct {
                gguf_name: format!("blk.{blk}.nextn.enorm.weight"),
                sub_one: true,
            },
        });
        entries.push(StEntry {
            name: "mtp.pre_fc_norm_hidden.weight".into(),
            dtype: "F32",
            shape: vec![hc_h],
            byte_len: hc_h * 4,
            source: StSource::Direct {
                gguf_name: format!("blk.{blk}.nextn.hnorm.weight"),
                sub_one: true,
            },
        });
        entries.push(StEntry {
            name: "mtp.fc_embedding.weight".into(),
            dtype: "BF16",
            shape: vec![h, h],
            byte_len: h * h * 2,
            source: StSource::ColSlice {
                gguf_name: format!("blk.{blk}.nextn.eh_proj.weight"),
                rows: h,
                total_cols: 2 * h,
                col_start: 0,
                col_count: h,
            },
        });
        entries.push(StEntry {
            name: "mtp.fc_hidden.weight".into(),
            dtype: "BF16",
            shape: vec![h, h],
            byte_len: h * h * 2,
            source: StSource::ColSlice {
                gguf_name: format!("blk.{blk}.nextn.eh_proj.weight"),
                rows: h,
                total_cols: 2 * h,
                col_start: h,
                col_count: h,
            },
        });
        push_hc(
            &mut entries,
            "mtp.layers.0.attn_hyper_connection",
            format!("blk.{blk}.hc_attn_norm.weight"),
            Some(format!("blk.{blk}.hc_attn_down_inject.weight")),
            None,
            format!("blk.{blk}.hc_attn_up.weight"),
            hc_h,
            hc_lr,
            hc_cnt,
        );
        push_qsa(&mut entries, "mtp.layers.0.self_attn", blk, cfg);
        push_hc(
            &mut entries,
            "mtp.layers.0.mlp_hyper_connection",
            format!("blk.{blk}.hc_ffn_norm.weight"),
            Some(format!("blk.{blk}.hc_ffn_down_inject.weight")),
            None,
            format!("blk.{blk}.hc_ffn_up.weight"),
            hc_h,
            hc_lr,
            hc_cnt,
        );
        push_moe_dense(&mut entries, "mtp.layers.0.mlp", blk, cfg);
        push_hc(
            &mut entries,
            "mtp.hyper_connection_mixer",
            format!("blk.{blk}.nextn.hc_head_norm.weight"),
            None,
            Some(format!("blk.{blk}.nextn.hc_head_down.weight")),
            format!("blk.{blk}.nextn.hc_head_up.weight"),
            hc_h,
            hc_lr,
            hc_cnt,
        );
        let inter = cfg.moe_intermediate_size;
        let n_exp = cfg.num_experts;
        entries.push(StEntry {
            name: "mtp.layers.0.mlp.experts.gate_up_proj".into(),
            dtype: "BF16",
            shape: vec![n_exp, 2 * inter, h],
            byte_len: n_exp * 2 * inter * h * 2,
            source: StSource::MtpGateUpExps {
                gate_name: format!("blk.{blk}.ffn_gate_exps.weight"),
                up_name: format!("blk.{blk}.ffn_up_exps.weight"),
                n_exp,
                inter,
                h,
            },
        });
        entries.push(StEntry {
            name: "mtp.layers.0.mlp.experts.down_proj".into(),
            dtype: "BF16",
            shape: vec![n_exp, h, inter],
            byte_len: n_exp * h * inter * 2,
            source: StSource::Direct {
                gguf_name: format!("blk.{blk}.ffn_down_exps.weight"),
                sub_one: false,
            },
        });
    }

    // Build safetensors JSON header
    let mut header_map = BTreeMap::new();
    let mut cursor = 0usize;
    for e in &entries {
        header_map.insert(
            e.name.clone(),
            serde_json::json!({
                "dtype": e.dtype,
                "shape": e.shape,
                "data_offsets": [cursor, cursor + e.byte_len],
            }),
        );
        cursor += e.byte_len;
    }
    let header_json = serde_json::to_vec(&header_map)
        .map_err(|e| ArcFallError::InvalidModel(format!("serialize safetensors header: {e}")))?;
    let total_file_bytes = 8u64 + header_json.len() as u64 + cursor as u64;

    eprintln!(
        "[gguf-import] Writing {} dense{} tensors -> {} ({:.2} GiB)...",
        entries.len(),
        if has_mtp { " + MTP" } else { "" },
        out_path.display(),
        total_file_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    );

    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(out_path)?;
    let mut w = BufWriter::with_capacity(16 * 1024 * 1024, file);
    w.write_all(&(header_json.len() as u64).to_le_bytes())?;
    w.write_all(&header_json)?;

    for (idx, e) in entries.iter().enumerate() {
        let bytes = materialize_st_entry(gguf, e)?;
        if bytes.len() != e.byte_len {
            return Err(ArcFallError::InvalidModel(format!(
                "size mismatch for '{}': got {} B, planned {} B",
                e.name,
                bytes.len(),
                e.byte_len
            )));
        }
        w.write_all(&bytes)?;
        if (idx + 1) % 100 == 0 || idx + 1 == entries.len() {
            eprintln!(
                "  [gguf-import] dense {}/{} ({:.1}s)",
                idx + 1,
                entries.len(),
                t0.elapsed().as_secs_f64()
            );
        }
    }
    w.flush()?;
    Ok((entries.len(), total_file_bytes))
}

fn materialize_st_entry(gguf: &GgufSet, e: &StEntry) -> Result<Vec<u8>> {
    let to_out = |vals: &[f32]| -> Vec<u8> {
        if e.dtype == "F32" {
            f32_slice_to_f32_bytes(vals)
        } else {
            f32_slice_to_bf16_bytes(vals)
        }
    };

    match &e.source {
        StSource::Direct { gguf_name, sub_one } => {
            let (_dims, mut vals) = gguf.read_tensor_f32(gguf_name)?;
            if *sub_one {
                for v in &mut vals {
                    *v -= 1.0;
                }
            }
            Ok(to_out(&vals))
        }
        StSource::RowSlice {
            gguf_name,
            row_start,
            row_count,
            cols,
        } => {
            let info = gguf.tensor(gguf_name)?;
            let row_b = info.gtype.row_bytes(*cols)?;
            let mut raw = vec![0u8; row_b * row_count];
            gguf.read_raw_range(info, (*row_start * row_b) as u64, &mut raw)?;
            let mut vals = vec![0.0f32; row_count * cols];
            dequantize_slice(info.gtype, &raw, &mut vals)?;
            Ok(to_out(&vals))
        }
        StSource::ColSlice {
            gguf_name,
            rows,
            total_cols,
            col_start,
            col_count,
        } => {
            let (_dims, full) = gguf.read_tensor_f32(gguf_name)?;
            let mut vals = Vec::with_capacity(rows * col_count);
            for r in 0..*rows {
                let base = r * total_cols + col_start;
                vals.extend_from_slice(&full[base..base + col_count]);
            }
            Ok(to_out(&vals))
        }
        StSource::RowConcat { gguf_a, gguf_b } => {
            let (_da, va) = gguf.read_tensor_f32(gguf_a)?;
            let (_db, vb) = gguf.read_tensor_f32(gguf_b)?;
            let mut out = to_out(&va);
            out.extend_from_slice(&to_out(&vb));
            Ok(out)
        }
        StSource::GdnQkv {
            gguf_name,
            num_k_heads,
            num_v_heads,
            head_v_dim,
            cols,
        } => {
            let info = gguf.tensor(gguf_name)?;
            let row_b = info.gtype.row_bytes(*cols)?;
            let qk_rows = num_k_heads * head_v_dim * 2; // 4096
            let v_rows = num_v_heads * head_v_dim; // 4096
            let mut raw = vec![0u8; (qk_rows + v_rows) * row_b];
            gguf.read_raw_range(info, 0, &mut raw)?;
            let mut vals = vec![0.0f32; (qk_rows + v_rows) * cols];
            dequantize_slice(info.gtype, &raw, &mut vals)?;

            let mut out = vec![0.0f32; (qk_rows + v_rows) * cols];
            // Q, K unchanged
            out[..qk_rows * cols].copy_from_slice(&vals[..qk_rows * cols]);
            // V unpermuted across 32 v-heads x 128 rows
            let v_src = &vals[qk_rows * cols..];
            let v_dst = &mut out[qk_rows * cols..];
            let head_elems = head_v_dim * cols;
            for hf_h in 0..*num_v_heads {
                let gg_h = hf_vhead_to_gguf(hf_h, *num_k_heads, *num_v_heads);
                v_dst[hf_h * head_elems..(hf_h + 1) * head_elems]
                    .copy_from_slice(&v_src[gg_h * head_elems..(gg_h + 1) * head_elems]);
            }
            Ok(to_out(&out))
        }
        StSource::GdnZ {
            gguf_name,
            row_start,
            num_k_heads,
            num_v_heads,
            head_v_dim,
            cols,
        } => {
            let info = gguf.tensor(gguf_name)?;
            let row_b = info.gtype.row_bytes(*cols)?;
            let z_rows = num_v_heads * head_v_dim; // 4096
            let mut raw = vec![0u8; z_rows * row_b];
            gguf.read_raw_range(info, (*row_start * row_b) as u64, &mut raw)?;
            let mut vals = vec![0.0f32; z_rows * cols];
            dequantize_slice(info.gtype, &raw, &mut vals)?;

            let mut out = vec![0.0f32; z_rows * cols];
            let head_elems = head_v_dim * cols;
            for hf_h in 0..*num_v_heads {
                let gg_h = hf_vhead_to_gguf(hf_h, *num_k_heads, *num_v_heads);
                out[hf_h * head_elems..(hf_h + 1) * head_elems]
                    .copy_from_slice(&vals[gg_h * head_elems..(gg_h + 1) * head_elems]);
            }
            Ok(to_out(&out))
        }
        StSource::GdnBetaAlpha {
            gguf_name,
            row_start,
            num_k_heads,
            num_v_heads,
            cols,
        } => {
            let info = gguf.tensor(gguf_name)?;
            let row_b = info.gtype.row_bytes(*cols)?;
            let mut raw = vec![0u8; num_v_heads * row_b];
            gguf.read_raw_range(info, (*row_start * row_b) as u64, &mut raw)?;
            let mut vals = vec![0.0f32; num_v_heads * cols];
            dequantize_slice(info.gtype, &raw, &mut vals)?;

            let mut out = vec![0.0f32; num_v_heads * cols];
            for hf_h in 0..*num_v_heads {
                let gg_h = hf_vhead_to_gguf(hf_h, *num_k_heads, *num_v_heads);
                out[hf_h * cols..(hf_h + 1) * cols]
                    .copy_from_slice(&vals[gg_h * cols..(gg_h + 1) * cols]);
            }
            Ok(to_out(&out))
        }
        StSource::GdnConv1d {
            gguf_name,
            num_k_heads,
            num_v_heads,
            head_v_dim,
        } => {
            let (dims, vals) = gguf.read_tensor_f32(gguf_name)?;
            let k = dims[0]; // 4
            let qk_rows = num_k_heads * head_v_dim * 2; // 4096
            let mut out = vals.clone();
            let head_elems = head_v_dim * k;
            let v_src = &vals[qk_rows * k..];
            let v_dst = &mut out[qk_rows * k..];
            for hf_h in 0..*num_v_heads {
                let gg_h = hf_vhead_to_gguf(hf_h, *num_k_heads, *num_v_heads);
                v_dst[hf_h * head_elems..(hf_h + 1) * head_elems]
                    .copy_from_slice(&v_src[gg_h * head_elems..(gg_h + 1) * head_elems]);
            }
            Ok(to_out(&out))
        }
        StSource::GdnALog {
            gguf_name,
            num_k_heads,
            num_v_heads,
        } => {
            let (_dims, vals) = gguf.read_tensor_f32(gguf_name)?;
            let mut out = vec![0.0f32; *num_v_heads];
            for hf_h in 0..*num_v_heads {
                let gg_h = hf_vhead_to_gguf(hf_h, *num_k_heads, *num_v_heads);
                // GGUF stores ssm_a = -exp(A_log) -> A_log = ln(-ssm_a)
                out[hf_h] = (-vals[gg_h]).max(1e-30).ln();
            }
            Ok(to_out(&out))
        }
        StSource::GdnDtBias {
            gguf_name,
            num_k_heads,
            num_v_heads,
        } => {
            let (_dims, vals) = gguf.read_tensor_f32(gguf_name)?;
            let mut out = vec![0.0f32; *num_v_heads];
            for hf_h in 0..*num_v_heads {
                let gg_h = hf_vhead_to_gguf(hf_h, *num_k_heads, *num_v_heads);
                out[hf_h] = vals[gg_h];
            }
            Ok(to_out(&out))
        }
        StSource::GdnOutProj {
            gguf_name,
            num_k_heads,
            num_v_heads,
            head_v_dim,
        } => {
            let (dims, vals) = gguf.read_tensor_f32(gguf_name)?;
            let cols = dims[0]; // 4096
            let rows = dims[1]; // 2048
            let mut out = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let src_row = &vals[r * cols..(r + 1) * cols];
                let dst_row = &mut out[r * cols..(r + 1) * cols];
                for hf_h in 0..*num_v_heads {
                    let gg_h = hf_vhead_to_gguf(hf_h, *num_k_heads, *num_v_heads);
                    dst_row[hf_h * head_v_dim..(hf_h + 1) * head_v_dim]
                        .copy_from_slice(&src_row[gg_h * head_v_dim..(gg_h + 1) * head_v_dim]);
                }
            }
            Ok(to_out(&out))
        }
        StSource::MtpGateUpExps {
            gate_name,
            up_name,
            n_exp,
            inter,
            h,
        } => {
            let (_dg, gate_v) = gguf.read_tensor_f32(gate_name)?;
            let (_du, up_v) = gguf.read_tensor_f32(up_name)?;
            let exp_elems = inter * h;
            let mut out = Vec::with_capacity(n_exp * 2 * exp_elems * 2);
            for exp in 0..*n_exp {
                let g_slice = &gate_v[exp * exp_elems..(exp + 1) * exp_elems];
                let u_slice = &up_v[exp * exp_elems..(exp + 1) * exp_elems];
                for &v in g_slice {
                    out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
                for &v in u_slice {
                    out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
            }
            Ok(out)
        }
    }
}

/// Streams all 40 layers x 256 MoE experts from GGUF directly into NVFP4 `experts_nvfp4.stide`.
fn pack_gguf_experts_nvfp4(
    cfg: &Qwen4Config,
    gguf: &GgufSet,
    out_path: &Path,
) -> Result<u64> {
    let t0 = Instant::now();
    let layout = ExpertSlabLayout::for_nvfp4(cfg.hidden_size, cfg.moe_intermediate_size);
    let total_experts = cfg.total_experts();
    let toc_bytes = align_up(16 + total_experts * 16, SECTOR_ALIGN);
    let mut toc = vec![0u8; toc_bytes];
    toc[0..8].copy_from_slice(STIDE_MAGIC);
    toc[8..12].copy_from_slice(&(total_experts as u32).to_le_bytes());
    toc[12..16].copy_from_slice(&(cfg.num_experts as u32).to_le_bytes());

    let mut cursor = toc_bytes as u64;
    for i in 0..total_experts {
        let off = 16 + i * 16;
        toc[off..off + 8].copy_from_slice(&cursor.to_le_bytes());
        toc[off + 8..off + 16].copy_from_slice(&(layout.aligned_slab_bytes as u64).to_le_bytes());
        cursor += layout.aligned_slab_bytes as u64;
    }

    eprintln!(
        "[gguf-import] Packing {} experts GGUF -> NVFP4 ({:.2} GiB) -> {}",
        total_experts,
        cursor as f64 / (1024.0 * 1024.0 * 1024.0),
        out_path.display()
    );

    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(out_path)?;
    let mut w = BufWriter::with_capacity(16 * 1024 * 1024, file);
    w.write_all(&toc)?;

    let h = cfg.hidden_size;
    let inter = cfg.moe_intermediate_size;
    let n_exp = cfg.num_experts;
    let slab_b = layout.aligned_slab_bytes;
    let w13_w_row = h / 2;
    let w13_s_row = h / 16;
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(4);

    let mut layer_slabs = vec![0u8; n_exp * slab_b];

    for layer in 0..cfg.num_hidden_layers {
        let t_l = Instant::now();
        let g_info = gguf.tensor(&format!("blk.{layer}.ffn_gate_exps.weight"))?;
        let u_info = gguf.tensor(&format!("blk.{layer}.ffn_up_exps.weight"))?;
        let d_info = gguf.tensor(&format!("blk.{layer}.ffn_down_exps.weight"))?;

        let mut g_raw = vec![0u8; g_info.byte_len as usize];
        let mut u_raw = vec![0u8; u_info.byte_len as usize];
        let mut d_raw = vec![0u8; d_info.byte_len as usize];
        gguf.read_raw_range(g_info, 0, &mut g_raw)?;
        gguf.read_raw_range(u_info, 0, &mut u_raw)?;
        gguf.read_raw_range(d_info, 0, &mut d_raw)?;

        let g_exp_b = (g_info.byte_len as usize) / n_exp;
        let u_exp_b = (u_info.byte_len as usize) / n_exp;
        let d_exp_b = (d_info.byte_len as usize) / n_exp;
        let g_type = g_info.gtype;
        let u_type = u_info.gtype;
        let d_type = d_info.gtype;

        let chunk_exps = n_exp.div_ceil(n_threads);
        std::thread::scope(|s| {
            let mut rem = layer_slabs.as_mut_slice();
            let mut e0 = 0usize;
            while e0 < n_exp {
                let take = (n_exp - e0).min(chunk_exps);
                let (chunk_out, rest) = rem.split_at_mut(take * slab_b);
                rem = rest;
                let g_ref = &g_raw;
                let u_ref = &u_raw;
                let d_ref = &d_raw;
                let start_e = e0;
                s.spawn(move || {
                    let mut g_f32 = vec![0.0f32; inter * h];
                    let mut u_f32 = vec![0.0f32; inter * h];
                    let mut d_f32 = vec![0.0f32; h * inter];
                    for local in 0..take {
                        let exp = start_e + local;
                        let slab = &mut chunk_out[local * slab_b..(local + 1) * slab_b];
                        slab.fill(0);

                        dequantize_slice(g_type, &g_ref[exp * g_exp_b..(exp + 1) * g_exp_b], &mut g_f32)
                            .expect("dequant gate_exps");
                        dequantize_slice(u_type, &u_ref[exp * u_exp_b..(exp + 1) * u_exp_b], &mut u_f32)
                            .expect("dequant up_exps");
                        dequantize_slice(d_type, &d_ref[exp * d_exp_b..(exp + 1) * d_exp_b], &mut d_f32)
                            .expect("dequant down_exps");

                        let (gate_w, gate_s, gate_s2) = quantize_f32_to_nvfp4(&g_f32, inter, h);
                        let (up_w, up_s, up_s2) = quantize_f32_to_nvfp4(&u_f32, inter, h);
                        let (down_w, down_s, down_s2) = quantize_f32_to_nvfp4(&d_f32, h, inter);

                        let mut reserved = [0u32; 9];
                        reserved[0] = up_s2.to_bits();
                        reserved[1] = 1u32; // plain SwiGLU
                        let hdr = ExpertSlabHeader {
                            w13_outer_scale: gate_s2,
                            w2_outer_scale: down_s2,
                            w13_weight_offset: layout.w13_weight_offset as u32,
                            w13_scale_offset: layout.w13_scale_offset as u32,
                            w2_weight_offset: layout.w2_weight_offset as u32,
                            w2_scale_offset: layout.w2_scale_offset as u32,
                            dtype_tag: 0,
                            _reserved: reserved,
                        };
                        let hdr_bytes: &[u8] = unsafe {
                            std::slice::from_raw_parts(
                                (&hdr as *const ExpertSlabHeader) as *const u8,
                                std::mem::size_of::<ExpertSlabHeader>(),
                            )
                        };
                        slab[..64].copy_from_slice(hdr_bytes);

                        {
                            let dst = &mut slab[layout.w13_weight_offset..layout.w13_weight_offset + layout.w13_weight_bytes];
                            for r in 0..inter {
                                dst[(2 * r) * w13_w_row..(2 * r + 1) * w13_w_row]
                                    .copy_from_slice(&gate_w[r * w13_w_row..(r + 1) * w13_w_row]);
                                dst[(2 * r + 1) * w13_w_row..(2 * r + 2) * w13_w_row]
                                    .copy_from_slice(&up_w[r * w13_w_row..(r + 1) * w13_w_row]);
                            }
                        }
                        {
                            let dst = &mut slab[layout.w13_scale_offset..layout.w13_scale_offset + layout.w13_scale_bytes];
                            for r in 0..inter {
                                dst[(2 * r) * w13_s_row..(2 * r + 1) * w13_s_row]
                                    .copy_from_slice(&gate_s[r * w13_s_row..(r + 1) * w13_s_row]);
                                dst[(2 * r + 1) * w13_s_row..(2 * r + 2) * w13_s_row]
                                    .copy_from_slice(&up_s[r * w13_s_row..(r + 1) * w13_s_row]);
                            }
                        }
                        slab[layout.w2_weight_offset..layout.w2_weight_offset + layout.w2_weight_bytes]
                            .copy_from_slice(&down_w);
                        slab[layout.w2_scale_offset..layout.w2_scale_offset + layout.w2_scale_bytes]
                            .copy_from_slice(&down_s);
                    }
                });
                e0 += take;
            }
        });

        w.write_all(&layer_slabs)?;
        if layer % 5 == 0 || layer + 1 == cfg.num_hidden_layers {
            eprintln!(
                "  [gguf-import] experts layer {:2}/{} ({:?}/{:?}/{:?}) packed in {:.2}s (total {:.1}s)",
                layer + 1,
                cfg.num_hidden_layers,
                g_type,
                u_type,
                d_type,
                t_l.elapsed().as_secs_f64(),
                t0.elapsed().as_secs_f64()
            );
        }
    }
    w.flush()?;
    Ok(cursor)
}

/// Streams `per_layer_token_embd.weight` (`[128, ~160M]`) directly into FP8 E4M3FN `ple_ngram.bin`.
fn pack_gguf_ple_bin(
    cfg: &Qwen4Config,
    gguf: &GgufSet,
    out_path: &Path,
) -> Result<(u64, u64)> {
    let t0 = Instant::now();
    let info = gguf.tensor("per_layer_token_embd.weight")?;
    if info.dims.len() != 2 {
        return Err(ArcFallError::InvalidModel(format!(
            "unexpected per_layer_token_embd.weight dims {:?}",
            info.dims
        )));
    }
    let head_dim = info.dims[0]; // 128
    let num_rows = info.dims[1] as u64; // 160,003,584
    let row_in_bytes = info.gtype.row_bytes(head_dim)?;

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(4);
    let chunk_rows: usize = 262_144; // 256K rows per chunk (~18 MB IQ4_NL in, 32 MB FP8 out)

    // Pass 1: exact global abs-max across all rows (parallelized per chunk).
    eprintln!(
        "[gguf-import] PLE pass 1/2: scanning global amax of {} x {} ({:?})...",
        num_rows, head_dim, info.gtype
    );
    let mut src_f = File::open(&gguf.shard_paths[info.shard_idx])?;
    src_f.seek(SeekFrom::Start(info.file_offset))?;
    let mut raw_buf = vec![0u8; chunk_rows * row_in_bytes];
    let mut global_amax = 0.0f32;
    let mut done_rows = 0u64;
    while done_rows < num_rows {
        let take = ((num_rows - done_rows) as usize).min(chunk_rows);
        let in_slice = &mut raw_buf[..take * row_in_bytes];
        src_f.read_exact(in_slice)?;

        let per_t = take.div_ceil(n_threads);
        let chunk_amax = std::thread::scope(|s| {
            let mut handles = Vec::new();
            let mut r0 = 0usize;
            while r0 < take {
                let n = (take - r0).min(per_t);
                let sub = &in_slice[r0 * row_in_bytes..(r0 + n) * row_in_bytes];
                let gtype = info.gtype;
                handles.push(s.spawn(move || {
                    let mut tmp = vec![0.0f32; head_dim];
                    let mut amax = 0.0f32;
                    for r in 0..n {
                        dequantize_slice(gtype, &sub[r * row_in_bytes..(r + 1) * row_in_bytes], &mut tmp).unwrap();
                        for &v in &tmp {
                            let a = v.abs();
                            if a > amax {
                                amax = a;
                            }
                        }
                    }
                    amax
                }));
                r0 += n;
            }
            let mut m = 0.0f32;
            for h in handles {
                m = m.max(h.join().unwrap());
            }
            m
        });
        global_amax = global_amax.max(chunk_amax);
        done_rows += take as u64;
    }

    let global_scale = if global_amax > 0.0 {
        global_amax / FP8_E4M3FN_MAX
    } else {
        1.0
    };
    let inv_scale = 1.0 / global_scale;
    eprintln!(
        "  [gguf-import] PLE amax={:.6} -> global_scale={:.8} (pass 1 in {:.2}s)",
        global_amax,
        global_scale,
        t0.elapsed().as_secs_f64()
    );

    // Build exact PleNgramMeta (prefer GGUF KV arrays if present, fallback to deterministic config).
    let mut meta = PleNgramMeta::from_config(cfg, 0, PleRowFormat::Fp8PerTensor, global_scale);
    meta.num_rows = num_rows;
    meta.head_dim = head_dim;
    if let Some(m) = gguf.kv_i64_array("qwen4exp.ple.layer_multipliers") {
        if m.len() == meta.ngram_size {
            meta.multipliers = m;
        }
    }
    if let Some(sz) = gguf.kv_i64_array("qwen4exp.ple.head_vocab_sizes") {
        if sz.len() == meta.num_heads {
            meta.head_vocab_sizes = sz;
        }
    }
    if let Some(off) = gguf.kv_i64_array("qwen4exp.ple.head_offsets") {
        if off.len() == meta.num_heads {
            meta.head_offsets = off;
        }
    }

    // Pass 2: stream dequant + FP8 E4M3FN quantization -> `ple_ngram.bin`.
    eprintln!(
        "[gguf-import] PLE pass 2/2: writing {} rows -> {} ({:.2} GiB)...",
        num_rows,
        out_path.display(),
        (4096.0 + (num_rows as f64 * head_dim as f64)) / (1024.0 * 1024.0 * 1024.0)
    );
    let out_file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(out_path)?;
    let mut w = BufWriter::with_capacity(32 * 1024 * 1024, out_file);
    w.write_all(&meta.serialize_header())?;

    src_f.seek(SeekFrom::Start(info.file_offset))?;
    let mut fp8_buf = vec![0u8; chunk_rows * head_dim];
    let mut written_rows = 0u64;
    let mut next_log = num_rows / 5;
    while written_rows < num_rows {
        let take = ((num_rows - written_rows) as usize).min(chunk_rows);
        let in_slice = &mut raw_buf[..take * row_in_bytes];
        src_f.read_exact(in_slice)?;
        let out_slice = &mut fp8_buf[..take * head_dim];

        let per_t = take.div_ceil(n_threads);
        std::thread::scope(|s| {
            let mut out_rem = out_slice;
            let mut r0 = 0usize;
            while r0 < take {
                let n = (take - r0).min(per_t);
                let (out_blk, rest) = out_rem.split_at_mut(n * head_dim);
                out_rem = rest;
                let in_blk = &in_slice[r0 * row_in_bytes..(r0 + n) * row_in_bytes];
                let gtype = info.gtype;
                s.spawn(move || {
                    let mut tmp = vec![0.0f32; head_dim];
                    for r in 0..n {
                        dequantize_slice(gtype, &in_blk[r * row_in_bytes..(r + 1) * row_in_bytes], &mut tmp).unwrap();
                        let dst = &mut out_blk[r * head_dim..(r + 1) * head_dim];
                        for c in 0..head_dim {
                            dst[c] = f32_to_fp8_e4m3fn(tmp[c] * inv_scale);
                        }
                    }
                });
                r0 += n;
            }
        });

        w.write_all(&fp8_buf[..take * head_dim])?;
        written_rows += take as u64;
        if written_rows >= next_log || written_rows == num_rows {
            eprintln!(
                "  [gguf-import] PLE {:.0}% ({}/{}) in {:.1}s",
                (written_rows as f64 / num_rows as f64) * 100.0,
                written_rows,
                num_rows,
                t0.elapsed().as_secs_f64()
            );
            next_log += num_rows / 5;
        }
    }
    w.flush()?;
    let total_bytes = 4096u64 + num_rows * head_dim as u64;
    Ok((num_rows, total_bytes))
}
