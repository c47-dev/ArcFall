//! Multi-shard GGUF v3 parser & exact GGML block dequantizers (zero external dependencies).
//!
//! Supports reading multi-shard GGUF directories (e.g. `*-00001-of-00002.gguf` + `*-00002-of-00002.gguf`)
//! or a single `.gguf` file, exposing KV metadata and streaming row-wise or full-tensor dequantization
//! to `f32` for all GGML quantization formats used by Unsloth Dynamic Quants & standard llama.cpp GGUFs:
//! `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`.

use crate::quant::bf16_to_f32;
use arcfall_core::{ArcFallError, Result};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";

const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Supported GGML tensor quantization types (matching `ggml_type` enum values).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Iq4Nl = 20,
    Iq4Xs = 23,
    Bf16 = 30,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            20 => Ok(Self::Iq4Nl),
            23 => Ok(Self::Iq4Xs),
            30 => Ok(Self::Bf16),
            other => Err(ArcFallError::InvalidModel(format!(
                "unsupported ggml_type {other}"
            ))),
        }
    }

    /// Number of scalar elements per quantization block.
    #[inline]
    pub const fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::Iq4Nl => 32,
            Self::Q4K | Self::Q5K | Self::Q6K | Self::Iq4Xs => 256,
        }
    }

    /// Exact byte size of one quantization block.
    #[inline]
    pub const fn type_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::Q4_0 | Self::Iq4Nl => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Iq4Xs => 136,
        }
    }

    /// Exact byte length of a contiguous slice of `n_elems` elements (`n_elems % block_size == 0`).
    #[inline]
    pub fn row_bytes(self, n_elems: usize) -> Result<usize> {
        let bs = self.block_size();
        if n_elems % bs != 0 {
            return Err(ArcFallError::InvalidModel(format!(
                "GGML {:?} row length {n_elems} is not divisible by block_size {bs}",
                self
            )));
        }
        Ok((n_elems / bs) * self.type_size())
    }
}

/// Decodes IEEE-754 binary16 (`u16`) to `f32`.
#[inline(always)]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127u32 - 14u32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
}

#[inline(always)]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Dequantizes a contiguous slice of `n_elems` elements of `gtype` from `src` into `dst`.
/// `src.len()` must equal `gtype.row_bytes(n_elems)` and `dst.len() == n_elems`.
pub fn dequantize_slice(gtype: GgmlType, src: &[u8], dst: &mut [f32]) -> Result<()> {
    let n = dst.len();
    let expected = gtype.row_bytes(n)?;
    if src.len() != expected {
        return Err(ArcFallError::InvalidModel(format!(
            "dequantize_slice {:?}: src len {} != expected {} for {} elems",
            gtype,
            src.len(),
            expected,
            n
        )));
    }
    match gtype {
        GgmlType::F32 => {
            for (d, c) in dst.iter_mut().zip(src.chunks_exact(4)) {
                *d = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        GgmlType::F16 => {
            for (d, c) in dst.iter_mut().zip(src.chunks_exact(2)) {
                *d = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        GgmlType::Bf16 => {
            for (d, c) in dst.iter_mut().zip(src.chunks_exact(2)) {
                *d = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        GgmlType::Q4_0 => {
            for (blk_out, blk) in dst.chunks_exact_mut(32).zip(src.chunks_exact(18)) {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..18];
                for j in 0..16 {
                    let b = qs[j];
                    blk_out[j] = ((b & 0x0F) as i32 - 8) as f32 * d;
                    blk_out[j + 16] = ((b >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        GgmlType::Q4_1 => {
            for (blk_out, blk) in dst.chunks_exact_mut(32).zip(src.chunks_exact(20)) {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let qs = &blk[4..20];
                for j in 0..16 {
                    let b = qs[j];
                    blk_out[j] = (b & 0x0F) as f32 * d + m;
                    blk_out[j + 16] = (b >> 4) as f32 * d + m;
                }
            }
        }
        GgmlType::Q5_0 => {
            for (blk_out, blk) in dst.chunks_exact_mut(32).zip(src.chunks_exact(22)) {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                let qs = &blk[6..22];
                for j in 0..16 {
                    let xh0 = ((qh >> j) << 4) & 0x10;
                    let xh1 = (qh >> (j + 12)) & 0x10;
                    let x0 = (((qs[j] & 0x0F) as u32) | xh0) as i32 - 16;
                    let x1 = (((qs[j] >> 4) as u32) | xh1) as i32 - 16;
                    blk_out[j] = x0 as f32 * d;
                    blk_out[j + 16] = x1 as f32 * d;
                }
            }
        }
        GgmlType::Q5_1 => {
            for (blk_out, blk) in dst.chunks_exact_mut(32).zip(src.chunks_exact(24)) {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
                let qs = &blk[8..24];
                for j in 0..16 {
                    let xh0 = ((qh >> j) << 4) & 0x10;
                    let xh1 = (qh >> (j + 12)) & 0x10;
                    let x0 = (((qs[j] & 0x0F) as u32) | xh0) as f32;
                    let x1 = (((qs[j] >> 4) as u32) | xh1) as f32;
                    blk_out[j] = x0 * d + m;
                    blk_out[j + 16] = x1 * d + m;
                }
            }
        }
        GgmlType::Q8_0 => {
            for (blk_out, blk) in dst.chunks_exact_mut(32).zip(src.chunks_exact(34)) {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..34];
                for j in 0..32 {
                    blk_out[j] = (qs[j] as i8) as f32 * d;
                }
            }
        }
        GgmlType::Q4K => {
            for (blk_out, blk) in dst.chunks_exact_mut(256).zip(src.chunks_exact(144)) {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let mut is = 0usize;
                for chunk in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    let q_slice = &qs[chunk * 32..(chunk + 1) * 32];
                    let out_base = chunk * 64;
                    for l in 0..32 {
                        blk_out[out_base + l] = d1 * ((q_slice[l] & 0x0F) as f32) - min1;
                        blk_out[out_base + 32 + l] = d2 * ((q_slice[l] >> 4) as f32) - min2;
                    }
                    is += 2;
                }
            }
        }
        GgmlType::Q5K => {
            for (blk_out, blk) in dst.chunks_exact_mut(256).zip(src.chunks_exact(176)) {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let mut is = 0usize;
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                for chunk in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    let q_slice = &qs[chunk * 32..(chunk + 1) * 32];
                    let out_base = chunk * 64;
                    for l in 0..32 {
                        let h1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let h2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                        blk_out[out_base + l] = d1 * (((q_slice[l] & 0x0F) + h1) as f32) - min1;
                        blk_out[out_base + 32 + l] = d2 * (((q_slice[l] >> 4) + h2) as f32) - min2;
                    }
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        GgmlType::Q6K => {
            for (blk_out, blk) in dst.chunks_exact_mut(256).zip(src.chunks_exact(210)) {
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let scales = &blk[192..208];
                let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
                for half in 0..2 {
                    let ql_off = half * 64;
                    let qh_off = half * 32;
                    let sc_off = half * 8;
                    let out_off = half * 128;
                    for l in 0..32 {
                        let is = l / 16;
                        let qh_b = qh[qh_off + l];
                        let q1 = (((ql[ql_off + l] & 0x0F) | (((qh_b >> 0) & 3) << 4)) as i32) - 32;
                        let q2 = (((ql[ql_off + l + 32] & 0x0F) | (((qh_b >> 2) & 3) << 4)) as i32) - 32;
                        let q3 = (((ql[ql_off + l] >> 4) | (((qh_b >> 4) & 3) << 4)) as i32) - 32;
                        let q4 = (((ql[ql_off + l + 32] >> 4) | (((qh_b >> 6) & 3) << 4)) as i32) - 32;
                        blk_out[out_off + l] = d * ((scales[sc_off + is] as i8) as f32) * (q1 as f32);
                        blk_out[out_off + l + 32] = d * ((scales[sc_off + is + 2] as i8) as f32) * (q2 as f32);
                        blk_out[out_off + l + 64] = d * ((scales[sc_off + is + 4] as i8) as f32) * (q3 as f32);
                        blk_out[out_off + l + 96] = d * ((scales[sc_off + is + 6] as i8) as f32) * (q4 as f32);
                    }
                }
            }
        }
        GgmlType::Iq4Nl => {
            for (blk_out, blk) in dst.chunks_exact_mut(32).zip(src.chunks_exact(18)) {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..18];
                for j in 0..16 {
                    let b = qs[j];
                    blk_out[j] = d * (KVALUES_IQ4NL[(b & 0x0F) as usize] as f32);
                    blk_out[j + 16] = d * (KVALUES_IQ4NL[(b >> 4) as usize] as f32);
                }
            }
        }
        GgmlType::Iq4Xs => {
            for (blk_out, blk) in dst.chunks_exact_mut(256).zip(src.chunks_exact(136)) {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
                let scales_l = &blk[4..8];
                let qs = &blk[8..136];
                for ib in 0..8 {
                    let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as u16
                        | (((scales_h >> (2 * ib)) & 3) << 4);
                    let dl = d * ((ls as i32 - 32) as f32);
                    let q_slice = &qs[ib * 16..(ib + 1) * 16];
                    let out_base = ib * 32;
                    for j in 0..16 {
                        let b = q_slice[j];
                        blk_out[out_base + j] = dl * (KVALUES_IQ4NL[(b & 0x0F) as usize] as f32);
                        blk_out[out_base + j + 16] = dl * (KVALUES_IQ4NL[(b >> 4) as usize] as f32);
                    }
                }
            }
        }
    }
    Ok(())
}

/// Scalar/array metadata values we care about from GGUF KV headers.
#[derive(Debug, Clone)]
pub enum GgufValue {
    U32(u32),
    I32(i32),
    F32(f32),
    U64(u64),
    I64(i64),
    Bool(bool),
    Str(String),
    U32Array(Vec<u32>),
    I32Array(Vec<i32>),
    U64Array(Vec<u64>),
    I64Array(Vec<i64>),
    Skipped,
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    /// GGML dimensions `[ne0, ne1, ...]` where `ne0` is innermost (contiguous).
    pub dims: Vec<usize>,
    pub gtype: GgmlType,
    /// Index into `GgufSet::shard_paths`.
    pub shard_idx: usize,
    /// Absolute byte offset of this tensor's data inside its shard file.
    pub file_offset: u64,
    /// Total byte length of this tensor's raw quantized payload.
    pub byte_len: u64,
}

impl GgufTensorInfo {
    pub fn n_elems(&self) -> u64 {
        self.dims.iter().map(|&d| d as u64).product()
    }
}

/// Multi-shard GGUF v3 archive (supports single `.gguf` file or directory of split `.gguf` shards).
pub struct GgufSet {
    pub shard_paths: Vec<PathBuf>,
    pub kv: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, GgufTensorInfo>,
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}
fn read_u16<R: Read>(r: &mut R) -> Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}
fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn read_i32<R: Read>(r: &mut R) -> Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}
fn read_f32<R: Read>(r: &mut R) -> Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}
fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn read_i64<R: Read>(r: &mut R) -> Result<i64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(i64::from_le_bytes(b))
}
fn read_gguf_string<R: Read>(r: &mut R) -> Result<String> {
    let len = read_u64(r)? as usize;
    if len > 128 * 1024 * 1024 {
        return Err(ArcFallError::InvalidModel(format!(
            "GGUF string too large: {len}"
        )));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf)
        .map_err(|e| ArcFallError::InvalidModel(format!("invalid UTF-8 in GGUF string: {e}")))
}

fn skip_gguf_scalar<R: Read + Seek>(r: &mut R, vtype: u32) -> Result<()> {
    match vtype {
        0 | 1 | 7 => { r.seek(SeekFrom::Current(1))?; }
        2 | 3 => { r.seek(SeekFrom::Current(2))?; }
        4 | 5 | 6 => { r.seek(SeekFrom::Current(4))?; }
        8 => {
            let len = read_u64(r)? as i64;
            r.seek(SeekFrom::Current(len))?;
        }
        10 | 11 | 12 => { r.seek(SeekFrom::Current(8))?; }
        9 => {
            let et = read_u32(r)?;
            let len = read_u64(r)?;
            for _ in 0..len {
                skip_gguf_scalar(r, et)?;
            }
        }
        other => {
            return Err(ArcFallError::InvalidModel(format!(
                "unknown GGUF KV value type {other}"
            )));
        }
    }
    Ok(())
}

fn read_gguf_value<R: Read + Seek>(r: &mut R, key: &str, vtype: u32) -> Result<GgufValue> {
    // Skip huge tokenizer vocab arrays (248K strings/floats/ints) to keep header parsing instant!
    if key.starts_with("tokenizer.ggml.") && vtype == 9 {
        skip_gguf_scalar(r, vtype)?;
        return Ok(GgufValue::Skipped);
    }
    match vtype {
        0 | 1 => { let _ = read_u8(r)?; Ok(GgufValue::Skipped) }
        2 | 3 => { let _ = read_u16(r)?; Ok(GgufValue::Skipped) }
        4 => Ok(GgufValue::U32(read_u32(r)?)),
        5 => Ok(GgufValue::I32(read_i32(r)?)),
        6 => Ok(GgufValue::F32(read_f32(r)?)),
        7 => Ok(GgufValue::Bool(read_u8(r)? != 0)),
        8 => Ok(GgufValue::Str(read_gguf_string(r)?)),
        10 => Ok(GgufValue::U64(read_u64(r)?)),
        11 => Ok(GgufValue::I64(read_i64(r)?)),
        12 => { let _ = read_u64(r)?; Ok(GgufValue::Skipped) }
        9 => {
            let et = read_u32(r)?;
            let len = read_u64(r)? as usize;
            if len > 4096 {
                for _ in 0..len {
                    skip_gguf_scalar(r, et)?;
                }
                return Ok(GgufValue::Skipped);
            }
            match et {
                4 => {
                    let mut v = Vec::with_capacity(len);
                    for _ in 0..len { v.push(read_u32(r)?); }
                    Ok(GgufValue::U32Array(v))
                }
                5 => {
                    let mut v = Vec::with_capacity(len);
                    for _ in 0..len { v.push(read_i32(r)?); }
                    Ok(GgufValue::I32Array(v))
                }
                10 => {
                    let mut v = Vec::with_capacity(len);
                    for _ in 0..len { v.push(read_u64(r)?); }
                    Ok(GgufValue::U64Array(v))
                }
                11 => {
                    let mut v = Vec::with_capacity(len);
                    for _ in 0..len { v.push(read_i64(r)?); }
                    Ok(GgufValue::I64Array(v))
                }
                _ => {
                    for _ in 0..len {
                        skip_gguf_scalar(r, et)?;
                    }
                    Ok(GgufValue::Skipped)
                }
            }
        }
        other => Err(ArcFallError::InvalidModel(format!(
            "unknown GGUF KV value type {other} for key '{key}'"
        ))),
    }
}

impl GgufSet {
    /// Opens either a single `.gguf` file or a directory containing `.gguf` shard(s).
    pub fn open(path: &Path) -> Result<Self> {
        let mut shard_paths = Vec::new();
        if path.is_file() {
            shard_paths.push(path.to_path_buf());
        } else if path.is_dir() {
            for ent in std::fs::read_dir(path)? {
                let p = ent?.path();
                if p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("gguf") {
                    shard_paths.push(p);
                }
            }
            shard_paths.sort();
        }
        if shard_paths.is_empty() {
            return Err(ArcFallError::InvalidModel(format!(
                "no .gguf files found at {}",
                path.display()
            )));
        }

        let mut kv = HashMap::new();
        let mut tensors = HashMap::new();

        for (shard_idx, sp) in shard_paths.iter().enumerate() {
            let f = File::open(sp)?;
            let mut r = BufReader::with_capacity(4 * 1024 * 1024, f);
            let mut magic = [0u8; 4];
            r.read_exact(&mut magic)?;
            if &magic != GGUF_MAGIC {
                return Err(ArcFallError::InvalidModel(format!(
                    "{} is not a GGUF file",
                    sp.display()
                )));
            }
            let ver = read_u32(&mut r)?;
            if ver != 2 && ver != 3 {
                return Err(ArcFallError::InvalidModel(format!(
                    "unsupported GGUF version {ver} in {}",
                    sp.display()
                )));
            }
            let n_tensors = read_u64(&mut r)? as usize;
            let n_kv = read_u64(&mut r)? as usize;

            let mut alignment = 32u64;
            for _ in 0..n_kv {
                let key = read_gguf_string(&mut r)?;
                let vtype = read_u32(&mut r)?;
                let val = read_gguf_value(&mut r, &key, vtype)?;
                if key == "general.alignment" {
                    if let GgufValue::U32(a) = val {
                        alignment = a as u64;
                    }
                }
                if !matches!(val, GgufValue::Skipped) {
                    kv.entry(key).or_insert(val);
                }
            }

            let mut raw_infos = Vec::with_capacity(n_tensors);
            for _ in 0..n_tensors {
                let name = read_gguf_string(&mut r)?;
                let ndims = read_u32(&mut r)? as usize;
                let mut dims = Vec::with_capacity(ndims);
                for _ in 0..ndims {
                    dims.push(read_u64(&mut r)? as usize);
                }
                let gtype = GgmlType::from_u32(read_u32(&mut r)?)?;
                let rel_off = read_u64(&mut r)?;
                raw_infos.push((name, dims, gtype, rel_off));
            }

            let pos = r.stream_position()?;
            let data_start = pos.div_ceil(alignment) * alignment;

            for (name, dims, gtype, rel_off) in raw_infos {
                let ne0 = dims.first().copied().unwrap_or(1);
                let n_rows: u64 = dims.iter().skip(1).map(|&d| d as u64).product::<u64>().max(1);
                let row_b = gtype.row_bytes(ne0)? as u64;
                let byte_len = row_b * n_rows;
                tensors.insert(
                    name.clone(),
                    GgufTensorInfo {
                        name,
                        dims,
                        gtype,
                        shard_idx,
                        file_offset: data_start + rel_off,
                        byte_len,
                    },
                );
            }
        }

        Ok(Self {
            shard_paths,
            kv,
            tensors,
        })
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn tensor(&self, name: &str) -> Result<&GgufTensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| ArcFallError::InvalidModel(format!("missing GGUF tensor '{name}'")))
    }

    pub fn kv_str(&self, key: &str) -> Option<&str> {
        match self.kv.get(key) {
            Some(GgufValue::Str(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn kv_u32(&self, key: &str) -> Option<u32> {
        match self.kv.get(key) {
            Some(GgufValue::U32(v)) => Some(*v),
            Some(GgufValue::I32(v)) => Some(*v as u32),
            Some(GgufValue::U64(v)) => Some(*v as u32),
            _ => None,
        }
    }

    pub fn kv_i64_array(&self, key: &str) -> Option<Vec<i64>> {
        match self.kv.get(key) {
            Some(GgufValue::I64Array(v)) => Some(v.clone()),
            Some(GgufValue::U64Array(v)) => Some(v.iter().map(|&x| x as i64).collect()),
            Some(GgufValue::I32Array(v)) => Some(v.iter().map(|&x| x as i64).collect()),
            Some(GgufValue::U32Array(v)) => Some(v.iter().map(|&x| x as i64).collect()),
            _ => None,
        }
    }

    /// Reads and dequantizes an entire GGUF tensor to `Vec<f32>`.
    pub fn read_tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let info = self.tensor(name)?;
        let n_elems = info.n_elems() as usize;
        let mut raw = vec![0u8; info.byte_len as usize];
        let mut f = File::open(&self.shard_paths[info.shard_idx])?;
        f.seek(SeekFrom::Start(info.file_offset))?;
        f.read_exact(&mut raw)?;
        let mut out = vec![0.0f32; n_elems];
        dequantize_slice(info.gtype, &raw, &mut out)?;
        Ok((info.dims.clone(), out))
    }

    /// Reads raw bytes for a slice of rows `[row_start..row_start+row_count]` of a 2D/3D tensor.
    /// For a 3D tensor `[ne0, ne1, ne2]`, each "slice" of `ne1` rows is one 2D matrix `[ne1, ne0]`.
    pub fn read_raw_range(&self, info: &GgufTensorInfo, byte_offset: u64, dst: &mut [u8]) -> Result<()> {
        let mut f = File::open(&self.shard_paths[info.shard_idx])?;
        f.seek(SeekFrom::Start(info.file_offset + byte_offset))?;
        f.read_exact(dst)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dequant_q8_0_and_iq4_nl() {
        // Q8_0: d = 1.0 (0x3C00), qs = 0..32
        let mut blk = [0u8; 34];
        blk[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        for i in 0..32 {
            blk[2 + i] = (i as i8 - 16) as u8;
        }
        let mut out = [0.0f32; 32];
        dequantize_slice(GgmlType::Q8_0, &blk, &mut out).unwrap();
        assert!((out[0] - (-16.0)).abs() < 1e-6);
        assert!((out[16] - 0.0).abs() < 1e-6);
        assert!((out[31] - 15.0).abs() < 1e-6);

        // IQ4_NL: d = 0.5 (0x3800), qs[0] = (15 << 4) | 0 -> out[0] = 0.5 * -127, out[16] = 0.5 * 113
        let mut iblk = [0u8; 18];
        iblk[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
        iblk[2] = (15 << 4) | 0;
        let mut iout = [0.0f32; 32];
        dequantize_slice(GgmlType::Iq4Nl, &iblk, &mut iout).unwrap();
        assert!((iout[0] - (-63.5)).abs() < 1e-5);
        assert!((iout[16] - 56.5).abs() < 1e-5);
    }
}
