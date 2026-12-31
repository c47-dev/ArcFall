//! Unified GPU linear weight representation (`LinearWeight`) and Qwen4-grade batched projection
//! dispatcher (`matmul_multi_rows`), shared across all ArcFall architectures (Qwen4 MoE, Dense
//! Transformers, DFlash2 drafters, etc.).

use crate::backend::GemvSegment;
use crate::{ComputeBackend, DeviceBuf, Result, Stream};

/// Unified GPU-resident linear projection weight across all supported precisions.
#[derive(Debug, Clone, Copy)]
pub enum LinearWeight {
    /// Per-row FP8 E4M3FN (`w: [N, K] u8`, `scales: [N] f32`).
    Fp8 {
        w: DeviceBuf,
        scales: DeviceBuf,
        n_rows: usize,
        k_cols: usize,
    },
    /// ModelOpt group-16 NVFP4 (`w: [N, K/2] u8`, `scales: [N, K/16] u8`, `outer_scale: f32`).
    Nvfp4 {
        w: DeviceBuf,
        scales: DeviceBuf,
        outer_scale: f32,
        n_rows: usize,
        k_cols: usize,
    },
    /// Group-32 Q4_0 (`w: [N, K/2] u8`, `scales: [N, K/32] f16`).
    Q4 {
        w: DeviceBuf,
        scales: DeviceBuf,
        n_rows: usize,
        k_cols: usize,
    },
    /// 16-row coalesced symmetric mid-riser group-32 Q3_0 (3.5 bpw).
    Q3 {
        w: DeviceBuf,
        scales: DeviceBuf,
        n_rows: usize,
        k_cols: usize,
    },
    /// Native BF16 (`w: [N, K] u16`).
    Bf16 {
        w: DeviceBuf,
        n_rows: usize,
        k_cols: usize,
    },
    /// Exact FP32 (`w: [N, K] f32`) for small routers / gates / hyper-connection projections.
    F32 {
        w: DeviceBuf,
        n_rows: usize,
        k_cols: usize,
    },
}

impl LinearWeight {
    #[inline]
    pub const fn dims(&self) -> (usize, usize) {
        match *self {
            Self::Fp8 { n_rows, k_cols, .. }
            | Self::Nvfp4 { n_rows, k_cols, .. }
            | Self::Q4 { n_rows, k_cols, .. }
            | Self::Q3 { n_rows, k_cols, .. }
            | Self::Bf16 { n_rows, k_cols, .. }
            | Self::F32 { n_rows, k_cols, .. } => (n_rows, k_cols),
        }
    }

    /// Converts eligible precisions into a `GemvSegment` for fused `gemv_multi` (`rows == 1`)
    /// or `gemv_multi_rows` (`2..=64` WMMA). Returns `None` for formats without a `GemvSegment` path.
    #[inline]
    pub fn seg(&self, x: DeviceBuf, y: DeviceBuf) -> Option<GemvSegment> {
        match *self {
            Self::Fp8 {
                w,
                scales,
                n_rows,
                k_cols,
            } => Some(GemvSegment {
                w,
                row_scales: Some(scales),
                x,
                y,
                n_rows,
                k_cols,
                is_bf16: false,
            }),
            Self::Bf16 { w, n_rows, k_cols } => Some(GemvSegment {
                w,
                row_scales: None,
                x,
                y,
                n_rows,
                k_cols,
                is_bf16: true,
            }),
            Self::F32 { w, n_rows, k_cols } => Some(GemvSegment {
                w,
                row_scales: None,
                x,
                y,
                n_rows,
                k_cols,
                is_bf16: false,
            }),
            Self::Nvfp4 { .. } | Self::Q4 { .. } | Self::Q3 { .. } => None,
        }
    }

    /// Single-matrix dispatch matching Qwen4's exact decode / verify / prefill paths.
    pub fn matmul_rows<B: ComputeBackend>(
        &self,
        backend: &B,
        y: DeviceBuf,
        x: DeviceBuf,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        match *self {
            Self::Fp8 {
                w,
                scales,
                n_rows,
                k_cols,
            } => {
                if rows == 1 {
                    backend.gemv_fp8(y, x, w, scales, n_rows, k_cols, stream)
                } else if rows <= 8 {
                    backend.gemm_fp8_rows_decode(y, x, w, scales, rows, n_rows, k_cols, stream)
                } else {
                    backend.gemm_fp8_rows(y, x, w, scales, rows, n_rows, k_cols, stream)
                }
            }
            Self::Nvfp4 {
                w,
                scales,
                outer_scale,
                n_rows,
                k_cols,
            } => backend.gemm_nvfp4_rows(
                y,
                x,
                w,
                scales,
                outer_scale,
                rows,
                n_rows,
                k_cols,
                stream,
            ),
            Self::Q4 {
                w,
                scales,
                n_rows,
                k_cols,
            } => backend.gemm_q4_0_rows(y, x, w, scales, rows, n_rows, k_cols, stream),
            Self::Q3 {
                w,
                scales,
                n_rows,
                k_cols,
            } => backend.gemm_q3_0_rows(y, x, w, scales, rows, n_rows, k_cols, stream),
            Self::Bf16 { w, n_rows, k_cols } => {
                if rows == 1 {
                    backend.gemv_bf16(y, x, w, n_rows, k_cols, stream)
                } else {
                    backend.gemm_bf16_rows(y, x, w, rows, n_rows, k_cols, stream)
                }
            }
            Self::F32 { w, n_rows, k_cols } => {
                if rows == 1 {
                    backend.gemv_f32(y, x, w, n_rows, k_cols, stream)
                } else {
                    backend.gemm_f32_rows(y, x, w, rows, n_rows, k_cols, stream)
                }
            }
        }
    }

    /// Same as `matmul_rows` with an extra scalar output multiplier (`extra_scale`).
    /// For `Nvfp4`, fuses `extra_scale` into `outer_scale` with zero extra kernel launches.
    pub fn matmul_scaled_rows<B: ComputeBackend>(
        &self,
        backend: &B,
        y: DeviceBuf,
        x: DeviceBuf,
        extra_scale: f32,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        if let Self::Nvfp4 {
            w,
            scales,
            outer_scale,
            n_rows,
            k_cols,
        } = *self
        {
            return backend.gemm_nvfp4_rows(
                y,
                x,
                w,
                scales,
                outer_scale * extra_scale,
                rows,
                n_rows,
                k_cols,
                stream,
            );
        }
        self.matmul_rows(backend, y, x, rows, stream)?;
        if (extra_scale - 1.0).abs() > 1e-7 {
            let (n_rows, _) = self.dims();
            backend.vec_scale(y, extra_scale, rows * n_rows, stream)?;
        }
        Ok(())
    }

    /// Fused `SiLU(g) * u` + `down_proj` (uses Qwen4's fused FP8 SwiGLU kernel when FP8).
    pub fn matmul_swiglu_rows<B: ComputeBackend>(
        &self,
        backend: &B,
        y: DeviceBuf,
        g: DeviceBuf,
        u: DeviceBuf,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        match *self {
            Self::Fp8 {
                w,
                scales,
                n_rows,
                k_cols,
            } => backend.gemm_fp8_swiglu_rows(y, g, u, w, scales, rows, n_rows, k_cols, stream),
            _ => {
                let (_, k_cols) = self.dims();
                backend.silu_mul(g, g, u, rows * k_cols, stream)?;
                self.matmul_rows(backend, y, g, rows, stream)
            }
        }
    }

    /// Releases underlying GPU device buffer(s).
    pub fn free<B: ComputeBackend>(&self, backend: &B) {
        match *self {
            Self::Fp8 { w, scales, .. }
            | Self::Nvfp4 { w, scales, .. }
            | Self::Q4 { w, scales, .. }
            | Self::Q3 { w, scales, .. } => {
                let _ = backend.free_device(w);
                let _ = backend.free_device(scales);
            }
            Self::Bf16 { w, .. } | Self::F32 { w, .. } => {
                let _ = backend.free_device(w);
            }
        }
    }
}

/// Batched multi-projection helper (directly generalized from Qwen4):
/// - `rows == 1`: fuses eligible FP8/BF16/F32 segments into 1 `gemv_multi` launch.
/// - `rows > 64`: groups FP8 projections sharing the same `x` into `gemm_fp8_multi_rows`
///   so `x -> FP16` conversion runs ONCE per sub-block.
/// - `2..=64`: groups WMMA-aligned (`n % 16 == 0 && k % 32 == 0`) FP8/BF16 segments into
///   `gemv_multi_rows` to hit RDNA 4 Tensor Cores.
pub fn matmul_multi_rows<B: ComputeBackend>(
    backend: &B,
    items: &[(&LinearWeight, DeviceBuf, DeviceBuf)], // (weight, x, y)
    rows: usize,
    stream: Stream,
) -> Result<()> {
    if rows == 1 {
        let mut segs = Vec::with_capacity(items.len());
        let mut others = Vec::new();
        for &(w, x, y) in items {
            if let Some(sg) = w.seg(x, y) {
                segs.push(sg);
            } else {
                others.push((w, x, y));
            }
        }
        if !segs.is_empty() {
            backend.gemv_multi(&segs, stream)?;
        }
        for (w, x, y) in others {
            w.matmul_rows(backend, y, x, 1, stream)?;
        }
        return Ok(());
    }

    if rows > 64 {
        let mut fp8_groups: Vec<(DeviceBuf, usize, Vec<(DeviceBuf, DeviceBuf, DeviceBuf, usize)>)> =
            Vec::new();
        let mut nvfp4_groups: Vec<(
            DeviceBuf,
            usize,
            Vec<(DeviceBuf, DeviceBuf, DeviceBuf, f32, usize)>,
        )> = Vec::new();
        let mut q3_groups: Vec<(DeviceBuf, usize, Vec<(DeviceBuf, DeviceBuf, DeviceBuf, usize)>)> =
            Vec::new();
        let mut others: Vec<(&LinearWeight, DeviceBuf, DeviceBuf)> = Vec::new();
        for &(w, x, y) in items {
            match *w {
                LinearWeight::Fp8 {
                    w: wbuf,
                    scales,
                    n_rows,
                    k_cols,
                } => {
                    if let Some(grp) = fp8_groups.iter_mut().find(|g| g.0 == x && g.1 == k_cols) {
                        grp.2.push((y, wbuf, scales, n_rows));
                    } else {
                        fp8_groups.push((x, k_cols, vec![(y, wbuf, scales, n_rows)]));
                    }
                }
                LinearWeight::Nvfp4 {
                    w: wbuf,
                    scales,
                    outer_scale,
                    n_rows,
                    k_cols,
                } => {
                    if let Some(grp) = nvfp4_groups.iter_mut().find(|g| g.0 == x && g.1 == k_cols) {
                        grp.2.push((y, wbuf, scales, outer_scale, n_rows));
                    } else {
                        nvfp4_groups.push((x, k_cols, vec![(y, wbuf, scales, outer_scale, n_rows)]));
                    }
                }
                LinearWeight::Q3 {
                    w: wbuf,
                    scales,
                    n_rows,
                    k_cols,
                } => {
                    if let Some(grp) = q3_groups.iter_mut().find(|g| g.0 == x && g.1 == k_cols) {
                        grp.2.push((y, wbuf, scales, n_rows));
                    } else {
                        q3_groups.push((x, k_cols, vec![(y, wbuf, scales, n_rows)]));
                    }
                }
                _ => others.push((w, x, y)),
            }
        }
        for (x, k_cols, outs) in fp8_groups {
            backend.gemm_fp8_multi_rows(x, &outs, rows, k_cols, stream)?;
        }
        for (x, k_cols, outs) in nvfp4_groups {
            backend.gemm_nvfp4_multi_rows(x, &outs, rows, k_cols, stream)?;
        }
        for (x, k_cols, outs) in q3_groups {
            backend.gemm_q3_0_multi_rows(x, &outs, rows, k_cols, stream)?;
        }
        for (w, x, y) in others {
            w.matmul_rows(backend, y, x, rows, stream)?;
        }
        return Ok(());
    }

    let mut fp8_wmma = Vec::new();
    let mut bf16_wmma = Vec::new();
    let mut nvfp4_groups: Vec<(
        DeviceBuf,
        usize,
        Vec<(DeviceBuf, DeviceBuf, DeviceBuf, f32, usize)>,
    )> = Vec::new();
    let mut q3_groups: Vec<(DeviceBuf, usize, Vec<(DeviceBuf, DeviceBuf, DeviceBuf, usize)>)> =
        Vec::new();
    let mut rest_items = Vec::new();

    for &(w, x, y) in items {
        match *w {
            LinearWeight::Nvfp4 {
                w: wbuf,
                scales,
                outer_scale,
                n_rows,
                k_cols,
            } => {
                if let Some(grp) = nvfp4_groups.iter_mut().find(|g| g.0 == x && g.1 == k_cols) {
                    grp.2.push((y, wbuf, scales, outer_scale, n_rows));
                } else {
                    nvfp4_groups.push((x, k_cols, vec![(y, wbuf, scales, outer_scale, n_rows)]));
                }
                continue;
            }
            LinearWeight::Q3 {
                w: wbuf,
                scales,
                n_rows,
                k_cols,
            } => {
                if let Some(grp) = q3_groups.iter_mut().find(|g| g.0 == x && g.1 == k_cols) {
                    grp.2.push((y, wbuf, scales, n_rows));
                } else {
                    q3_groups.push((x, k_cols, vec![(y, wbuf, scales, n_rows)]));
                }
                continue;
            }
            _ => {}
        }
        if let Some(sg) = w.seg(x, y) {
            let aligned = sg.n_rows % 16 == 0 && sg.k_cols % 32 == 0;
            if aligned && !sg.is_bf16 && sg.row_scales.is_some() {
                fp8_wmma.push(sg);
                continue;
            }
            if aligned && sg.is_bf16 {
                bf16_wmma.push(sg);
                continue;
            }
        }
        rest_items.push((w, x, y));
    }

    if !fp8_wmma.is_empty() {
        backend.gemv_multi_rows(&fp8_wmma, rows, stream)?;
    }
    if !bf16_wmma.is_empty() {
        backend.gemv_multi_rows(&bf16_wmma, rows, stream)?;
    }
    for (x, k_cols, outs) in nvfp4_groups {
        backend.gemm_nvfp4_multi_rows(x, &outs, rows, k_cols, stream)?;
    }
    for (x, k_cols, outs) in q3_groups {
        backend.gemm_q3_0_multi_rows(x, &outs, rows, k_cols, stream)?;
    }
    for (w, x, y) in rest_items {
        w.matmul_rows(backend, y, x, rows, stream)?;
    }
    Ok(())
}
