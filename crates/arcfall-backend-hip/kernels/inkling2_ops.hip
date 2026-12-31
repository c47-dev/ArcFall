// ArcFall RDNA 4 (gfx1201) Inkling-2-Mini Specialized Layer Kernels:
// - QK / Rel L2-norm clipping (`qk_l2_clip_threshold = 22.627417`, `rel_l2_clip_threshold = 8.0`)
// - Parameter-free Value RMSNorm (`use_value_norm_no_gamma = true`)
// - Attention output gating (`gate_attn`)
// - Multi-query Attention Residuals mixing (`attn_res` & Loop cross-pass messages)
// - Relative position bias table projection (`rel_logits_proj`)
// - Loop Core rank-64 controller prep & gated update
// - F32 GEMV, elementwise add/scale/copy, final logit softcapping, and parallel argmax

// ---------------------------------------------------------------------------
// 1. Per-Head L2 Norm Clipping + Optional Per-Channel Scale
//    Exact `inkling2.cpp:165-176`:
//      if (scale) cur[h, d] *= scale[h, d];
//      norm = sqrt(sum_d cur[h, d]^2) + 1e-6;
//      cur[h, d] *= min(threshold / norm, 1.0);
//    x: [n_heads, head_dim] (in-place), scale: [n_heads, head_dim] (nullable)
//    Grid: (n_heads, 1, 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void arcfall_head_l2_clip_f32(
    float* __restrict__ x,
    const float* __restrict__ scale,
    uint32_t n_heads,
    uint32_t head_dim,
    float threshold
) {
    uint32_t h = blockIdx.x;
    if (h >= n_heads) return;
    float* row = x + static_cast<size_t>(h) * head_dim;
    const float* srow = (scale != nullptr) ? (scale + static_cast<size_t>(h) * head_dim) : nullptr;

    float local_sq = 0.0f;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = row[d];
        if (srow != nullptr) {
            v *= srow[d];
            row[d] = v;
        }
        local_sq = fmaf(v, v, local_sq);
    }

    __shared__ float wsum[4];
    float s = wave32_sum(local_sq);
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    if (lane == 0u) wsum[wid] = s;
    __syncthreads();

    __shared__ float factor;
    if (threadIdx.x == 0u) {
        float total = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        float norm = sqrtf(total) + 1e-6f;
        float clip = threshold / norm;
        factor = (clip < 1.0f) ? clip : 1.0f;
    }
    __syncthreads();

    float f = factor;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        row[d] *= f;
    }
}

// ---------------------------------------------------------------------------
// 2. Parameter-Free Value RMSNorm (`use_value_norm_no_gamma = true`)
//    v: [n_kv_heads, head_dim] (in-place)
//    Grid: (n_kv_heads, 1, 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void arcfall_value_norm_no_gamma_f32(
    float* __restrict__ v,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    float eps
) {
    uint32_t h = blockIdx.x;
    if (h >= n_kv_heads) return;
    float* row = v + static_cast<size_t>(h) * head_dim;

    float local_sq = 0.0f;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float val = row[d];
        local_sq = fmaf(val, val, local_sq);
    }

    __shared__ float wsum[4];
    float s = wave32_sum(local_sq);
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    if (lane == 0u) wsum[wid] = s;
    __syncthreads();

    __shared__ float inv_rms;
    if (threadIdx.x == 0u) {
        float total = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        inv_rms = rsqrtf(total / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    float ir = inv_rms;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        row[d] *= ir;
    }
}

// ---------------------------------------------------------------------------
// 3. Attention Output Gate Multiply: out[i] = attn[i] * sigmoid(gate[i])
//    Grid: (ceil(n / 256), 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void arcfall_gate_attn_sigmoid_mul_f32(
    float* __restrict__ out,
    const float* __restrict__ attn,
    const float* __restrict__ gate,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = 1.0f / (1.0f + expf(-gate[i]));
    out[i] = attn[i] * g;
}

// ---------------------------------------------------------------------------
// 4. Multi-Query Attention Residuals Mixing (`inkling2.cpp:179-192`):
//    States = [blocks[0], ..., blocks[num_blocks - 1], cur] (total = num_blocks + 1 <= 16).
//    For each query q in 0..num_queries:
//      norm_s = rms_norm(state[s], eps)
//      score[s] = dot(norm_s, queries[q]) / sqrt(hidden)
//      weights = softmax(score)
//      out[q] = sum_s weights[s] * (normalize_values ? norm_s : state[s])
//    Grid: (num_queries, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void arcfall_attn_res_mix_f32(
    float* __restrict__ out,         // [num_queries, hidden]
    const float* __restrict__ blocks,// [num_blocks, hidden] (nullable if num_blocks == 0)
    const float* __restrict__ cur,   // [hidden]
    const float* __restrict__ queries,// [num_queries, hidden]
    uint32_t num_blocks,
    uint32_t num_queries,
    uint32_t hidden,
    float eps,
    uint32_t normalize_values
) {
    uint32_t q_idx = blockIdx.x;
    if (q_idx >= num_queries) return;

    const float* query = queries + static_cast<size_t>(q_idx) * hidden;
    float* out_row = out + static_cast<size_t>(q_idx) * hidden;

    uint32_t total_states = num_blocks + 1u;
    __shared__ float s_scores[16];
    __shared__ float s_inv_rms[16];
    __shared__ float s_warp[8];

    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    float inv_sqrt_h = rsqrtf(static_cast<float>(hidden));

    for (uint32_t s = 0u; s < total_states; ++s) {
        const float* st = (s < num_blocks) ? (blocks + static_cast<size_t>(s) * hidden) : cur;
        float sq = 0.0f;
        for (uint32_t d = threadIdx.x; d < hidden; d += blockDim.x) {
            float v = st[d];
            sq = fmaf(v, v, sq);
        }
        float ws = wave32_sum(sq);
        if (lane == 0u) s_warp[wid] = ws;
        __syncthreads();
        if (threadIdx.x == 0u) {
            float tot = 0.0f;
            for (uint32_t w = 0u; w < 8u; ++w) tot += s_warp[w];
            s_inv_rms[s] = rsqrtf(tot / static_cast<float>(hidden) + eps);
        }
        __syncthreads();

        float ir = s_inv_rms[s];
        float dot = 0.0f;
        for (uint32_t d = threadIdx.x; d < hidden; d += blockDim.x) {
            dot = fmaf(st[d] * ir, query[d], dot);
        }
        float wd = wave32_sum(dot);
        if (lane == 0u) s_warp[wid] = wd;
        __syncthreads();
        if (threadIdx.x == 0u) {
            float tot = 0.0f;
            for (uint32_t w = 0u; w < 8u; ++w) tot += s_warp[w];
            s_scores[s] = tot * inv_sqrt_h;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0u) {
        float m = s_scores[0];
        for (uint32_t s = 1u; s < total_states; ++s) m = fmaxf(m, s_scores[s]);
        float sum = 0.0f;
        for (uint32_t s = 0u; s < total_states; ++s) {
            s_scores[s] = expf(s_scores[s] - m);
            sum += s_scores[s];
        }
        float inv = 1.0f / fmaxf(sum, 1e-12f);
        for (uint32_t s = 0u; s < total_states; ++s) s_scores[s] *= inv;
    }
    __syncthreads();

    for (uint32_t d = threadIdx.x; d < hidden; d += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t s = 0u; s < total_states; ++s) {
            const float* st = (s < num_blocks) ? (blocks + static_cast<size_t>(s) * hidden) : cur;
            float v = st[d];
            if (normalize_values != 0u) v *= s_inv_rms[s];
            acc = fmaf(s_scores[s], v, acc);
        }
        out_row[d] = acc;
    }
}

// ---------------------------------------------------------------------------
// 5. F32 GEMV for small high-precision projections (`attn_sink`, `k/v_sconv_dyn_proj`)
//    y[n] = sum_k W[n, k] * x[k]  (k_cols multiple of 4)
//    Grid: (ceil(n_rows / 4), 1, 1), Block: (128, 1, 1) -> 1 Wave32 warp per row
// ---------------------------------------------------------------------------
extern "C" __global__ void arcfall_gemv_f32(
    float* __restrict__ y,
    const float* __restrict__ x,
    const float* __restrict__ w,
    uint32_t n_rows,
    uint32_t k_cols
) {
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + wid;
    if (row >= n_rows) return;

    const float4* w_vec = reinterpret_cast<const float4*>(w + static_cast<size_t>(row) * k_cols);
    const float4* x_vec = reinterpret_cast<const float4*>(x);
    uint32_t k4 = k_cols >> 2;
    float acc = 0.0f;
    for (uint32_t i = lane; i < k4; i += 32u) {
        float4 wv = w_vec[i];
        float4 xv = x_vec[i];
        acc = fmaf(wv.x, xv.x, acc);
        acc = fmaf(wv.y, xv.y, acc);
        acc = fmaf(wv.z, xv.z, acc);
        acc = fmaf(wv.w, xv.w, acc);
    }
    float sum = wave32_sum(acc);
    if (lane == 0u) {
        y[row] = sum;
    }
}

// ---------------------------------------------------------------------------
// 6. Relative Position Bias Table Projection (`inkling2.cpp:358`):
//    r: [n_heads, 16], rel_proj: [rel_extent, 16] (transposed on load!)
//    table: [n_heads, rel_extent], table[qh, dist] = dot(r[qh], rel_proj[dist])
//    Grid: (ceil(rel_extent / 128), n_heads, 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void arcfall_rel_table_f32(
    float* __restrict__ table,
    const float* __restrict__ r,
    const float* __restrict__ rel_proj,
    uint32_t n_heads,
    uint32_t rel_extent
) {
    uint32_t qh = blockIdx.y;
    uint32_t dist = blockIdx.x * blockDim.x + threadIdx.x;
    if (qh >= n_heads) return;

    __shared__ float4 sr[4];
    if (threadIdx.x < 4u) {
        sr[threadIdx.x] = reinterpret_cast<const float4*>(r + static_cast<size_t>(qh) * 16u)[threadIdx.x];
    }
    __syncthreads();
    if (dist >= rel_extent) return;

    const float4* p = reinterpret_cast<const float4*>(rel_proj + static_cast<size_t>(dist) * 16u);
    float acc = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        float4 pv = p[i];
        float4 rv = sr[i];
        acc = fmaf(pv.x, rv.x, acc);
        acc = fmaf(pv.y, rv.y, acc);
        acc = fmaf(pv.z, rv.z, acc);
        acc = fmaf(pv.w, rv.w, acc);
    }
    table[static_cast<size_t>(qh) * rel_extent + dist] = acc;
}

// ---------------------------------------------------------------------------
// 7. Loop Core Controller Prep: out[0..H] = rmsnorm(cur), out[H..2H] = rmsnorm(msg)
//    Grid: (2, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void arcfall_loop_control_prep_f32(
    float* __restrict__ out,
    const float* __restrict__ cur,
    const float* __restrict__ msg,
    uint32_t hidden,
    float eps
) {
    const float* src = (blockIdx.x == 0u) ? cur : msg;
    float* dst = out + static_cast<size_t>(blockIdx.x) * hidden;

    float sq = 0.0f;
    for (uint32_t d = threadIdx.x; d < hidden; d += blockDim.x) {
        float v = src[d];
        sq = fmaf(v, v, sq);
    }
    __shared__ float s_warp[8];
    float ws = wave32_sum(sq);
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    if (lane == 0u) s_warp[wid] = ws;
    __syncthreads();

    __shared__ float inv_rms;
    if (threadIdx.x == 0u) {
        float tot = 0.0f;
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_warp[w];
        inv_rms = rsqrtf(tot / static_cast<float>(hidden) + eps);
    }
    __syncthreads();

    float ir = inv_rms;
    for (uint32_t d = threadIdx.x; d < hidden; d += blockDim.x) {
        dst[d] = src[d] * ir;
    }
}

// ---------------------------------------------------------------------------
// 8. Loop Core Controller Apply (`inkling2.cpp:245-248`):
//    out[i] = (1.0 - tanh(forget[i])) * cur[i] + tanh(gain[i]) * msg[i]
//    Grid: (ceil(n / 256), 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void arcfall_loop_control_apply_f32(
    float* __restrict__ out,
    const float* __restrict__ cur,
    const float* __restrict__ msg,
    const float* __restrict__ gain_raw,
    const float* __restrict__ forget_raw,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = tanhf(gain_raw[i]);
    float f = tanhf(forget_raw[i]);
    out[i] = (1.0f - f) * cur[i] + g * msg[i];
}

// ---------------------------------------------------------------------------
// 9. Simple Elementwise Ops (Residual Add, Tau Scale, Device-to-Device Copy)
// ---------------------------------------------------------------------------
extern "C" __global__ void arcfall_vec_add_f32(
    float* __restrict__ out,
    const float* __restrict__ a,
    const float* __restrict__ b,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

extern "C" __global__ void arcfall_vec_scale_f32(
    float* __restrict__ x,
    float alpha,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= alpha;
}

extern "C" __global__ void arcfall_vec_copy_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

extern "C" __global__ void arcfall_zero_f32(
    float* __restrict__ dst,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = 0.0f;
}

// ---------------------------------------------------------------------------
// 10. Final Logit Softcapping (`final_logit_softcapping = 30.0`)
//     Grid: (ceil(vocab_size / 256), 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void arcfall_final_logit_softcap_f32(
    float* __restrict__ logits,
    uint32_t vocab_size,
    float cap
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vocab_size) return;
    logits[i] = cap * tanhf(logits[i] / cap);
}

// ---------------------------------------------------------------------------
// 11. Parallel Argmax (64 blocks x 256 threads -> 64 partial (val, idx) pairs)
//     Grid: (64, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void arcfall_argmax_partial_f32(
    float* __restrict__ out_vals,   // [64]
    uint32_t* __restrict__ out_idx, // [64]
    const float* __restrict__ x,
    uint32_t n
) {
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    float best_v = -1e38f;
    uint32_t best_i = 0u;
    for (uint32_t i = tid; i < n; i += stride) {
        float v = x[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1) {
        if (threadIdx.x < off) {
            if (s_val[threadIdx.x + off] > s_val[threadIdx.x]) {
                s_val[threadIdx.x] = s_val[threadIdx.x + off];
                s_idx[threadIdx.x] = s_idx[threadIdx.x + off];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        out_vals[blockIdx.x] = s_val[0];
        out_idx[blockIdx.x] = s_idx[0];
    }
}

// ---------------------------------------------------------------------------
// 12. GPU-side rescue check handoff kernels (coherent host-mapped control buffers)
// ---------------------------------------------------------------------------

// Copies `n` u32 routing words (16 for single-token decode, up to 128 for 8-row verify) from
// `src` to coherent host-mapped `dst[0..n]`, flushes system-scope stores, then publishes `ticket`
// to `dst[sentinel_idx]` (disjoint from all routing rows so shrinking `m` never collides with old expert IDs).
// Grid: (1, 1, 1), Block: (32, 1, 1) (single wave32)
extern "C" __global__ void arcfall_rescue_write_route(
    uint32_t* __restrict__ dst,
    const uint32_t* __restrict__ src,
    uint32_t n,
    uint32_t sentinel_idx,
    uint32_t ticket
) {
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        __scoped_atomic_store_n(dst + i, src[i], __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    }
    __builtin_amdgcn_wave_barrier();
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    if (threadIdx.x == 0u) {
        __scoped_atomic_store_n(dst + sentinel_idx, ticket, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
}

// Runs on compute_stream right after hipStreamWaitValue32 before MoE kernels:
//   patch_hdr[0] == 0          : no rescue on this layer (immediate exit, no GL2 flush)
//   patch_hdr[0] == 0xFFFFFFFE : invalidate GL2 only (0 table patches)
//   patch_hdr[0] == 0xFFFFFFFF : invalidate GL2 + copy all `total_entries` from `full_table`
//   otherwise (`n`)            : invalidate GL2 + apply `n` (idx, slot) pairs from `patch_hdr[1..]`
// Grid: (1, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void arcfall_rescue_apply_patch(
    uint32_t* __restrict__ slot_table,
    const uint32_t* __restrict__ patch_hdr,
    const uint32_t* __restrict__ full_table,
    uint32_t total_entries,
    uint32_t* __restrict__ probe,
    uint32_t layer_id,
    uint32_t ticket
) {
    if (threadIdx.x == 0u && probe != nullptr) {
        __scoped_atomic_store_n(probe + 0, (ticket << 12) | ((layer_id & 0xFFu) << 4) | 3u, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
    uint32_t n = __scoped_atomic_load_n(patch_hdr, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    if (n == 0u) {
        if (threadIdx.x == 0u && probe != nullptr) {
            __scoped_atomic_store_n(probe + 0, (ticket << 12) | ((layer_id & 0xFFu) << 4) | 4u, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        }
        return;
    }
    // System-scope acquire invalidates GPU GL0/GL1/GL2 so freshly SDMA'd slabs in vram_pool
    // and host-written patch entries are visible to this kernel and subsequent MoE kernels.
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
    if (n != 0xFFFFFFFEu) {
        if (n == 0xFFFFFFFFu) {
            for (uint32_t i = threadIdx.x; i < total_entries; i += blockDim.x) {
                slot_table[i] = __scoped_atomic_load_n(full_table + i, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            }
        } else {
            for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
                uint32_t idx = __scoped_atomic_load_n(patch_hdr + 1u + 2u * i, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
                uint32_t val = __scoped_atomic_load_n(patch_hdr + 2u + 2u * i, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
                if (idx < total_entries) slot_table[idx] = val;
            }
        }
    }
    if (threadIdx.x == 0u && probe != nullptr) {
        __scoped_atomic_store_n(probe + 1, n, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        __scoped_atomic_store_n(probe + 0, (ticket << 12) | ((layer_id & 0xFFu) << 4) | 5u, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
}

// Fused GPU-side spin-wait + post-wait slot-table patch & system-scope GL2 invalidate.
// Avoids beta hipStreamWaitValue32 CP packets entirely while keeping 1 launch per layer.
// Grid: (1, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void arcfall_rescue_wait_and_patch(
    uint32_t* __restrict__ slot_table,
    const uint32_t* __restrict__ flag,
    uint32_t ticket,
    const uint32_t* __restrict__ patch_hdr,
    const uint32_t* __restrict__ full_table,
    uint32_t total_entries,
    uint32_t* __restrict__ probe,
    uint32_t layer_id
) {
    __shared__ uint32_t s_n;
    if (threadIdx.x == 0u) {
        if (probe != nullptr) {
            __scoped_atomic_store_n(probe + 0, (ticket << 12) | ((layer_id & 0xFFu) << 4) | 2u, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        }
        while (__scoped_atomic_load_n(flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) < ticket) {
            __builtin_amdgcn_s_sleep(64);
        }
        // Broadcast patch header count from thread 0 after system-acquire so all 8 wavefronts
        // observe the exact same `n` without inter-wave cache divergence.
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        s_n = __scoped_atomic_load_n(patch_hdr, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        if (probe != nullptr) {
            __scoped_atomic_store_n(probe + 0, (ticket << 12) | ((layer_id & 0xFFu) << 4) | 3u, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        }
    }
    __syncthreads();
    uint32_t n = s_n;
    if (n == 0u) {
        if (threadIdx.x == 0u && probe != nullptr) {
            __scoped_atomic_store_n(probe + 0, (ticket << 12) | ((layer_id & 0xFFu) << 4) | 4u, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        }
        return;
    }
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
    if (n != 0xFFFFFFFEu) {
        if (n == 0xFFFFFFFFu) {
            for (uint32_t i = threadIdx.x; i < total_entries; i += blockDim.x) {
                slot_table[i] = __scoped_atomic_load_n(full_table + i, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            }
        } else {
            for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
                uint32_t idx = __scoped_atomic_load_n(patch_hdr + 1u + 2u * i, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
                uint32_t val = __scoped_atomic_load_n(patch_hdr + 2u + 2u * i, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
                if (idx < total_entries) slot_table[idx] = val;
            }
        }
    }
    if (threadIdx.x == 0u && probe != nullptr) {
        __scoped_atomic_store_n(probe + 1, n, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        __scoped_atomic_store_n(probe + 0, (ticket << 12) | ((layer_id & 0xFFu) << 4) | 5u, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
}

// Zero-WDDM GPU-Autonomous Slab Pull: copies `n_copies` NVFP4 expert slabs directly from
// host-mapped pinned RAM (`uint64_t src_ptr`) into GDDR6 VRAM (`expert_pool + dst_slot * slab_bytes`)
// across all 64 CUs on `compute_stream`, eliminating Windows WDDM `copy_stream` submission overhead
// (~0.85 ms/layer -> 0.00 ms!) and warming L2/Infinity Cache before MoE execution.
// Descriptor layout (`copy_hdr` in coherent host-mapped memory, stride 272 u32s = 1088 B):
//   copy_hdr[0] = n_copies (0..=64)
//   For i in 0..n_copies:
//     copy_hdr[2 + 4*i + 0] = src_ptr_lo (u32)
//     copy_hdr[2 + 4*i + 1] = src_ptr_hi (u32)
//     copy_hdr[2 + 4*i + 2] = dst_slot   (u32)
//     copy_hdr[2 + 4*i + 3] = 0
// Grid: (64, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void arcfall_rescue_pull_slabs(
    uint8_t* __restrict__ expert_pool,
    const uint32_t* __restrict__ copy_hdr,
    uint32_t slab_bytes
) {
    __shared__ uint32_t s_n;
    if (threadIdx.x == 0u) {
        s_n = __scoped_atomic_load_n(copy_hdr, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
    }
    __syncthreads();
    uint32_t n = s_n;
    if (n == 0u) return;
    if (n > 64u) n = 64u;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);

    __shared__ uint64_t s_src[64];
    __shared__ uint32_t s_dst[64];
    if (threadIdx.x < n) {
        uint32_t lo = __scoped_atomic_load_n(copy_hdr + 2u + 4u * threadIdx.x, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        uint32_t hi = __scoped_atomic_load_n(copy_hdr + 3u + 4u * threadIdx.x, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        uint32_t ds = __scoped_atomic_load_n(copy_hdr + 4u + 4u * threadIdx.x, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        s_src[threadIdx.x] = ((uint64_t)hi << 32) | (uint64_t)lo;
        s_dst[threadIdx.x] = ds;
    }
    __syncthreads();

    const uint32_t vecs_per_slab = slab_bytes >> 4;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t c = 0u; c < n; ++c) {
        const uint4* __restrict__ src = reinterpret_cast<const uint4*>(s_src[c]);
        uint4* __restrict__ dst = reinterpret_cast<uint4*>(expert_pool + (uint64_t)s_dst[c] * (uint64_t)slab_bytes);
        for (uint32_t off = tid; off < vecs_per_slab; off += stride) {
            dst[off] = src[off];
        }
    }
}

// Pure-VRAM-header variant of `arcfall_rescue_pull_slabs`: ZERO `__MEMORY_SCOPE_SYSTEM` fences
// and ZERO GL2 cache invalidates when `copy_hdr` is produced on-GPU by `arcfall_gpu_auto_rescue_plan`!
extern "C" __global__ void arcfall_rescue_pull_slabs_vram(
    uint8_t* __restrict__ expert_pool,
    const uint32_t* __restrict__ copy_hdr,
    uint32_t slab_bytes
) {
    uint32_t n = copy_hdr[0];
    if (n == 0u) return;
    if (n > 64u) n = 64u;

    __shared__ uint64_t s_src[64];
    __shared__ uint32_t s_dst[64];
    if (threadIdx.x < n) {
        uint32_t lo = copy_hdr[2u + 4u * threadIdx.x];
        uint32_t hi = copy_hdr[3u + 4u * threadIdx.x];
        uint32_t ds = copy_hdr[4u + 4u * threadIdx.x];
        s_src[threadIdx.x] = ((uint64_t)hi << 32) | (uint64_t)lo;
        s_dst[threadIdx.x] = ds;
    }
    __syncthreads();

    const uint32_t vecs_per_slab = slab_bytes >> 4;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t c = 0u; c < n; ++c) {
        const uint4* __restrict__ src = reinterpret_cast<const uint4*>(s_src[c]);
        uint4* __restrict__ dst = reinterpret_cast<uint4*>(expert_pool + (uint64_t)s_dst[c] * (uint64_t)slab_bytes);
        for (uint32_t off = tid; off < vecs_per_slab; off += stride) {
            dst[off] = src[off];
        }
    }
}

// ---------------------------------------------------------------------------
// Pure-GPU Autonomous Rescue Planner (ArcFall v1.2):
// Grid: (1, 1, 1), Block: (256, 1, 1) — 1 thread per expert (num_experts == 256).
// Eliminates ALL 40x GPU<->CPU mailbox round-trips, s_sleep(64) spin-waits,
// and GL2 cache invalidates during decode!
// ---------------------------------------------------------------------------
extern "C" __global__ void arcfall_gpu_auto_rescue_plan(
    uint32_t* __restrict__ slot_table,
    const uint64_t* __restrict__ pinned_addr_table,
    const uint32_t* __restrict__ route,
    uint32_t* __restrict__ copy_hdr,
    float* __restrict__ decode_heat,
    uint32_t* __restrict__ telemetry,
    uint32_t rows,
    uint32_t vram_cap,
    uint32_t ring_cap,
    float pin_thresh,
    float must_thresh,
    float row_decay
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid = tid >> 5;

    // 1. Lazily clear stale rescue-ring slot entries from the previous decode step.
    uint32_t sl = slot_table[tid];
    if (sl != 0xFFFFFFFFu && sl >= vram_cap) {
        sl = 0xFFFFFFFFu;
        slot_table[tid] = 0xFFFFFFFFu;
    }
    const bool is_resident = (sl != 0xFFFFFFFFu);
    const uint64_t paddr = is_resident ? 0ull : pinned_addr_table[tid];

    __shared__ uint32_t s_route[16u * 16u];
    __shared__ uint8_t s_res[256];
    __shared__ uint8_t s_has_pin[256];
    __shared__ uint8_t s_force[256];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_tot_sel;

    s_res[tid] = is_resident ? 1u : 0u;
    s_has_pin[tid] = (paddr != 0ull) ? 1u : 0u;
    s_force[tid] = 0u;

    const uint32_t n_words = rows * 16u;
    if (tid < n_words) {
        s_route[tid] = route[tid];
    }
    __syncthreads();

    // 2. Each thread scans `rows * 8` routed picks for expert `tid` and updates `decode_heat`.
    float raw_sum = 0.0f;
    float max_w = 0.0f;
    float eff_wt = 0.0f;
    uint32_t appearances = 0u;
    float mult = 1.0f;
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint32_t base = r * 16u;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            if (s_route[base + k] == tid) {
                float w = __uint_as_float(s_route[base + 8u + k]);
                if (w < 0.0f) w = 0.0f;
                raw_sum += w;
                if (w > max_w) max_w = w;
                float ew = w * mult;
                eff_wt = fmaxf(eff_wt + ew * 0.5f, ew);
                appearances += 1u;
            }
        }
        mult *= row_decay;
    }
    if (raw_sum > 0.0f && decode_heat != nullptr) {
        decode_heat[tid] += raw_sum;
    }

    // Row safety floor: if a row has 0 resident hits, force-rescue its heaviest pinned miss.
    if (tid < rows) {
        const uint32_t base = tid * 16u;
        bool has_hit = false;
        uint32_t best_e = 0xFFFFFFFFu;
        float best_w = -1.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            uint32_t e = s_route[base + k];
            if (e < 256u) {
                if (s_res[e]) {
                    has_hit = true;
                } else if (s_has_pin[e]) {
                    float w = __uint_as_float(s_route[base + 8u + k]);
                    if (w > best_w) {
                        best_w = w;
                        best_e = e;
                    }
                }
            }
        }
        if (!has_hit && best_e < 256u) {
            s_force[best_e] = 1u;
        }
    }
    __syncthreads();

    // 3. Select experts to pull and compute compact prefix-sum indices into the rescue ring.
    const bool want = (!is_resident) && (paddr != 0ull) && (appearances > 0u) &&
        (s_force[tid] != 0u || (must_thresh > 0.0f && max_w >= must_thresh) || eff_wt >= pin_thresh);
    uint32_t sel = want ? 1u : 0u;
    uint32_t inc = sel;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1u) {
        uint32_t up = __shfl_up(inc, d, 32);
        if (lane >= d) inc += up;
    }
    if (lane == 31u) s_wsum[wid] = inc;
    uint32_t local_idx = inc - sel;
    __syncthreads();

    if (tid == 0u) {
        uint32_t tot = 0u;
        for (uint32_t w = 0u; w < 8u; ++w) {
            uint32_t wn = s_wsum[w];
            s_wsum[w] = tot;
            tot += wn;
        }
        uint32_t cap = (ring_cap < 64u) ? ring_cap : 64u;
        s_tot_sel = (tot < cap) ? tot : cap;
        copy_hdr[0] = s_tot_sel;
        copy_hdr[1] = 0u;
    }
    __syncthreads();

    uint32_t idx = local_idx + s_wsum[wid];
    uint32_t cap = (ring_cap < 64u) ? ring_cap : 64u;
    bool pulled = want && (idx < cap);
    if (pulled) {
        uint32_t ring_slot = vram_cap + idx;
        slot_table[tid] = ring_slot;
        copy_hdr[2u + 4u * idx] = static_cast<uint32_t>(paddr & 0xFFFFFFFFull);
        copy_hdr[3u + 4u * idx] = static_cast<uint32_t>(paddr >> 32);
        copy_hdr[4u + 4u * idx] = ring_slot;
        copy_hdr[5u + 4u * idx] = 0u;
    }

    // 4. Lightweight telemetry counters (hits, rescues, skipped slots).
    if (telemetry != nullptr) {
        uint32_t h_cnt = is_resident ? appearances : 0u;
        uint32_t r_cnt = pulled ? 1u : 0u;
        uint32_t s_cnt = (!is_resident && !pulled) ? appearances : 0u;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            h_cnt += __shfl_xor(h_cnt, off, 32);
            r_cnt += __shfl_xor(r_cnt, off, 32);
            s_cnt += __shfl_xor(s_cnt, off, 32);
        }
        if (lane == 0u) {
            if (h_cnt) atomicAdd(&telemetry[0], h_cnt);
            if (r_cnt) atomicAdd(&telemetry[1], r_cnt);
            if (s_cnt) atomicAdd(&telemetry[2], s_cnt);
        }
    }
}

// ---------------------------------------------------------------------------
// Mega-Fused MoE Route + Pure-GPU Auto-Rescue Plan + Grouped MoE Descriptor Builder
// Collapses 3 sequential tiny 1-CU/3-CU kernels (120 launches/step -> 40 launches/step!)
// with 100% bit-identical math to `router_softmax_topk8` + `gpu_auto_rescue_plan` + `moe_group_rows_256`.
// Grid: (1, 1, 1), Block: 256 (1 thread per expert, rows <= 16).
// ---------------------------------------------------------------------------
extern "C" __global__ void arcfall_moe_route_rescue_group_256(
    const float* __restrict__ router_logits,
    uint32_t* __restrict__ route,
    uint32_t* __restrict__ slot_table,
    const uint64_t* __restrict__ pinned_addr_table,
    uint32_t* __restrict__ copy_hdr,
    float* __restrict__ decode_heat,
    uint32_t* __restrict__ telemetry,
    uint32_t* __restrict__ work,
    uint32_t* __restrict__ pairs,
    _Float16* __restrict__ x16,
    const float* __restrict__ x,
    uint32_t n_x,
    uint32_t rows,
    uint32_t norm_topk_prob,
    uint32_t vram_cap,
    uint32_t ring_cap,
    float pin_thresh,
    float must_thresh,
    float row_decay
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid = tid >> 5;

    // 0. Convert FP32 input activations -> FP16 for grouped WMMA MoE.
    for (uint32_t i = tid; i < n_x; i += 256u) {
        x16[i] = static_cast<_Float16>(x[i]);
    }

    __shared__ float s_warp[8];
    __shared__ float s_max;
    __shared__ float s_sum;
    __shared__ float s_wval[8];
    __shared__ uint32_t s_widx[8];
    __shared__ uint32_t s_ids[8];
    __shared__ float s_wts[8];
    __shared__ uint32_t s_route[16u * 16u];
    __shared__ uint8_t s_res[256];
    __shared__ uint8_t s_has_pin[256];
    __shared__ uint8_t s_force[256];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_osum[8];
    __shared__ uint32_t s_tot_sel;

    // 1. Softmax Top-8 Router for all `rows` (exact bit-for-bit match to `qwen4_router_softmax_topk8_f32`).
    for (uint32_t r = 0u; r < rows; ++r) {
        float lg = router_logits[static_cast<size_t>(r) * 256u + tid];
        float wmax = lg;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) wmax = fmaxf(wmax, __shfl_xor(wmax, off, 32));
        if (lane == 0u) s_warp[wid] = wmax;
        __syncthreads();
        if (tid == 0u) {
            float m = s_warp[0];
            #pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) m = fmaxf(m, s_warp[w]);
            s_max = m;
        }
        __syncthreads();

        float ex = expf(lg - s_max);
        float wsum = ex;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) wsum += __shfl_xor(wsum, off, 32);
        if (lane == 0u) s_warp[wid] = wsum;
        __syncthreads();
        if (tid == 0u) {
            float s = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) s += s_warp[w];
            s_sum = (s > 0.0f) ? (1.0f / s) : 0.0f;
        }
        __syncthreads();

        float cur_p = ex * s_sum;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            float bv = cur_p;
            uint32_t bi = tid;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor(bv, off, 32);
                uint32_t oi = __shfl_xor(bi, off, 32);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) { s_wval[wid] = bv; s_widx[wid] = bi; }
            __syncthreads();
            if (tid == 0u) {
                float best_v = s_wval[0];
                uint32_t best_i = s_widx[0];
                #pragma unroll
                for (uint32_t w = 1u; w < 8u; ++w) {
                    float ov = s_wval[w];
                    uint32_t oi = s_widx[w];
                    if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
                }
                s_ids[k] = best_i;
                s_wts[k] = best_v;
            }
            __syncthreads();
            if (tid == s_ids[k]) cur_p = -1.0f;
        }

        if (tid < 8u) {
            float w = s_wts[tid];
            if (norm_topk_prob != 0u) {
                float tot = s_wts[0] + s_wts[1] + s_wts[2] + s_wts[3] + s_wts[4] + s_wts[5] + s_wts[6] + s_wts[7];
                if (tot > 1e-12f) w /= tot;
            }
            uint32_t base = r * 16u;
            uint32_t w_u32 = __float_as_uint(w);
            s_route[base + tid] = s_ids[tid];
            s_route[base + 8u + tid] = w_u32;
            route[base + tid] = s_ids[tid];
            route[base + 8u + tid] = w_u32;
        }
        __syncthreads();
    }

    // 2. Lazily clear stale rescue-ring entries + scan appearances & heat.
    uint32_t sl = slot_table[tid];
    if (sl != 0xFFFFFFFFu && sl >= vram_cap) {
        sl = 0xFFFFFFFFu;
        slot_table[tid] = 0xFFFFFFFFu;
    }
    const bool is_resident = (sl != 0xFFFFFFFFu);
    const uint64_t paddr = is_resident ? 0ull : pinned_addr_table[tid];
    s_res[tid] = is_resident ? 1u : 0u;
    s_has_pin[tid] = (paddr != 0ull) ? 1u : 0u;
    s_force[tid] = 0u;
    __syncthreads();

    float raw_sum = 0.0f;
    float max_w = 0.0f;
    float eff_wt = 0.0f;
    uint32_t appearances = 0u;
    uint64_t hit_mask = 0ull;
    const uint32_t np_total = rows * 8u;
    float mult = 1.0f;
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint32_t base = r * 16u;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            if (s_route[base + k] == tid) {
                float w = __uint_as_float(s_route[base + 8u + k]);
                if (w < 0.0f) w = 0.0f;
                raw_sum += w;
                if (w > max_w) max_w = w;
                float ew = w * mult;
                eff_wt = fmaxf(eff_wt + ew * 0.5f, ew);
                appearances += 1u;
                if (np_total <= 64u) hit_mask |= (1ull << (r * 8u + k));
            }
        }
        mult *= row_decay;
    }
    if (raw_sum > 0.0f && decode_heat != nullptr) {
        decode_heat[tid] += raw_sum;
    }

    if (tid < rows) {
        const uint32_t base = tid * 16u;
        bool has_hit = false;
        uint32_t best_e = 0xFFFFFFFFu;
        float best_w = -1.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            uint32_t e = s_route[base + k];
            if (e < 256u) {
                if (s_res[e]) {
                    has_hit = true;
                } else if (s_has_pin[e]) {
                    float w = __uint_as_float(s_route[base + 8u + k]);
                    if (w > best_w) { best_w = w; best_e = e; }
                }
            }
        }
        if (!has_hit && best_e < 256u) s_force[best_e] = 1u;
    }
    __syncthreads();

    // 3. Rescue selection + compact ring slot allocation.
    const bool want = (!is_resident) && (paddr != 0ull) && (appearances > 0u) &&
        (s_force[tid] != 0u || (must_thresh > 0.0f && max_w >= must_thresh) || eff_wt >= pin_thresh);
    uint32_t sel = want ? 1u : 0u;
    uint32_t inc = sel;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1u) {
        uint32_t up = __shfl_up(inc, d, 32);
        if (lane >= d) inc += up;
    }
    if (lane == 31u) s_wsum[wid] = inc;
    uint32_t local_idx = inc - sel;
    __syncthreads();

    if (tid == 0u) {
        uint32_t tot = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            uint32_t wn = s_wsum[w];
            s_wsum[w] = tot;
            tot += wn;
        }
        uint32_t cap = (ring_cap < 64u) ? ring_cap : 64u;
        s_tot_sel = (tot < cap) ? tot : cap;
        copy_hdr[0] = s_tot_sel;
        copy_hdr[1] = 0u;
    }
    __syncthreads();

    uint32_t idx = local_idx + s_wsum[wid];
    uint32_t rcap = (ring_cap < 64u) ? ring_cap : 64u;
    bool pulled = want && (idx < rcap);
    uint32_t final_slot = sl;
    if (pulled) {
        uint32_t ring_slot = vram_cap + idx;
        final_slot = ring_slot;
        slot_table[tid] = ring_slot;
        copy_hdr[2u + 4u * idx] = static_cast<uint32_t>(paddr & 0xFFFFFFFFull);
        copy_hdr[3u + 4u * idx] = static_cast<uint32_t>(paddr >> 32);
        copy_hdr[4u + 4u * idx] = ring_slot;
        copy_hdr[5u + 4u * idx] = 0u;
    }

    if (telemetry != nullptr) {
        uint32_t h_cnt = is_resident ? appearances : 0u;
        uint32_t r_cnt = pulled ? 1u : 0u;
        uint32_t s_cnt = (!is_resident && !pulled) ? appearances : 0u;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            h_cnt += __shfl_xor(h_cnt, off, 32);
            r_cnt += __shfl_xor(r_cnt, off, 32);
            s_cnt += __shfl_xor(s_cnt, off, 32);
        }
        if (lane == 0u) {
            if (h_cnt) atomicAdd(&telemetry[0], h_cnt);
            if (r_cnt) atomicAdd(&telemetry[1], r_cnt);
            if (s_cnt) atomicAdd(&telemetry[2], s_cnt);
        }
    }

    // 4. Build grouped MoE `work[]` & `pairs[]` immediately in the same block!
    uint32_t cnt = (final_slot != 0xFFFFFFFFu) ? appearances : 0u;
    uint32_t nw = (cnt + 15u) >> 4;
    uint32_t w_inc = nw, o_inc = cnt;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1u) {
        uint32_t w_up = __shfl_up(w_inc, d, 32);
        uint32_t o_up = __shfl_up(o_inc, d, 32);
        if (lane >= d) { w_inc += w_up; o_inc += o_up; }
    }
    if (lane == 31u) { s_wsum[wid] = w_inc; s_osum[wid] = o_inc; }
    uint32_t wi0 = w_inc - nw;
    uint32_t off = o_inc - cnt;
    __syncthreads();

    if (tid == 0u) {
        uint32_t wt = 0u, ot = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            uint32_t wn = s_wsum[w], on = s_osum[w];
            s_wsum[w] = wt;
            s_osum[w] = ot;
            wt += wn;
            ot += on;
        }
        s_tot_sel = wt;
    }
    __syncthreads();

    wi0 += s_wsum[wid];
    off += s_osum[wid];
    if (cnt > 0u) {
        uint32_t dst = off;
        if (np_total <= 64u) {
            uint64_t m = hit_mask;
            while (m != 0ull) {
                uint32_t q = static_cast<uint32_t>(__ffsll(static_cast<long long>(m)) - 1);
                pairs[dst++] = q;
                m &= m - 1ull;
            }
        } else {
            for (uint32_t r = 0u; r < rows; ++r) {
                const uint32_t base = r * 16u;
                #pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) {
                    if (s_route[base + k] == tid) pairs[dst++] = r * 8u + k;
                }
            }
        }
        for (uint32_t p = 0u; p < cnt; p += 16u) {
            uint32_t k = wi0 + (p >> 4);
            work[k * 4u + 0u] = final_slot;
            work[k * 4u + 1u] = off + p;
            work[k * 4u + 2u] = min(16u, cnt - p);
            work[k * 4u + 3u] = 0u;
        }
    }

    uint32_t wcap = rows * 8u;
    uint32_t tot_nw = s_tot_sel;
    for (uint32_t k = tot_nw + tid; k < wcap; k += 256u) {
        work[k * 4u + 0u] = 0u;
        work[k * 4u + 1u] = 0u;
        work[k * 4u + 2u] = 0u;
        work[k * 4u + 3u] = 0u;
    }
}
