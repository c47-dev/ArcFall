# ArcFall v1.1 (Qwen4-35B-A3B-NVFP4) Architectural & Kernel Deep-Dive

This document summarizes the engine architecture, RDNA 4 (`gfx1201`) HIP kernels, and Windows WDDM hardware findings behind **ArcFall v1.1 (Opt v14)** on **AMD Radeon RX 9070 XT 16 GB + 32 GB DDR5 RAM (Windows 11)**.

---

## 1. Why ArcFall Exists (Core Differences vs vLLM / llama.cpp / SGLang)

Running a 35B MoE model (`Qwen4-35B-A3B-NVFP4`) at 200K context on a 16 GB VRAM consumer GPU hits a structural wall:
- **Total working set**: `16.91 GiB` (10,240 NVFP4 MoE experts across 40 layers) + `1.97 GiB` (FP8 dense weights + Q4_0 group-32 `lm_head`) + `2.06 GiB` (212K paged QSA KV cache) + `1.40 GiB` (3072-row scratch arena) + `0.81 GiB` (native MTP head) ≈ **`23.1 GiB`** — exceeding 16 GB VRAM by ~7 GiB.
- **Why standard engines stall**:
  - `llama.cpp` / `ik_llama.cpp` offload whole MoE layers statically to CPU RAM or rely on GGUF re-quantization (losing NVFP4 fidelity and falling back to CPU AVX/AMX compute for offloaded layers).
  - `vLLM` / `SGLang` assume 100% resident weights in VRAM and cannot dynamically page individual MoE experts per token.
- **ArcFall's 3-Tier Adaptive Architecture (Derived from SmallTide's TideLM)**:
  - **Zero GGUF re-quantization for MoE experts**: Consumes native NVFP4 expert slabs (`1.691 MiB` each) and FP8 dense weights directly, with a **Q4_0 group-32 `lm_head`** (`286 MiB` vs `508 MiB` FP8 — `1.78×` less bandwidth across all 3 calls/step and `+222 MiB` VRAM reclaimed for hot experts).
  - **Expert-granularity paging**: Keeps the hottest **3,724 experts (`6.3 GiB`)** resident in **Tier-0a VRAM**, puts a `64`-slot **Tier-0b Rescue Ring** in the same contiguous `expert_pool` buffer, holds the remaining **6,516 experts in Tier-1 Host RAM** (**7.0 GiB host-mapped pinned = 4,237 zero-copy experts** + pageable overflow -> **0 NVMe disk reads**), and executes all routed experts through a single GPU `slot_table[256]` indirection!
  - **OS VRAM-Pressure Aware**: Monitors Windows DXGI/D3DKMT resident budgets (`12.89 / 13.59 GiB`, `0` shrinks) so allocations never silently spill into slow shared system memory.
  - **Direct RDNA 4 `.hsaco` Kernels**: Hand-written HIP kernels targeting `gfx1201` Wave32 + FP16 & Per-Block-64 FP8×FP8 WMMA (`195 TFLOPS`), bypassing rocBLAS/MIOpen overhead completely.

---

## 2. Qwen4-35B-A3B Hybrid Architecture Anatomy

| Component | Count / Spec | Engine Optimization Applied |
| :--- | :--- | :--- |
| **Hyper-Connections (HC)** | 4 parallel hidden streams (`C=4, H=2048`) | Fused `hc_up_mix_reduce` (prefill WMMA + decode 4 KB LDS), fused `moe_post_hc_inject` (+ next `hc_norm`) |
| **Gated DeltaNet (GDN)** | 30 of 40 layers (3:1 ratio), O(1) fixed recurrent state | **Chunkwise Parallel WY-Representation WMMA (`C=32`)**, register-resident `st_float8 S[8]` (0 LDS/barriers), out-of-place `conv1d_silu` race fix |
| **Qwen Sparse Attention (QSA)** | 10 of 40 layers (every 4th layer), 4-tok compressed group indexer, top-512 groups (`2,048` active keys) | 4 KB LDS 256-group WMMA indexer + **2-Row Exact Sparse Union QSA Attention** (≤32 KB LDS, 100% WMMA utilization) |
| **Per-Layer Embeddings (PLE)** | Layer-1 n-gram lookup from safetensors (`512 MiB` RAM cache) | Direct zero-copy safetensors mmap + dilated conv history rollback |
| **Native MTP Head** | 1× QSA + 256 NVFP4 experts (`0.77 GiB` VRAM) | Built directly into the base checkpoint; **`K=2` (`rows=3`)** beats DFlash2 (`rows=7`) by +24–54% on 16 GB paged GPUs |

---

## 3. Critical Hardware & OS Physics Discovered

### 3.1 The Windows WDDM Double-Cliff (Why Stock Paged Decode Plateaued at 33 tok/s)
1. **Cliff #1 — `compute_stream` Host-Sync Wall (~22 ms/step)**:
   - Stock Qwen4 synced the GPU on every single one of the 40 layers to read back `sc.route` (256 B) on CPU before deciding which off-card experts to DMA. On Windows WDDM, 40 command-buffer flushes + host round-trips cost ~`0.55 ms × 40 = 22 ms`.
   - **Solved by P0 GPU-Autonomous Rescue Mailbox**: Submit all 40 layers + `lm_head` in **one single unbroken WDDM batch** using coherent host-mapped memory (`alloc_host_signal`), `smalltide_rescue_write_route`, and `smalltide_rescue_wait_and_patch` (spinning in `s_sleep(64)`). `compute_stream` WDDM overhead dropped to **0 ms** (`gpu_wait = 15.3–17.5 ms`).
2. **Cliff #2 — Hidden `copy_stream` SDMA Submission Floor (~0.85–0.94 ms/layer = 37–41 ms/step)**:
   - Microsecond telemetry (`SMALLTIDE_MAILBOX_DIAG=1`) exposed a shocking second Windows WDDM cliff: transferring **1 slab** on `copy_stream` (`hipMemcpyHtoDAsync` + `hipEventRecord`) took `~0.85 ms/layer`, almost identical to transferring **11 slabs** (`~0.94 ms/layer`)!
   - **Solved by P0 Zero-WDDM 64-CU GPU-Pull (`smalltide_rescue_pull_slabs`)**:
     - Allocated all 4.6 GiB of Tier-1a Pinned RAM (`2,724` experts) with `HIP_HOST_MALLOC_PORTABLE | HIP_HOST_MALLOC_MAPPED` (`alloc_host_mapped`) so every slab has a direct 64-bit GPU virtual address.
     - Launched `smalltide_rescue_pull_slabs` (`grid=(64,1,1), block=(256,1,1)` = 16,384 threads across all 64 CUs) on `compute_stream` right after `smalltide_rescue_wait_and_patch`.
     - **Result**: **`dma_wait = 0.0 ms`** (zero `copy_stream` calls, zero `hipMemcpyHtoDAsync`, zero WDDM kernel transitions!), achieving **46.1–47.8 GB/s** sustained over PCIe 5.0 x16 (**nearly 3× faster** than Windows WDDM SDMA `16.5 GB/s`), and leaving freshly pulled experts **hot in the 64 MB Infinity Cache** 1 µs before MoE runs!

### 3.2 Windows WDDM Pinned RAM & Resident VRAM Cliffs
- **Pinned RAM Cliff (`7,168 MiB` exact ceiling on 32 GB Windows 11)**: Allocating `8,192–10,240 MiB` of page-locked pinned RAM on AMD Windows WDDM triggers `hipError_t=719`. **`ARCFALL_EXPERT_RAM_PINNED_MB=7168`** (7.0 GiB = 4,237 zero-copy pinned experts) + pageable overflow is 100% rock-solid, keeps `disk_reads = 0`, and collapses decode `dma_sub` CPU staging from `2.5 ms → 0.0–0.1 ms`.
- **VRAM Residency Sweet Spot (`12.89 / 13.59 GiB`)**: Reclaiming `222 MiB` via Q4_0 group-32 `lm_head` lets **`ARCFALL_EXPERT_VRAM_MB=6300`** (`3,724` resident experts + `64` rescue ring) + pre-allocated `212,992`-token KV pool (`2.06 GiB`) + `3072`-row scratch (`1.40 GiB`) sit safely at `12.89 / 13.59 GiB` (`0` pressure shrinks, `0` WDDM paging).

### 3.3 Bugs & Dead-Ends Discovered (Saved Future Engineers Weeks!)
1. **Upstream GPU Data Race in `smalltide_qwen4_gdn_conv1d_silu_prefill_f32`**: Wrote `out` in-place into `sc.gdn_qkv` while reading `x[r0-3..r0-1]` across 64-row block boundaries. Fixed with zero-extra-VRAM out-of-place `sc.gdn_qkv_out` in `scratch_arena` Group 3.
2. **FP16 Subnormal Underflow in `qsa_attn_split_f32`**: Folding `vscale (~3e-6)` into FP16 `s_p` underflowed to zero at 100K+ context. Fixed via `__shfl(vscale, kr, 32)` multiplied in FP32 onto `vv`.
3. **Dynamic Per-Row FP8×FP8 WMMA Activation Quantization**: 0 speedup and caused 100K prose drift — replaced in v1.1 by **Per-Block-64 Lossless FP8×FP8 WMMA LDS** (`4,007–4,221 tok/s`, 100% crisp!).
4. **`SKIP_D2H >= 1` at 10K–200K on 16 GB VRAM**: Skipping D2H rescue on 24–40 layers caused repetition loops. **P0 GPU-Pull + Q4_0 `lm_head` + 6.3 GB VRAM + 7 GB Pinned** reaches **`104.5–122.1 tok/s` WITH all 40 layers rescued (`SKIP_D2H=0`)**!
5. **Zen 5 AVX-512-VNNI CPU MoE Doorbell & Zero-Copy Direct PCIe WMMA2 MoE**: Both implemented and verified, but CPU DDR5 bandwidth (`60.6–82.5 tok/s`) and strided 1024B PCIe warp reads (`18.8–25.8 ms`) were slower than sequential `rescue_pull_slabs` (`13.2–13.9 ms`); both remain opt-in (`ARCFALL_DOORBELL=1`, `ARCFALL_ZERO_COPY_MOE=1`).
6. **Multi-Branch `__shared__` Accumulation in `hipcc`**: Placing two large `__shared__` structs in separate `if` branches of one `__global__` function caused `hipcc` to sum both (`72,484 > 65,536 B`). Extracting `smalltide_qwen4_qsa_attn_2row_f32` into its own `__global__` kernel reduced LDS to ≤32 KB (2 full blocks/CU).

---

## 4. Key Files Map (`ArcFall v1.1`)

| File | Key Changes |
| :--- | :--- |
| `crates/arcfall-backend-hip/kernels/core_ops.hip` | **Q4_0 group-32 `lm_head` (`smalltide_gemv_q4_0_rows_f32`, 2× unrolled `-8·sum(x)`)**, 8-rows/block Interleave-2 FP8 GEMV, templated `<2u>/<3u>/<4u>` multi-row GEMV |
| `crates/arcfall-backend-hip/kernels/inkling2_ops.hip` | 64-CU `smalltide_rescue_pull_slabs` Zero-WDDM GPU-Pull kernel (`47+ GB/s` PCIe 5.0) |
| `crates/arcfall-backend-hip/kernels/prefill_ops.hip` | **Per-Block-64 Lossless FP8×FP8 WMMA LDS (`smalltide_f32_to_fp8_blk64` + `smalltide_gemm_fp8_rows_wmma_fp8_lds`, 195 TFLOPS)**, **Direct-to-FP16 `wmma_nvfp4_frag`** (`v_perm_b32` + `v_pk_mul_f16`), opt-in Zero-Copy PCIe WMMA2 MoE |
| `crates/arcfall-backend-hip/kernels/qwen4_ops.hip` | Chunkwise WY WMMA GDN (`C=32`), 4 KB LDS 256-group QSA indexer, **2-Row Exact Sparse Union QSA Attention** (`≤32 KB` LDS), fused `hc_up_mix_reduce_prefill` & decode HC, fused `moe_post_hc_inject`, fused `gdn_conv1d_silu_gate`, batched `gdn_rollback_batch` & `qsa_rollback_batch`, opt-in Doorbell kernels |
| `crates/arcfall-backend-hip/src/backend.rs` | O(1) `RwLock<Vec<Option<...>>>` handle tables, zero-lock `launch_raw`, cached `HotEnvFlags`, dispatchers for all v1.1 kernels |
| `crates/arcfall-backend-hip/src/ffi.rs` | FFI symbol bindings for all HIP kernels |
| `crates/arcfall-core/src/backend.rs` | `ComputeBackend` trait definitions including `gemm_q4_0_rows`, `rescue_pull_slabs`, `qwen4_moe_post_hc_inject`, batched rollbacks |
| `crates/arcfall-tide/src/cpu_moe.rs` | Opt-in Zen 5 AVX-512-VNNI CPU MoE Doorbell coordinator (`ARCFALL_DOORBELL=1`) |
| `crates/arcfall-qwen4/src/weights.rs` | Parallel Q4_0 group-32 `lm_head` quantizer & loader (`DensePrecision::Q4`) |
| `crates/arcfall-qwen4/src/pager.rs` | 4-tier balanced Pinned RAM (`7168 MiB`) + **P0 GPU-Autonomous Rescue Mailbox** + **64-CU GPU-Pull** + **Speculative Row-Decay** + isolated `decode_heat` batched hot-swap (`96/8`) |
| `crates/arcfall-qwen4/src/forward.rs` | Out-of-place `gdn_qkv_out` race fix, P0 Mailbox integration, fused `moe_post_hc_inject` dispatch |
| `crates/arcfall-qwen4/src/mtp.rs` | Native MTP `K=2` drafter, bit-exact KV-sync dead-work skip, fused `moe_post_hc_inject` |
| `crates/arcfall-qwen4/src/state.rs` | Scratch Arena Aliasing (`PREFILL_CHUNK=3072`), `gdn_qkv_out`, coherent rollback descriptors |
| `crates/arcfall-cli/src/main.rs` | Zero-config `arcfall start/stop/status/pack` CLI with baked-in v1.1 RX 9070 XT defaults |
