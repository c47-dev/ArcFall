# ArcFall — Local Qwen4-35B-A3B Serving Engine for AMD RX 9070 XT (16 GB)

**ArcFall v1.1 (Opt v14)** delivers **4,007.6–4,221.7 tok/s prefill** and **104.5–113.6 tok/s decode** (up to **122.14 tok/s** @ 100K) on **Qwen4-35B-A3B-NVFP4** across **10K–200K context windows** with **zero SSD reads during inference (`disk_reads = 0`)** on a consumer **Windows 11 AMD Radeon RX 9070 XT (16 GB VRAM) + 32 GB DDR5 RAM** PC — outperforming upstream **SmallTide v0.4.4** by **5.5× on prefill and +62–135% on decode**, beating **Strata 0.1.97** by **1.9× on 100K prefill (`24.1s` vs `45.9s` TTFT)** while **matching/beating Strata's decode speed even at 200K context (`113.5 tok/s`)**, and launching with a single Ollama-style command (`arcfall start`) with zero `.env` configuration files.

---

## One-Click Quickstart (Ollama-Style)

No `.env` files, no flag tuning, no multi-model bloat. Optimal RX 9070 XT 16 GB + 32 GB RAM settings are baked directly into `arcfall.exe`:

```powershell
# 1. Start the OpenAI-compatible API server on http://127.0.0.1:8000
.\arcfall.cmd start

# 2. Check live server health
.\arcfall.cmd status

# 3. Stop the server
.\arcfall.cmd stop
```

Connect **Open WebUI, Continue, Cline, Cursor, Cherry Studio, AnythingLLM**, or any OpenAI SDK client:

- **Base URL**: `http://127.0.0.1:8000/v1`
- **Model**: `qwen4-35b-a3b`
- **API Key**: `arcfall` (any non-empty string)
- **Live Request History Portal**: `http://127.0.0.1:8000/requests`

> First-time setup (build from source, download Qwen4-35B-A3B-NVFP4, pack `.stide` weights): see [docs/STARTUP_GUIDE.md](docs/STARTUP_GUIDE.md).

---

## Verified Benchmarks (Windows 11, RX 9070 XT 16 GB + 32 GB DDR5)

All benchmarks run cold (`cached=0`, `OSL=256`, `temp=0.6`, `disk_reads=0`) via [`benchmarks/bench_context.mjs`](benchmarks/bench_context.mjs).

### 1. ArcFall v1.1 (Opt v14, Zero-Config `arcfall start`) — 10K to 200K Context

| Context | Prompt Tokens | TTFT | Prefill Speed | Decode Speed | `draft` / `verify` | Disk Reads | Skip % |
|---|---:|---:|---:|---:|---:|---:|---:|
| **10K** | 10,230 | **2.44 s** | **4,186.4 tok/s** | **104.52 tok/s** | 2.92 / 14.92 ms | **0** | 2.53% |
| **100K** | 101,898 | **24.14 s** | **4,221.7 tok/s** | **113.62 tok/s** *(peak 122.14)* | 3.00 / 13.59 ms | **0** | 2.90% |
| **150K** | 153,213 | **37.21 s** | **4,117.4 tok/s** | **107.89 tok/s** | 3.08 / 13.54 ms | **0** | 3.65% |
| **200K** | 204,328 | **50.99 s** | **4,007.6 tok/s** | **113.50 tok/s** | 3.17 / 13.86 ms | **0** | 4.17% |

Full raw JSON: [`benchmarks/results/benchmark_arcfall_v1.1.json`](benchmarks/results/benchmark_arcfall_v1.1.json)

### 2. Dec 2026 Cross-Engine Shootout (Direct Data Sources)

| Engine | Quant | 10K Prefill / Decode | 100K Prefill (TTFT) / Decode | 200K Prefill / Decode | Data Source |
|---|---|---|---|---|---|
| **ArcFall v1.1 (Opt v14)** 🏆 | NVFP4 + Q4 LM-Head | **4,186.4** / **104.5 tok/s** | **4,221.7 (24.1s)** / **113.6 tok/s** *(peak 122.1)* | **4,007.6 (51.0s)** / **113.5 tok/s** | Local Win 11 · [`benchmark_arcfall_v1.1.json`](benchmarks/results/benchmark_arcfall_v1.1.json) |
| **ArcFall v1.0 (Opt v13)** | NVFP4 + FP8 LM-Head | 3,784.5 / 90.7 tok/s | 3,750.0 (27.2s) / 92.1 tok/s | 3,544.9 (57.6s) / 93.7 tok/s | Local Win 11 · [`benchmark_arcfall_v1.0_opt_v13.json`](benchmarks/results/benchmark_arcfall_v1.0_opt_v13.json) |
| **Strata 0.1.97** (Dec 29) | UD-Q4_K_XL | 1,926.7 / 86.2 tok/s | 2,216.0 (45.9s) / 112.3 tok/s | — | Local Win 11 · [`benchmark_strata_0197.json`](benchmarks/results/benchmark_strata_0197.json) |
| **SmallTide v0.4.4** (Dec 27) | NVFP4 | 790.1 / 44.4 tok/s | 766.8 (132.9s) / 69.9 tok/s | *(150K: 789.7 / 56.3)* | Local Win 11 · [`benchmark_smalltide_v0.4.4.json`](benchmarks/results/benchmark_smalltide_v0.4.4.json) |
| **Strata 0.1.74.1** *(Linux ref)* | UD-Q4_K_XL | *(8–32K)* 4,126–4,317 / 95–98 | *(120K)* 4,304 / 92 tok/s | *(210K)* 4,064 / 88 tok/s | External Ubuntu ROCm 7.2.4 · [`README.md#L457-L471`](https://github.com/AmadeoMartell/rx9070-local-llm-benchmarks/blob/b39d9057930f028d58d35f7c1f918de441c50e48/README.md#L457-L471) |
| **Radiance 2.9.0** *(Linux ref)* | IQ4R-v4 (448K) | *(32K)* 6,000 / 152 tok/s | 5,900 / 127 tok/s | 5,200 / 94 tok/s | External Linux-only · [`README.md#L506-L521`](https://github.com/AmadeoMartell/rx9070-local-llm-benchmarks/blob/b39d9057930f028d58d35f7c1f918de441c50e48/README.md#L506-L521) |

---

## Constraints & Hardware / OS Limits

ArcFall is purpose-built for single-GPU consumer AMD RDNA 4 machines. Please note the following constraints before deploying:

1. **Target GPU Architecture (RDNA 4 / `gfx1201`)**:
   - Built specifically for **AMD Radeon RX 9070 / RX 9070 XT (`gfx1201`, ROCm HIP)** using RDNA 4 WMMA (`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12`) kernels.
   - NVIDIA CUDA, Apple Silicon, CPU-only mode, and pre-RDNA 4 AMD GPUs are intentionally stripped out to keep the codebase lean and fast.
2. **Minimum Memory Requirements (Zero-SSD Inference)**:
   - **16 GB VRAM** + **32 GB System RAM** minimum.
   - The 10,240 NVFP4 experts (~17.3 GiB) reside entirely in **6.3 GiB VRAM (~3,724 hot experts, unlocked by Q4_0 group-32 `lm_head` freeing 222 MiB VRAM) + 14 GiB System RAM (7.0 GiB pinned = 4,237 zero-copy experts)** so **zero SSD/NVMe reads occur during inference** (SSD is only read once during the ~5–6 s cold startup).
   - **Windows WDDM Pinned RAM Ceiling**: Do **not** raise `ARCFALL_EXPERT_RAM_PINNED_MB` above **7,168 MiB** on 32 GB Windows 11 systems (`8,192+ MiB` exceeds WDDM's page-locked limit and triggers `hipError_t=719`).
   - **Windows WDDM VRAM Paging Cliff**: With Q4_0 `lm_head` (`286 MiB` vs `508 MiB` FP8), `ARCFALL_EXPERT_VRAM_MB=6300` sits safely at `12.89 / 13.59 GiB` (`shrinks = 0`). Do **not** raise it above `6,400 MiB` on 16 GB cards or GDDR6 will spill to PCIe shared memory.
3. **Single-Model, Single-Lane Focus**:
   - Supports **Qwen4-35B-A3B-NVFP4** only (dense FP8 + Q4_0 group-32 `lm_head` + Native MTP `K=2`, vision tower disabled by default to preserve VRAM for experts and 212K KV cache).
   - Configured for **1 active lane** (`max_seq = 212,992` tokens, `prefill_chunk = 3072`) to maximize single-user long-context speed; high-concurrency multi-user batching is out of scope.
4. **Threshold Expert Routing (`~2.5–4.2%` Low-Weight Skip)**:
   - Default `ARCFALL_RESCUE_MODE=threshold` skips ultra-low-weight tail expert misses (`< 0.14` weight) during decode to sustain **104–122 tok/s** without PCIe stalls. If you require strictly `0.00%` skipped weight, launch with `ARCFALL_RESCUE_MODE=exact` (lower throughput).
5. **Windows HIP AutoGraph Disabled by Default**:
   - On Windows 11 WDDM ROCm 7.2, `hipGraphExecKernelNodeSetParams` per-step position updates add synchronization overhead (`75.3` vs `104.5–122.1 tok/s`), so eager launches remain the default.
6. **Disk Space**:
   - Keep ~55 GB free for initial HuggingFace safetensors download + ~17.3 GiB packed `experts_nvfp4.stide`.

---

## Architecture

Lean 6-crate Rust + HIP workspace:

```
crates/
├── arcfall-core/         # Core backend trait, tensor & buffer abstractions
├── arcfall-io/           # Safetensors loader, .stide packer/reader, Windows Direct I/O, BPE tokenizer
├── arcfall-tide/         # Dynamic VRAM/RAM expert residency & heat-based hot-swap pager
├── arcfall-backend-hip/  # RDNA 4 (gfx1201) HIP backend + custom WMMA/Fused kernels
├── arcfall-qwen4/        # Qwen4-35B-A3B engine (WY-GDN, QSA, Native MTP K=2, P0 GPU-Pull Mailbox)
└── arcfall-cli/          # Minimal `arcfall` CLI (`start`, `stop`, `status`, `pack`) + OpenAI HTTP API & /requests portal
```

---

## License & Credits

- **License**: Licensed under the **MIT + NO CLAUDE License (MITNC-1.0)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`). See [LICENSE](LICENSE) and [mitnc.fyi](https://mitnc.fyi/).
- **Credit to SmallTide**: ArcFall is derived from and builds upon [**SmallTide**](https://github.com/raspy135/SmallTide) by `raspy135` (MIT License). Full upstream attribution and original MIT license notice are preserved in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
