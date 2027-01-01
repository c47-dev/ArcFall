# ArcFall — Generic RDNA 4 (RX 9070 XT 16 GB) LLM Serving Engine

**ArcFall v1.2** is a high-throughput Rust + native AMD ROCm/HIP (`gfx1201`) serving engine supporting **both Sparse MoE (`Qwen4-35B-A3B` NVFP4 / GGUF)** and **Dense GQA (`Muse-Glimmer-1.5-30B-NVFP4` + `DFlash2`, Qwen3, Gemma, Llama)** through a unified `ModelSpec` + `LinearWeight` + `DFlash2Drafter` architecture on a consumer **Windows 11 AMD Radeon RX 9070 XT (16 GB VRAM) + 32 GB DDR5 RAM** PC:

- **Qwen4-35B-A3B (10K–200K Context, Pure-GPU Auto-Rescue)**: **4,007.6–4,382 tok/s prefill** and **104.5–135.7 tok/s decode** (`disk_reads = 0`, `shrinks = 0`).
- **Muse-Glimmer-1.5-30B-NVFP4 + Official 1.5 DFlash2 (`block=16`, 100% VRAM-Resident)**: **1,340.7 tok/s prefill** (2K) / **1,005.1 tok/s prefill** (10K + DFlash2) and **71.28 tok/s reasoning decode** (up to **216.70 tok/s** burst, `avg_accept=14.22`) with lossless NVFP4 attention + 16-row coalesced Q3_0 MLP + compact Q3_0 DFlash2 (`1.23 GiB`) fitting **100% inside 16 GB Windows WDDM VRAM (0 PCIe streaming)**.
- **Zero-Config CLI**: Launch any supported model with a single command (`arcfall start --model <dir>`) — hardware VRAM/RAM budgets and architecture dispatch (`ModelSpec`) are probed automatically.

---

## One-Click Quickstart

```powershell
# 1. Start OpenAI-compatible API server (auto-detects Qwen4 MoE or Dense GQA via config.json)
.\arcfall.exe start --model <path-to-model-dir> --port 8000

# 2. Run built-in benchmark on a Dense GQA model (e.g. Muse-Glimmer-1.5-30B-NVFP4 + DFlash2)
.\arcfall.exe start --model <path-to-muse-dir> --bench --bench-prompt-len 10240 --bench-max-tokens 128

# 3. Import a Qwen4 MoE GGUF checkpoint into ArcFall Safetensors + .stide
.\arcfall.exe import-gguf <qwen4-model.gguf> <out-dir>

# 4. Check live server health
.\arcfall.exe status
```

Connect **Open WebUI, Continue, Cline, Cursor, Cherry Studio, AnythingLLM**, or any OpenAI SDK client:

- **Base URL**: `http://127.0.0.1:8000/v1`
- **API Key**: `arcfall` (any non-empty string)
- **Live Request History Portal** (Qwen4): `http://127.0.0.1:8000/requests`

> First-time setup (build from source, download weights, pack `.stide`): see [docs/STARTUP_GUIDE.md](docs/STARTUP_GUIDE.md).

---

## Verified Benchmarks (Windows 11, RX 9070 XT 16 GB + 32 GB DDR5)

### 1. ArcFall v1.2 — Qwen4-35B-A3B (`NVFP4` / `UD-Q4_K_XL-ArcFall`, Pure-GPU Auto-Rescue)

| Context | Prompt Tokens | TTFT | Prefill Speed | Decode Speed | Disk Reads | WDDM Shrinks |
|---|---:|---:|---:|---:|---:|---:|
| **1.5K** | 1,468 | **0.38 s** | **3,823 tok/s** | **113.4 – 135.7 tok/s** | **0** | **0** |
| **13.5K** | 13,474 | **3.08 s** | **4,382 tok/s** | **115.5 – 119.7 tok/s** | **0** | **0** |
| **100K** *(v1.1 Opt v14)* | 101,898 | **24.14 s** | **4,221.7 tok/s** | **113.62 tok/s** *(peak 122.14)* | **0** | **0** |
| **150K** *(v1.1 Opt v14)* | 153,213 | **37.21 s** | **4,117.4 tok/s** | **107.89 tok/s** | **0** | **0** |
| **200K** *(v1.1 Opt v14)* | 204,328 | **50.99 s** | **4,007.6 tok/s** | **113.50 tok/s** | **0** | **0** |

Full v1.1 10K–200K raw JSON: [`benchmarks/results/benchmark_arcfall_v1.1.json`](benchmarks/results/benchmark_arcfall_v1.1.json)

### 2. ArcFall v1.2 — Muse-Glimmer-1.5-30B-NVFP4 + Official 1.5 DFlash2 (`block=16`, Unified `GenericDenseEngine`)

| Scenario | Prompt Tokens | Prefill Speed | Decode Speed | DFlash2 Stats | VRAM Residency |
|---|---:|---:|---:|---|---|
| **2K (`--no-dflash2`)** | 2,048 | **1,340.7 tok/s** | **33.29 tok/s** (1-tok) | — | 11.48 GiB (52/52L, 0 PCIe) |
| **2K + DFlash2** | 2,048 | **1,202.7 tok/s** | **216.70 tok/s** (burst) | `avg_accept=14.22`, `draft=11.7 ms`, `verify=53.4 ms` | 12.71 GiB (52/52L + 5L DF2) |
| **10K + DFlash2** | 10,240 | **1,005.1 tok/s** | **71.28 tok/s** (reasoning) | `avg_accept=4.88`, `draft=11.4 ms`, `verify=57.1 ms` | 12.71 GiB (52/52L + 5L DF2) |

### 3. Cross-Engine Reference (Qwen4-35B-A3B, Direct Data Sources)

| Engine | Quant | 10K Prefill / Decode | 100K Prefill (TTFT) / Decode | 200K Prefill / Decode | Data Source |
|---|---|---|---|---|---|
| **ArcFall v1.1 / v1.2** | NVFP4 + Q4 LM-Head | **4,186.4** / **104.5–119.7 tok/s** | **4,221.7 (24.1s)** / **113.6 tok/s** *(peak 122.1)* | **4,007.6 (51.0s)** / **113.5 tok/s** | Local Win 11 · [`benchmark_arcfall_v1.1.json`](benchmarks/results/benchmark_arcfall_v1.1.json) |
| **Strata 0.1.97** | UD-Q4_K_XL | 1,926.7 / 86.2 tok/s | 2,216.0 (45.9s) / 112.3 tok/s | — | Local Win 11 · [`benchmark_strata_0197.json`](benchmarks/results/benchmark_strata_0197.json) |
| **SmallTide v0.4.4** | NVFP4 | 790.1 / 44.4 tok/s | 766.8 (132.9s) / 69.9 tok/s | *(150K: 789.7 / 56.3)* | Local Win 11 · [`benchmark_smalltide_v0.4.4.json`](benchmarks/results/benchmark_smalltide_v0.4.4.json) |
| **Strata 0.1.74.1** *(Linux ref)* | UD-Q4_K_XL | *(8–32K)* 4,126–4,317 / 95–98 | *(120K)* 4,304 / 92 tok/s | *(210K)* 4,064 / 88 tok/s | External Ubuntu ROCm 7.2.4 · [`README.md#L457-L471`](https://github.com/AmadeoMartell/rx9070-local-llm-benchmarks/blob/b39d9057930f028d58d35f7c1f918de441c50e48/README.md#L457-L471) |
| **Radiance 2.9.0** *(Linux ref)* | IQ4R-v4 (448K) | *(32K)* 6,000 / 152 tok/s | 5,900 / 127 tok/s | 5,200 / 94 tok/s | External Linux-only · [`README.md#L506-L521`](https://github.com/AmadeoMartell/rx9070-local-llm-benchmarks/blob/b39d9057930f028d58d35f7c1f918de441c50e48/README.md#L506-L521) |

---

## Key Features in v1.2

- **Unified Generic Transformer Engine**: `ModelSpec`, `LinearWeight` (`Fp8` / `Nvfp4` / `Q4` / `Q3` / `Bf16` / `F32`) + `matmul_multi_rows`, `DFlash2Drafter` (`DFlash2Spec`), `GenericDenseWeights`, and `GenericDenseEngine`.
- **Native RDNA 4 FP8×FP8 WMMA (`195 TFLOPS`)**: Bank-conflict-free 80-byte-strided LDS prefill GEMMs for FP8, Q3_0 (2-instruction `v_perm_b32` direct-to-FP8), and ModelOpt NVFP4 (4-instruction `v_perm_b32` direct-to-FP8) with shared-input `f32_to_fp8_blk64` reuse.
- **Pure-GPU Autonomous MoE Rescue**: Eliminates 40× GPU↔CPU mailbox spin-waits per decode step on Qwen4 MoE with zero GL2 cache flushes.
- **DFlash2 (`block=16`) + Split-K Attention**: Generalized DFlash2 drafter supporting `block=8` (Qwen4) and `block=16` (Muse-Glimmer), Split-K attention up to `rows <= 16`, compact Q3_0 drafter mode for 16 GB cards, and sliding-window prefill commit skip.
- **GGUF Import (Qwen4 MoE)**: `arcfall import-gguf` converts Qwen4 MoE GGUF checkpoints into ArcFall Safetensors + `.stide` (Dense GQA models load directly from Safetensors).

---

## Constraints & Hardware / OS Limits

1. **Target GPU Architecture (RDNA 4 / `gfx1201`)**:
   - Built specifically for **AMD Radeon RX 9070 / RX 9070 XT (`gfx1201`, ROCm HIP)** using native RDNA 4 FP8/FP16 WMMA kernels.
2. **Minimum Memory Requirements (Zero-SSD Inference)**:
   - **16 GB VRAM** + **32 GB System RAM** minimum.
   - **Windows WDDM Pinned RAM Ceiling**: Do **not** raise `ARCFALL_EXPERT_RAM_PINNED_MB` above **7,168 MiB** on 32 GB Windows 11 systems (`8,192+ MiB` exceeds WDDM's page-locked limit).
   - **Windows WDDM VRAM Paging Cliff**: Keep Qwen4 `ARCFALL_EXPERT_VRAM_MB <= 6300` on 16 GB cards (`shrinks = 0`). For 30B Dense models + DFlash2 on 16 GB cards, `chunk=256` and Q3_0 MLP + Q3_0 DFlash2 are auto-selected to stay below WDDM's ~13.6 GiB ceiling while keeping `lm_attn` & `lm_head` in lossless NVFP4.
3. **Single-Lane Focus**:
   - Optimized for single-user long-context throughput (`max_seq = 212,992` on Qwen4); high-concurrency batching is out of scope.

---

## Architecture

Lean 6-crate Rust + HIP workspace:

```
crates/
├── arcfall-core/         # ModelSpec, LinearWeight + matmul_multi_rows, ComputeBackend HAL
├── arcfall-io/           # Safetensors loader, GGUF reader, .stide packer, Windows Direct I/O, BPE tokenizer
├── arcfall-tide/         # Dynamic VRAM/RAM expert residency & heat-based hot-swap pager
├── arcfall-backend-hip/  # RDNA 4 (gfx1201) HIP backend + FP8xFP8 WMMA / Q3 / NVFP4 / Fused kernels
├── arcfall-qwen4/        # Qwen4 MoE engine (GDN, QSA, MTP, Pure-GPU Auto-Rescue) + GenericDenseEngine + Generic DFlash2Drafter
└── arcfall-cli/          # Unified `arcfall` CLI (`start`, `status`, `pack`, `import-gguf`) + OpenAI HTTP API
```

---

## License & Credits

- **License**: Licensed under the **MIT + NO CLAUDE License (MITNC-1.0)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`). See [LICENSE](LICENSE) and [mitnc.fyi](https://mitnc.fyi/).
- **Credit to SmallTide**: ArcFall is derived from and builds upon [**SmallTide**](https://github.com/raspy135/SmallTide) by `raspy135` (MIT License). Full upstream attribution and original MIT license notice are preserved in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
