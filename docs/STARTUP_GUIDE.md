# ArcFall — Windows Quickstart & Build Guide

Commands below assume PowerShell or CMD is open at the repository root.

## 1. One-Click Start (Zero Config Files)

Like Ollama, **ArcFall v1.1** requires zero `.env` files or manual flags. Optimal RX 9070 XT 16 GB + 32 GB RAM settings (`212K` context, `PREFILL_CHUNK=3072`, Native MTP `K=2`, Q4_0 group-32 `lm_head`, `6.3 GiB` VRAM expert pool [3,724 experts], `7.0 GiB` pinned RAM [4,237 experts], 64-CU GPU-Pull, fast `96/8` decode rebalance) are baked directly into `arcfall.exe`.

```powershell
# Start the OpenAI-compatible API server on http://127.0.0.1:8000
.\arcfall.cmd start
# (or in PowerShell: .\arcfall.ps1 start)

# Check live server status
.\arcfall.cmd status

# Stop the server
.\arcfall.cmd stop
```

`arcfall start` automatically discovers `models/Qwen4-35B-A3B-NVFP4` and adds `rocm-sdk\bin` to `PATH`. Optional overrides:

```powershell
.\arcfall.cmd start --port 8080 --host 0.0.0.0 --model D:\models\Qwen4-35B-A3B-NVFP4
```

## 2. Connect Any OpenAI-Compatible Client

Point Open WebUI, Continue, Cline, Cursor, Cherry Studio, AnythingLLM, or any OpenAI SDK client to:

- **Base URL**: `http://127.0.0.1:8000/v1`
- **Model**: `qwen4-35b-a3b`
- **API Key**: any non-empty string (e.g. `arcfall`)
- **Live Request Portal**: `http://127.0.0.1:8000/requests`

### Quick Verification in PowerShell

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health

$body = @{
  model = 'qwen4-35b-a3b'
  messages = @(@{ role = 'user'; content = 'Explain Mixture-of-Experts in 3 sentences.' })
  max_tokens = 128
  reasoning_effort = 'none'
} | ConvertTo-Json -Depth 4

$reply = Invoke-RestMethod http://127.0.0.1:8000/v1/chat/completions `
  -Method Post -ContentType 'application/json' -Body $body
$reply.choices[0].message.content
```

## 3. Build from Source (RX 9070 XT / RDNA 4)

Prerequisites: Windows ROCm SDK for RDNA 4 (`gfx1201`), AMD Adrenalin driver, Rust `stable-x86_64-pc-windows-gnu`, and LLVM-MinGW (`winget install MartinStorsjo.LLVM-MinGW.UCRT`).

```powershell
.\scripts\build.ps1
```

This compiles the 6 lean `arcfall-*` crates and places `arcfall.exe` at the repository root.

## 4. Download & Pack Model Weights (First Time Only)

```powershell
.\scripts\download_qwen4.ps1
.\arcfall.cmd pack models\Qwen4-35B-A3B-NVFP4
```
