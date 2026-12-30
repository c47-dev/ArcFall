[CmdletBinding()]
param([string]$OutDir = "models/Qwen4-35B-A3B-NVFP4")

$ErrorActionPreference = "Stop"
$base = "https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/resolve/main"
$files = @(
    "config.json",
    "generation_config.json",
    "hf_quant_config.json",
    "model.safetensors.index.json",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    "tokenizer_config.json",
    "tiktoken.model",
    "tokenizer-compat/tokenizer.json",
    "model-00001-of-00011.safetensors",
    "model-00002-of-00011.safetensors",
    "model-00003-of-00011.safetensors",
    "model-00004-of-00011.safetensors",
    "model-00005-of-00011.safetensors",
    "model-00006-of-00011.safetensors",
    "model-00007-of-00011.safetensors",
    "model-00008-of-00011.safetensors",
    "model-00009-of-00011.safetensors",
    "model-00010-of-00011.safetensors",
    "model-00011-of-00011.safetensors"
)

$curlCmd = Get-Command curl.exe -ErrorAction SilentlyContinue
if (-not $curlCmd) {
    throw "curl.exe was not found on PATH (built into Windows 10/11)."
}

$headers = @()
if ($env:HF_TOKEN) {
    $headers = @("-H", "Authorization: Bearer $($env:HF_TOKEN)")
}

Write-Host "[Download] Target directory: $OutDir"
Write-Host "[Download] Source: https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4 (~46 GB across 11 shards, resumable)"

foreach ($f in $files) {
    $out = Join-Path $OutDir ($f -replace "/", "\")
    $outParent = Split-Path -Parent $out
    if ($outParent) { New-Item -ItemType Directory -Force -Path $outParent | Out-Null }
    Write-Host "[Download] $f -> $out"
    & $curlCmd.Source -fL -C - --retry 3 --retry-delay 2 @headers "$base/$f" -o $out
    if ($LASTEXITCODE -ne 0) {
        throw "curl.exe failed for $f with exit code $LASTEXITCODE"
    }
}

Write-Host "[Download] All Qwen4-35B-A3B-NVFP4 files completed!"
