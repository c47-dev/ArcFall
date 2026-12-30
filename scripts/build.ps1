$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

$rocm = $env:ROCM_PATH
if (-not $rocm -or -not (Test-Path $rocm)) {
    foreach ($cand in @(
        (Join-Path $Root "..\rocm-sdk"),
        (Join-Path $Root "rocm-sdk"),
        "C:\Program Files\AMD\ROCm\7.2",
        "C:\Program Files\AMD\ROCm\6.4"
    )) {
        if (Test-Path (Join-Path $cand "bin\hipcc.exe")) {
            $rocm = (Resolve-Path $cand).Path
            break
        }
    }
}
if (-not $rocm) {
    throw "ROCm SDK with hipcc.exe not found. Set ROCM_PATH and retry."
}

$mingwDlltool = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" -Filter "dlltool.exe" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $mingwDlltool) {
    throw "LLVM-MinGW not found under WinGet packages. Install via: winget install MartinStorsjo.LLVM-MinGW.UCRT"
}
$mingwRoot = $mingwDlltool.Directory.Parent.FullName
$mingwBin  = Join-Path $mingwRoot "bin"
$cppInc    = (Join-Path $mingwRoot "include\c++\v1") -replace '\\','/'
$cInc      = (Join-Path $mingwRoot "x86_64-w64-mingw32\include") -replace '\\','/'
$rocmFwd   = $rocm -replace '\\','/'

$env:ROCM_PATH = $rocm
$env:HIP_PATH  = $rocm
$env:ARCFALL_HIPCC = Join-Path $rocm "bin\hipcc.exe"
$env:ARCFALL_HIP_ARCH = if ($env:ARCFALL_HIP_ARCH) { $env:ARCFALL_HIP_ARCH } else { "gfx1201" }
$env:HIPCC_COMPILE_FLAGS_APPEND = "--target=x86_64-w64-mingw32 -isystem $cppInc -isystem $cInc --rocm-path=$rocmFwd --rocm-device-lib-path=$rocmFwd/lib/llvm/amdgcn/bitcode"
$env:PATH = "$rocm\bin;$env:USERPROFILE\.cargo\bin;$mingwBin;$env:PATH"
$env:RUSTFLAGS = "-C link-self-contained=yes"

Push-Location $Root
try {
    cargo build --release --bin arcfall
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Copy-Item (Join-Path $Root "target\release\arcfall.exe") (Join-Path $Root "arcfall.exe") -Force
    Write-Host "[ArcFall] Built successfully: $(Join-Path $Root 'arcfall.exe')"
} finally {
    Pop-Location
}
