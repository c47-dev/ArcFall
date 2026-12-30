param(
    [Parameter(Position = 0)]
    [string]$Command = "start",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Rest
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot

foreach ($p in @(
    (Join-Path $Root "..\rocm-sdk\bin"),
    (Join-Path $Root "rocm-sdk\bin"),
    $(if ($env:ROCM_PATH) { Join-Path $env:ROCM_PATH "bin" } else { $null })
)) {
    if ($p -and (Test-Path $p)) {
        $env:PATH = "$p;$env:PATH"
    }
}

if ($Command -eq "stop") {
    $procs = Get-Process -Name "arcfall" -ErrorAction SilentlyContinue
    if ($procs) {
        $procs | Stop-Process -Force
        Write-Host "ArcFall server stopped."
    } else {
        Write-Host "ArcFall server is not running."
    }
    exit 0
}

$Exe = Join-Path $Root "arcfall.exe"
if (-not (Test-Path $Exe)) {
    $Exe = Join-Path $Root "target\release\arcfall.exe"
}
if (-not (Test-Path $Exe)) {
    Write-Host "[ArcFall] Binary not found. Building arcfall.exe first..."
    & (Join-Path $Root "scripts\build.ps1")
    $Exe = Join-Path $Root "arcfall.exe"
}

& $Exe $Command @Rest
exit $LASTEXITCODE
