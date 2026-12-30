@echo off
setlocal
set "ROOT=%~dp0"
if exist "%ROOT%..\rocm-sdk\bin" set "PATH=%ROOT%..\rocm-sdk\bin;%PATH%"
if exist "%ROOT%rocm-sdk\bin" set "PATH=%ROOT%rocm-sdk\bin;%PATH%"
if defined ROCM_PATH set "PATH=%ROCM_PATH%\bin;%PATH%"

if /I "%~1"=="stop" (
    taskkill /IM arcfall.exe /F >nul 2>&1
    if errorlevel 1 (
        echo ArcFall server is not running.
    ) else (
        echo ArcFall server stopped.
    )
    exit /b 0
)

set "EXE=%ROOT%arcfall.exe"
if not exist "%EXE%" set "EXE=%ROOT%target\release\arcfall.exe"
if not exist "%EXE%" (
    echo [ArcFall] Binary not found. Building arcfall.exe first...
    powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\build.ps1"
    if errorlevel 1 exit /b 1
    set "EXE=%ROOT%arcfall.exe"
)

if "%~1"=="" (
    "%EXE%" start
) else (
    "%EXE%" %*
)
