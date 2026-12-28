# Windows 10/11 Environment Setup Script for Low-Light Image Enhancement Studio
$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8:replace"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)

Write-Host "=== Low-Light Image Enhancement Studio - Windows Setup ===" -ForegroundColor Cyan

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

if (-not (Test-Path ".venv")) {
    Write-Host "[1/4] Creating Python virtual environment (.venv)..." -ForegroundColor Yellow
    python -m venv .venv
} else {
    Write-Host "[1/4] Virtual environment (.venv) already exists." -ForegroundColor Green
}

$Pip = Join-Path $ProjectRoot ".venv\Scripts\pip.exe"
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

Write-Host "[2/4] Upgrading pip..." -ForegroundColor Yellow
& $Python -m pip install --upgrade pip

Write-Host "[3/4] Installing dependencies from requirements.txt..." -ForegroundColor Yellow
Write-Host "      Tip: For NVIDIA CUDA GPU acceleration, install the CUDA PyTorch wheel from https://pytorch.org/get-started/locally/" -ForegroundColor DarkGray
& $Pip install -r requirements.txt

Write-Host "[4/4] Verifying environment..." -ForegroundColor Yellow
& $Python scripts\verify_environment.py

Write-Host "Setup complete. Run .\scripts\run_demo.ps1 or double-click run_windows.bat to start." -ForegroundColor Green
