# Launch Low-Light Image Enhancement Studio in Demo Mode on Windows
$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8:replace"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    Write-Host "Virtual environment not found. Running scripts\setup_windows.ps1 first..." -ForegroundColor Yellow
    & (Join-Path $PSScriptRoot "setup_windows.ps1")
}

$env:PYTHONPATH = $ProjectRoot
Write-Host "Launching Low-Light Image Enhancement Studio (Demo Mode)..." -ForegroundColor Cyan
& $Python -m app.main --demo
