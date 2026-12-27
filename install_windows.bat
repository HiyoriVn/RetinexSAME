@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ============================================================
echo   RetinexSAME V6 -- Windows Installer & Launcher
echo ============================================================

if not exist ".venv\Scripts\python.exe" (
    echo [1/4] Creating Python virtual environment (.venv)...
    where py >nul 2>&1
    if %errorlevel%==0 (
        py -3 -m venv .venv
    ) else (
        python -m venv .venv
    )
    if %errorlevel% neq 0 (
        echo [ERROR] Python 3.10-3.13 is required. Please install Python and try again.
        pause
        exit /b 1
    )
)

echo [2/4] Installing / verifying Python dependencies...
".\.venv\Scripts\python.exe" -m pip install --upgrade pip >nul 2>&1
".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo [WARN] Dependency installation failed (check internet or local wheelhouse).
    echo        For air-gapped install, see docs\OFFLINE_DEPLOYMENT.md.
)

echo [3/4] Checking environment and canonical assets (SHA256)...
".\.venv\Scripts\python.exe" check_environment.py
".\.venv\Scripts\python.exe" verify_assets.py
if %errorlevel% neq 0 (
    echo [INFO] Some checkpoints are missing or unverified.
    echo        The application will prompt to download or import RetinexSAME_V6_Checkpoints.zip.
)

echo [4/4] Launching RetinexSAME V6 Desktop Application...
set PYTHONPATH=.
".\.venv\Scripts\python.exe" -m app.main --demo
endlocal
