@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    set PYTHONPATH=%CD%
    ".venv\Scripts\python.exe" -m app.main --demo
) else (
    echo Virtual environment not found. Running PowerShell setup...
    powershell -ExecutionPolicy Bypass -File "scripts\setup_windows.ps1"
    set PYTHONPATH=%CD%
    ".venv\Scripts\python.exe" -m app.main --demo
)
endlocal
