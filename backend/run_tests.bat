@echo off
setlocal

cd /d "%~dp0"
if not exist ".venv-phase1\Scripts\python.exe" (
    echo Backend environment is missing. Run setup_backend.bat first.
    exit /b 1
)

".venv-phase1\Scripts\python.exe" -m pytest -v
