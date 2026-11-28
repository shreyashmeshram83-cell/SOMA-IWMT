@echo off
setlocal

cd /d "%~dp0"
if not exist ".venv-phase1\Scripts\python.exe" (
    where py >nul 2>nul
    if not errorlevel 1 (
        py -3.10-64 -m venv .venv-phase1
    ) else if exist "C:\Python310\python.exe" (
        "C:\Python310\python.exe" -m venv .venv-phase1
    ) else (
        echo Python 3.10 64-bit was not found.
        echo Install Python 3.10 64-bit with the Python launcher, then run setup again.
        exit /b 1
    )
    if errorlevel 1 exit /b 1
)

".venv-phase1\Scripts\python.exe" -m pip install --upgrade pip
".venv-phase1\Scripts\python.exe" -m pip install -r requirements.txt
exit /b %errorlevel%
