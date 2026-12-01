@echo off
setlocal
cd /d "%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"
if not exist ".venv-mlpr\Scripts\python.exe" (
    echo The MLPR Python environment was not found. See mlpr_gui\README.md.
    pause
    exit /b 1
)
".venv-mlpr\Scripts\python.exe" -m mlpr_gui %*
if errorlevel 1 (
    echo MLPR closed with an error. See the message above and mlpr_gui\README.md.
    pause
    exit /b 1
)
