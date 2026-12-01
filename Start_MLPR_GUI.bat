@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"
if defined MLPR_PYTHON goto explicit
if defined VIRTUAL_ENV if exist "%VIRTUAL_ENV%\Scripts\python.exe" (
    set "MLPR_PYTHON=%VIRTUAL_ENV%\Scripts\python.exe"
    goto launch
)
if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\python.exe" (
    set "MLPR_PYTHON=%CONDA_PREFIX%\python.exe"
    goto launch
)
if exist ".venv-mlpr\Scripts\python.exe" (
    set "MLPR_PYTHON=%CD%\.venv-mlpr\Scripts\python.exe"
    goto launch
)
if exist "%USERPROFILE%\.conda\environments.txt" (
    for /f "usebackq delims=" %%E in ("%USERPROFILE%\.conda\environments.txt") do (
        if /i "%%~nxE"=="lpr" if exist "%%~fE\python.exe" if exist "%%~fE\..\..\Scripts\conda.exe" (
            set "MLPR_CONDA=%%~fE\..\..\Scripts\conda.exe"
            set "MLPR_CONDA_ENV=%%~fE"
            goto conda
        )
    )
)
where python.exe >nul 2>&1
if errorlevel 1 goto missing
set "MLPR_PYTHON=python.exe"
goto launch

:explicit
if not exist "%MLPR_PYTHON%" goto missing

:launch
"%MLPR_PYTHON%" -m mlpr_gui.launch %*
goto result

:conda
"%MLPR_CONDA%" run --no-capture-output --prefix "%MLPR_CONDA_ENV%" python -m mlpr_gui.launch %*
goto result

:missing
echo MLPR could not find Python. Activate your existing model environment and run this script again.
echo You can also set MLPR_PYTHON to the full path to that environment's python.exe.
pause
exit /b 1

:result
if not errorlevel 1 exit /b 0
echo MLPR could not start or closed with an error. See the message above and mlpr_gui\README.md.
pause
exit /b 1
