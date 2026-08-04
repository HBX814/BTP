@echo off
REM One-time environment setup for this project.
REM
REM Creates the virtualenv at C:\btp-venv, deliberately OUTSIDE OneDrive.
REM
REM Why not .venv in the project folder: a virtualenv here is ~25,000 files and ~600 MB,
REM and OneDrive syncs all of it -- quota and bandwidth spent on files that are fully
REM reproducible from requirements.txt.
REM
REM Note this is NOT a startup-speed fix. Measured startup was 4.2/7.1 s from the
REM external venv against 11.5/5.8 s from the OneDrive one: run-to-run variance is as
REM large as the difference, so neither is reliably faster. Startup is dominated by
REM `import gradio` either way.
REM
REM The project itself stays in OneDrive, so your work is still backed up.

setlocal

set "VENV_DIR=C:\btp-venv"
set "PY=%VENV_DIR%\Scripts\python.exe"

if not exist "%PY%" (
    echo Creating virtualenv at %VENV_DIR% ...
    python -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo Failed to create the virtualenv. Is python on PATH?
        exit /b 1
    )
)

echo Installing dependencies ...
"%PY%" -m pip install --upgrade pip -q
"%PY%" -m pip install -r "%~dp0requirements.txt"
if errorlevel 1 (
    echo Dependency installation failed.
    exit /b 1
)

echo.
echo Training and saving models ...
cd /d "%~dp0"
"%PY%" -m src.models.train

echo.
echo Setup complete. Start the dashboard with:  run_dashboard.bat
endlocal
