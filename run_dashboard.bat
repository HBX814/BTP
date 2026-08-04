@echo off
REM Launch the TIG weld dashboard.
REM
REM Prefers a virtualenv OUTSIDE OneDrive, to keep ~25,000 reproducible dependency
REM files out of the sync set. Both environments start in comparable time, so this is
REM about OneDrive quota rather than speed. Either one works.

setlocal

set "EXTERNAL_VENV=C:\btp-venv\Scripts\python.exe"
set "LOCAL_VENV=%~dp0.venv\Scripts\python.exe"

if exist "%EXTERNAL_VENV%" (
    set "PY=%EXTERNAL_VENV%"
    echo Using virtualenv outside OneDrive: C:\btp-venv
) else if exist "%LOCAL_VENV%" (
    set "PY=%LOCAL_VENV%"
    echo Note: using .venv inside OneDrive. This works fine; running setup_env.bat
    echo       once moves the dependencies out of the OneDrive sync set.
) else (
    echo No virtualenv found. Run setup_env.bat first.
    exit /b 1
)

cd /d "%~dp0"
"%PY%" -m app.dashboard %*

endlocal
