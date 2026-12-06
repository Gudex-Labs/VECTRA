@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -u research\vcat\run_core.py %*
) else (
    py -3.11 -u research\vcat\run_core.py %*
)
set "RESULT=%ERRORLEVEL%"
echo.
if not "%RESULT%"=="0" echo Failed with code %RESULT%. Check the log above. Python 3.11 is required.
if "%RESULT%"=="0" echo Finished. Check vcat_runs for logs and reports.
exit /b %RESULT%
