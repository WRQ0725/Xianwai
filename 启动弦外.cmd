@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "TEMP=%~dp0runtime\tmp"
set "TMP=%TEMP%"
set "PYTHONDONTWRITEBYTECODE=1"
set "PY=%~dp0runtime\python\Scripts\pythonw.exe"
if not exist "%PY%" set "PY=%~dp0runtime\python\pythonw.exe"
if not exist "%PY%" (
  echo Run setup first. See README.md and docs/models.md.
  pause
  exit /b 1
)
if not exist "%TEMP%" mkdir "%TEMP%"
start "" "%PY%" "%~dp0main.py"
