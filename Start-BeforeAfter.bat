@echo off
rem Double-click to start the Before/After dashboard. The first start installs what it needs into the folder .venv next to this file.
setlocal
cd /d "%~dp0"
title Before/After
set "PY=%~dp0.venv\Scripts\python.exe"
rem Optional settings for this computer, for example: set "BEFOREAFTER_PYTHON=C:\path\to\python.exe"
if exist "%~dp0local.bat" call "%~dp0local.bat"
if defined BEFOREAFTER_PYTHON set "PY=%BEFOREAFTER_PYTHON%"
if exist "%PY%" goto check

set "FIND="
py -3 -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>nul && set "FIND=py -3"
if not defined FIND python -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>nul && set "FIND=python"
if not defined FIND (
  echo Python 3.10 or newer was not found. Install it from https://www.python.org/downloads/ and start this file again.
  goto failed
)
echo First start: creating the folder .venv. This happens only once.
%FIND% -m venv "%~dp0.venv" || goto failed

:check
"%PY%" -c "import streamlit, altair, pandas, requests, numpy" >nul 2>nul && goto run
if defined BEFOREAFTER_PYTHON (
  echo The Python in BEFOREAFTER_PYTHON has no streamlit: "%PY%"
  goto failed
)
echo Installing the dashboard. This needs the internet and takes a few minutes, only once.
"%PY%" -m pip install --disable-pip-version-check -e ".[app]" || goto failed

:run
echo Starting Before/After ...
"%PY%" -m beforeafter.cli app || goto failed
exit /b 0

:failed
echo.
echo Before/After could not start. The message above says why.
if not defined BEFOREAFTER_NO_BROWSER pause
exit /b 1
