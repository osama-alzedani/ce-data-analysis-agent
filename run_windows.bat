@echo off
title CE Data Analysis AI Agent
cd /d "%~dp0"

python --version >nul 2>&1
if errorlevel 1 (
  echo Python is not installed.
  echo Download Python 3.10 or newer from https://www.python.org/downloads/
  echo and tick "Add Python to PATH" during installation, then run this file again.
  pause
  exit /b
)

if not exist .venv (
  echo Creating a virtual environment - first run only...
  python -m venv .venv
)
call .venv\Scripts\activate.bat

echo Installing the required libraries - needs internet the first time only...
python -m pip install --disable-pip-version-check -q -r requirements.txt

echo.
echo Starting the app. The browser will open at http://127.0.0.1:5000
echo Close this window to stop the app.
python app.py
pause
