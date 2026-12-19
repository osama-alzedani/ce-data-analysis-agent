#!/usr/bin/env bash
# Double-click on macOS (or run "bash run_mac.command" on Linux)
cd "$(dirname "$0")" || exit 1

if ! command -v python3 >/dev/null 2>&1; then
  echo "Python is not installed. Download Python 3.10+ from https://www.python.org/downloads/"
  exit 1
fi

[ -d .venv ] || { echo "Creating a virtual environment (first run only)..."; python3 -m venv .venv; }
source .venv/bin/activate

echo "Installing the required libraries (needs internet the first time only)..."
python -m pip install --disable-pip-version-check -q -r requirements.txt

echo "Starting the app. The browser will open at http://127.0.0.1:5000 (press Ctrl+C to stop)."
python app.py
