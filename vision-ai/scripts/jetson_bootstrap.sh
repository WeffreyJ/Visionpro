#!/usr/bin/env bash
set -euo pipefail

echo "[vision-ai] Installing system dependencies..."
sudo apt-get update
sudo apt-get install -y python3.11-venv ffmpeg libgl1 libglib2.0-0

if [ ! -d "venv" ]; then
  python3.11 -m venv venv
fi

echo "[vision-ai] Activating virtualenv and upgrading pip..."
source venv/bin/activate
python -m pip install --upgrade pip

echo "[vision-ai] Installing project in editable mode..."
pip install -e .[dev]

echo "[vision-ai] Optional: follow Ultralytics' Jetson/TensorRT guide if you need GPU acceleration later."
echo "Docs: https://docs.ultralytics.com/usage/jetson/"

if [ -f "media/demo.mp4" ]; then
  echo "[vision-ai] Smoke testing with --video on media/demo.mp4 (preferred on first boot)..."
  vision live --video media/demo.mp4 --no-ui --frames 60
else
  echo "[vision-ai] Add a sample clip at media/demo.mp4 to run the smoke test (skipping for now)."
fi

echo "[vision-ai] Jetson bootstrap complete. Switch to --source 0 when you're ready for live sensors."
