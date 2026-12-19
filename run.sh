#!/usr/bin/env bash
# HazeWatch AI - start script (macOS / Linux)
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv
  .venv/bin/pip install -r requirements.txt
fi
[ -f .env ] || cp .env.example .env
echo "HazeWatch AI running at http://127.0.0.1:8000"
.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
