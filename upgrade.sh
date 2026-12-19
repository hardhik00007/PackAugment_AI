#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -f .venv/bin/python ]]; then
  echo 'No existing virtual environment found. Running setup.'
  exec bash setup.sh
fi
[[ -f .env ]] || cp .env.example .env
chmod 600 .env
.venv/bin/python -c 'import cv2, fastapi, ultralytics, dotenv, PIL; print("Existing Python dependencies available.")'
.venv/bin/python smoke_test.py
printf '\nV2 ready. Run bash run.sh and refresh your browser.\n'
