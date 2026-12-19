#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
"$PYTHON" -c 'import sys; assert (3,11)<=sys.version_info[:2]<=(3,12), "Use Python 3.11 or 3.12 (see README)"'
if [[ $# -gt 0 || ! -f models/baseline_best.pt || ! -f models/augmented_best.pt ]]; then
  "$PYTHON" import_assets.py "$@"
fi
"$PYTHON" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
[[ -f .env ]] || cp .env.example .env
.venv/bin/python smoke_test.py
printf '\nSetup complete. Run: bash run.sh\nOpen http://127.0.0.1:8000\n'
