#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
if ! "$PY" -c "import numpy, onnxruntime" >/dev/null 2>&1; then
  echo "[Setup] Installing lightweight dependencies (numpy, onnxruntime)..."
  "$PY" -m pip install -r requirements.txt
fi

echo "[Start] Starting Generals.io King Finder on http://127.0.0.1:8768 ..."
exec "$PY" -u server/live_server.py "$@"
