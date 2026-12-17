#!/usr/bin/env bash
# Runs the whole app from one server: http://127.0.0.1:5050
# (the backend serves the built frontend; run ./setup.sh once before this)
set -euo pipefail
cd "$(dirname "$0")"

[ -x backend/.venv/bin/python ] || { echo "Run ./setup.sh first."; exit 1; }
[ -f frontend/dist/index.html ] || (cd frontend && npm run build)

echo "Open http://127.0.0.1:${REWIND_PORT:-5050} in your browser (Ctrl+C to stop)."
cd backend && exec .venv/bin/python app.py
