#!/usr/bin/env bash
# One-time setup: Python 3.11 environment, model weights (~1.6 GB) and the built frontend.
# Needs: uv (brew install uv) and Node.js 20+ (brew install node).
set -euo pipefail
cd "$(dirname "$0")"

command -v uv >/dev/null || { echo "Please install uv first:  brew install uv"; exit 1; }
command -v npm >/dev/null || { echo "Please install Node.js first:  brew install node"; exit 1; }

echo "== Python environment"
[ -d backend/.venv ] || uv venv -p 3.11 backend/.venv
uv pip install -p backend/.venv/bin/python -r backend/requirements.txt

echo "== Model weights"
(cd backend && .venv/bin/python scripts/download_weights.py)

echo "== Frontend"
(cd frontend && npm install && npm run build)

echo
echo "Setup complete. Start the app with:  ./run.sh"
