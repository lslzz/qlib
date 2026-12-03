#!/usr/bin/env bash
# Start Qlib Research Terminal (API + Vite) against the monorepo qlib env.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
QLIB_ROOT="$(cd "$ROOT/../.." && pwd)"
VENV="${QLIB_VENV:-$QLIB_ROOT/.venv}"
export PATH="/opt/node-v22.22.3-linux-x64/bin:${VENV}/bin:${HOME}/.local/bin:${PATH}"

if [[ ! -x "${VENV}/bin/python" ]]; then
  echo "Missing venv at ${VENV}. Create it first: uv venv && uv pip install -e ."
  exit 1
fi

export QLIB_STUDIO_QRUN="${VENV}/bin/qrun"
export QLIB_STUDIO_SAFE_WORKING_DIR="${QLIB_ROOT}/examples"
export MLFLOW_TRACKING_URI="file:${QLIB_ROOT}/examples/mlruns"

cd "$ROOT/backend"
"${VENV}/bin/pip" install -e ".[mlflow]" -q
"${VENV}/bin/pip" install -e "$QLIB_ROOT" -q

echo "[terminal] API  -> http://127.0.0.1:8000  (docs /docs)"
echo "[terminal] UI   -> http://127.0.0.1:5173"
echo "[terminal] data -> ${QLIB_ROOT}/qlib_data/cn_data"
echo "[terminal] mlruns -> ${QLIB_ROOT}/examples/mlruns"
export UV_CACHE_DIR="${QLIB_ROOT}/.cache/uv"

"${VENV}/bin/python" -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload &
API_PID=$!

cd "$ROOT/frontend"
if [[ ! -d node_modules ]]; then
  npm install
fi
npm run dev -- --host 0.0.0.0 --port 5173 &
UI_PID=$!

cleanup() {
  kill "$API_PID" "$UI_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

wait
