#!/usr/bin/env bash
# Warm the dashboard, focus and leader page caches in a separate process.
#
# Only the shared board cache and ops/prewarm.json are written. Schedule it a few
# minutes before use (e.g. 14:40 on Fridays); entries stay fresh for 15 minutes.
set -euo pipefail
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
PY="${QLIB_PYTHON:-$HERE/../../../.venv/bin/python}"
[[ -x "$PY" ]] || PY=/data/ai/qlib/.venv/bin/python
cd "$HERE/../backend"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
LIMIT="${PREWARM_TIMEOUT_SEC:-$("$PY" -c 'from app.services.production.config import load_pipeline_config as l; print((l().get("ops") or {}).get("prewarm_timeout_sec", 600))')}"
set +e
timeout --kill-after=20 "$LIMIT" nice -n 10 "$PY" -m app.services.production.prewarm
code=$?
set -e
if [[ $code -eq 124 || $code -eq 137 ]]; then
  "$PY" "$HERE/ops.py" alert prewarm timeout "prewarm exceeded ${LIMIT}s" || true
fi
exit "$code"
