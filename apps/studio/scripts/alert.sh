#!/usr/bin/env bash
# Raise or clear a deduplicated ops alert.
#
#   alert.sh <stage> <reason> [detail] [--target YYYY-MM-DD] [--title TEXT] [--dry-run]
#   alert.sh --resolve <stage> [--dry-run]
#
# Never fails the caller: delivery problems are recorded in state/ops/alerts.
set -uo pipefail
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
PY="${QLIB_PYTHON:-$HERE/../../../.venv/bin/python}"
[[ -x "$PY" ]] || PY=/data/ai/qlib/.venv/bin/python
if [[ "${1:-}" == "--resolve" ]]; then
  shift
  timeout 30 "$PY" "$HERE/ops.py" resolve "$@" || echo "[alert] resolve failed" >&2
else
  timeout 30 "$PY" "$HERE/ops.py" alert "$@" || echo "[alert] raise failed" >&2
fi
exit 0
