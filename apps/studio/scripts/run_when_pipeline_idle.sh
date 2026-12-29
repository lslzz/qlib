#!/usr/bin/env bash
# Serialize and supervise scheduled pipeline jobs.
#
# Usage:
#   run_when_pipeline_idle.sh <command> [args...]
#
# Env:
#   MAX_WAIT_SEC     max wait for the core lock (default 21600); exit 75 when exceeded
#   RUN_TIMEOUT_SEC  max run time of a core job (default 14400); exit 124 when exceeded
#   POLL_SEC         poll interval while waiting
#   LOCK_FILE        flock path; the job state is kept next to it
#   JOB_NAME         sanitized task name shown on the status panel
#   JOB_LANE         core|research (capabilities and research default to research)
#
# The wrapper stays the child's parent, forwards SIGTERM/SIGINT/SIGHUP and
# returns the child's exit code.
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <command> [args...]" >&2
  exit 2
fi
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
PY="${QLIB_PYTHON:-$HERE/../../../.venv/bin/python}"
[[ -x "$PY" ]] || PY=/data/ai/qlib/.venv/bin/python
exec "$PY" "$HERE/ops.py" supervise -- "$@"
