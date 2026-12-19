#!/usr/bin/env bash
# Serialize cron/studio pipeline jobs and postpone while heavy production_pipeline runs.
#
# Usage:
#   run_when_pipeline_idle.sh <command> [args...]
#
# Env:
#   MAX_WAIT_SEC   max wait before giving up (default: 21600 = 6h)
#   POLL_SEC       poll interval when waiting on an external python job (default: 60)
#   LOCK_FILE      flock path used to serialize cron/wrapper jobs
set -euo pipefail

MAX_WAIT_SEC="${MAX_WAIT_SEC:-21600}"
POLL_SEC="${POLL_SEC:-60}"
LOCK_FILE="${LOCK_FILE:-/data/ai/qlib/apps/studio/storage/production/state/.pipeline_cron.lock}"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <command> [args...]" >&2
  exit 2
fi

log() { printf '[%s] [wait-idle] %s\n' "$(date '+%F %T')" "$*"; }

# Match ONLY actual python interpreter processes running production_pipeline.py.
# Never match wrapper shells (bash/sh/cron/run_when_pipeline_idle.sh) whose args
# contain the target command string (which previously caused self-deadlock).
busy_python_pids() {
  ps -eo pid=,comm=,args= 2>/dev/null | awk '
    $2 ~ /^python/ && $0 ~ /production_pipeline\.py/ { print $1 }
  ' || true
}

mkdir -p "$(dirname "$LOCK_FILE")"
start_ts="$(date +%s)"
deadline=$((start_ts + MAX_WAIT_SEC))

# 1. Kernel-level flock serializes all wrapper-invoked jobs without self-matching.
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  log "another queued pipeline job holds lock; waiting up to ${MAX_WAIT_SEC}s..."
  if ! flock -w "$MAX_WAIT_SEC" 9; then
    log "ERROR: failed to acquire lock after ${MAX_WAIT_SEC}s; not starting $*"
    exit 75
  fi
fi

# 2. Also wait if a manually-launched (non-flock) python production_pipeline.py is active.
while true; do
  pids="$(busy_python_pids | tr '\n' ' ' | sed 's/[[:space:]]*$//')"
  if [[ -z "$pids" ]]; then
    if (( $(date +%s) > start_ts )); then
      log "pipeline idle; starting: $*"
    fi
    break
  fi
  now="$(date +%s)"
  if (( now >= deadline )); then
    log "ERROR: external python pipeline still busy after ${MAX_WAIT_SEC}s (pids: $pids); not starting $*"
    exit 75
  fi
  left=$((deadline - now))
  log "external python pipeline busy (pids: $pids); retry in ${POLL_SEC}s (${left}s left)"
  sleep "$POLL_SEC"
done

# Keep fd 9 open across exec so the kernel holds the lock until the command exits.
exec "$@"
