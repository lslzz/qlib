#!/usr/bin/env bash
# Postpone cron/studio jobs until heavy production_pipeline work finishes.
#
# Usage:
#   run_when_pipeline_idle.sh <command> [args...]
#
# Env:
#   MAX_WAIT_SEC   max wait before giving up (default: 21600 = 6h)
#   POLL_SEC       poll interval (default: 60)
#   BUSY_REGEX     pgrep -f pattern for blocking jobs
set -euo pipefail

MAX_WAIT_SEC="${MAX_WAIT_SEC:-21600}"
POLL_SEC="${POLL_SEC:-60}"
# Match the real python pipeline only (ignore memwatch bash -c strings).
BUSY_REGEX="${BUSY_REGEX:-/data/ai/qlib/\.venv/bin/python .*/production_pipeline\.py}"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <command> [args...]" >&2
  exit 2
fi

log() { printf '[%s] [wait-idle] %s\n' "$(date '+%F %T')" "$*"; }

busy_pids() {
  pgrep -f "$BUSY_REGEX" 2>/dev/null || true
}

start_ts="$(date +%s)"
deadline=$((start_ts + MAX_WAIT_SEC))
while true; do
  pids="$(busy_pids | tr '\n' ' ' | sed 's/[[:space:]]*$//')"
  if [[ -z "$pids" ]]; then
    if (( $(date +%s) > start_ts )); then
      log "pipeline idle; starting: $*"
    fi
    break
  fi
  now="$(date +%s)"
  if (( now >= deadline )); then
    log "ERROR: still busy after ${MAX_WAIT_SEC}s (pids: $pids); not starting $*"
    exit 75
  fi
  left=$((deadline - now))
  log "busy (pids: $pids); postpone, retry in ${POLL_SEC}s (${left}s left)"
  sleep "$POLL_SEC"
done

exec "$@"
