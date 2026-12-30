#!/usr/bin/env bash
# Record the intraday quotes strict weekly evidence needs, then the desk's decision on them.
#   capture_intraday_quotes.sh plan     # run at 14:43 on the rebalance weekday
#   capture_intraday_quotes.sh review   # run at 14:48 on the rebalance weekday
# Runs outside the pipeline lock; a stage is written once and never replaced.
set -euo pipefail
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
PY="${QLIB_PYTHON:-$HERE/../../../.venv/bin/python}"
[[ -x "$PY" ]] || PY=/data/ai/qlib/.venv/bin/python
STAGE="${1:?usage: capture_intraday_quotes.sh plan|review}"
cd "$HERE/../backend"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

run() {
  local name=$1 limit=$2 code
  shift 2
  set +e
  timeout --kill-after=5 "$limit" "$PY" -m app.services.production.intraday_quotes "$STAGE" "$@"
  code=$?
  set -e
  if [[ $code -eq 124 || $code -eq 137 ]]; then
    "$PY" "$HERE/ops.py" alert "$name.$STAGE" timeout "$name exceeded ${limit}s" || true
  fi
  return "$code"
}

run intraday_quotes "${INTRADAY_TIMEOUT_SEC:-110}" --rebalance-day-only
run desk_decision "${DECISION_TIMEOUT_SEC:-300}" --decision
