#!/usr/bin/env bash
# Daily sync of A-share cn_data from chenditc/investment_data releases,
# then run production evolve-daily (online + weight adapt + gated challenger).
#
# Usage:
#   daily_cn_data_update.sh            # update data if new tag; always run evolve
#   daily_cn_data_update.sh --force    # re-apply latest even if tag matches
#   daily_cn_data_update.sh --data-only
#   daily_cn_data_update.sh --skip-qrun
#   daily_cn_data_update.sh --skip-challenger  # evolve without full retrain
set -euo pipefail

QLIB_ROOT="${QLIB_ROOT:-/data/ai/qlib}"
VENV="${QLIB_VENV:-$QLIB_ROOT/.venv}"
DATA_ROOT="${QLIB_DATA_ROOT:-$QLIB_ROOT/.qlib/qlib_data}"
CN_DATA="$DATA_ROOT/cn_data"
WORKDIR="${QLIB_UPDATE_WORKDIR:-$QLIB_ROOT/.qlib/update_workdir}"
STATE_DIR="${QLIB_UPDATE_STATE:-$QLIB_ROOT/.qlib/update_state}"
LOG_DIR="${QLIB_UPDATE_LOG:-$QLIB_ROOT/apps/studio/logs}"
STATE_FILE="$STATE_DIR/last_release_tag"
LOCK_FILE="$STATE_DIR/daily_cn_data_update.lock"
KEEP_BACKUPS="${QLIB_KEEP_BACKUPS:-2}"
QRUN_YAML="$QLIB_ROOT/examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158_latest.yaml"
STUDIO_YAML="$QLIB_ROOT/apps/studio/configs/qlib_templates/lightgbm_Alpha158_latest.yaml"

FORCE=0
DATA_ONLY=0
SKIP_QRUN=0
SKIP_CHALLENGER=0
SKIP_GITHUB=0
for arg in "$@"; do
  case "$arg" in
    --force) FORCE=1 ;;
    --data-only|--skip-qrun) DATA_ONLY=1; SKIP_QRUN=1 ;;
    --skip-challenger) SKIP_CHALLENGER=1 ;;
    --skip-github) SKIP_GITHUB=1 ;;
    -h|--help)
      sed -n '2,14p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown arg: $arg" >&2
      exit 2
      ;;
  esac
done

mkdir -p "$WORKDIR" "$STATE_DIR" "$LOG_DIR" "$DATA_ROOT"
STAMP="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="$LOG_DIR/daily_cn_data_update_${STAMP}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }

if [[ ! -x "$VENV/bin/python" ]]; then
  log "ERROR: missing venv python at $VENV/bin/python"
  exit 1
fi
export PATH="$VENV/bin:$PATH"
export MLFLOW_TRACKING_URI="file:${QLIB_ROOT}/examples/mlruns"

# /tmp and /dev/shm are tmpfs (RAM); keep temp files of qrun/inline python on disk.
SCRATCH_DIR="$QLIB_ROOT/.qlib/scratch/daily_$$"
mkdir -p "$SCRATCH_DIR"
trap 'rm -rf "$SCRATCH_DIR"' EXIT
export TMPDIR="$SCRATCH_DIR" JOBLIB_TEMP_FOLDER="$SCRATCH_DIR"

exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  log "Another update is running (lock: $LOCK_FILE); exit"
  exit 0
fi

# If a heavy production_pipeline (e.g. DDG-DA) is still running, postpone.
WAIT_IDLE="${QLIB_ROOT}/apps/studio/scripts/run_when_pipeline_idle.sh"
if [[ -x "$WAIT_IDLE" ]]; then
  busy="$(pgrep -f '/data/ai/qlib/\.venv/bin/python .*/production_pipeline\.py' 2>/dev/null || true)"
  # Ignore ourselves if somehow matched; daily script is bash, not the python pipeline.
  if [[ -n "$busy" ]]; then
    log "Heavy pipeline running (pids: $(echo "$busy" | tr '\n' ' ')); waiting until idle before daily work"
    # Already holding flock; wait inline so cron start is effectively postponed.
    MAX_WAIT_SEC="${MAX_WAIT_SEC:-21600}" POLL_SEC="${POLL_SEC:-60}" \
      "$WAIT_IDLE" /bin/true
    log "Pipeline idle; continue daily update"
  fi
fi

fetch_json() {
  local url="$1" out="$2"
  local mirrors=(
    "$url"
    "https://ghfast.top/${url}"
    "https://mirror.ghproxy.com/${url}"
  )
  local m
  for m in "${mirrors[@]}"; do
    if curl -fsSL --retry 3 --retry-delay 2 --max-time 60 -o "$out" "$m"; then
      if "$VENV/bin/python" -c "import json,sys; json.load(open(sys.argv[1]))" "$out" 2>/dev/null; then
        echo "$m"
        return 0
      fi
    fi
  done
  return 1
}

download_file() {
  local url="$1" out="$2"
  local mirrors=(
    "$url"
    "https://ghfast.top/${url}"
    "https://mirror.ghproxy.com/${url}"
  )
  local m
  for m in "${mirrors[@]}"; do
    log "download try: $m" >&2
    if curl -fsSL --retry 1 --retry-delay 2 --connect-timeout 15 \
      --speed-time 30 --speed-limit 204800 --max-time 600 -o "$out" "$m"; then
      if [[ -s "$out" ]]; then
        printf '%s\n' "$m"
        return 0
      fi
    fi
    rm -f "$out"
  done
  return 1
}

patch_yaml_end() {
  local yaml="$1" end="$2"
  [[ -f "$yaml" ]] || { log "WARN: missing yaml $yaml"; return 0; }
  "$VENV/bin/python" - <<'PY' "$yaml" "$end"
from pathlib import Path
import re, sys
path = Path(sys.argv[1])
end = sys.argv[2]
text = path.read_text(encoding="utf-8")
# only bare end_time (not fit_end_time); use \g<> so dates like 2026...
# are not parsed as octal backrefs (\220...)
text2 = re.sub(r"(?m)^([ \t]*end_time:\s*)\d{4}-\d{2}-\d{2}", rf"\g<1>{end}", text)
text2 = re.sub(
    r"(test:\s*\[\s*\d{4}-\d{2}-\d{2})(?:\s*,\s*\d{4}-\d{2}-\d{2}\s*\]|\s*[^\]]*\])",
    rf"\g<1>, {end}]",
    text2,
)
if text2 != text:
    path.write_text(text2, encoding="utf-8")
    print(f"patched {path} -> end={end}")
else:
    print(f"no change {path}")
PY
}

log "==== daily cn_data update start ===="
PREV=""
[[ -f "$STATE_FILE" ]] && PREV="$(cat "$STATE_FILE")"
DATA_UPDATED=0
CAL_END=""
[[ -f "$CN_DATA/calendars/day.txt" ]] && CAL_END="$(tail -n 1 "$CN_DATA/calendars/day.txt" | tr -d '[:space:]')"

if [[ "$SKIP_GITHUB" -eq 1 ]]; then
  log "skip GitHub full release (--skip-github); calendar_end=$CAL_END"
else
  API_URL="https://api.github.com/repos/chenditc/investment_data/releases/latest"
  REL_JSON="$WORKDIR/latest_release.json"
  if ! SRC="$(fetch_json "$API_URL" "$REL_JSON")"; then
    log "WARN: cannot fetch latest release metadata; fallback to Sina incremental patch"
  else
    log "release metadata from: $SRC"
    TAG="$("$VENV/bin/python" - <<'PY' "$REL_JSON"
import json, sys
print(json.load(open(sys.argv[1]))["tag_name"])
PY
)"
    ASSET_URL="$("$VENV/bin/python" - <<'PY' "$REL_JSON"
import json, sys
d = json.load(open(sys.argv[1]))
for a in d.get("assets", []):
    if a.get("name") == "qlib_bin.tar.gz":
        print(a["browser_download_url"])
        break
else:
    raise SystemExit("qlib_bin.tar.gz not found in release assets")
PY
)"
    log "latest tag=$TAG"

    if [[ "$FORCE" -eq 0 && "$PREV" == "$TAG" ]]; then
      log "Already on tag=$TAG (calendar_end=$CAL_END); skip download, continue patch/evolve"
    else
      TAR="$WORKDIR/qlib_bin_${TAG}.tar.gz"
      rm -f "$TAR"
      if ! DL_SRC="$(download_file "$ASSET_URL" "$TAR")"; then
        log "WARN: download failed for $ASSET_URL; fallback to Sina incremental patch"
        rm -f "$TAR"
      elif ! gzip -t "$TAR" 2>/dev/null; then
        log "WARN: archive is not valid gzip; fallback to Sina incremental patch"
        rm -f "$TAR"
      else
        log "downloaded via $DL_SRC size=$(du -h "$TAR" | awk '{print $1}')"
        TS="$(date '+%Y%m%d_%H%M%S')"
        BAK=""
        if [[ -d "$CN_DATA" ]]; then
          BAK="$DATA_ROOT/cn_data.bak_$TS"
          log "backup $CN_DATA -> $BAK"
          mv "$CN_DATA" "$BAK"
        fi
        mkdir -p "$CN_DATA"
        log "extract into $CN_DATA"
        tar -zxf "$TAR" -C "$CN_DATA" --strip-components=1

        if [[ ! -f "$CN_DATA/calendars/day.txt" ]]; then
          log "ERROR: extract missing calendars/day.txt; restoring backup"
          rm -rf "$CN_DATA"
          [[ -n "$BAK" ]] && mv "$BAK" "$CN_DATA"
          exit 1
        fi

        CAL_END="$(tail -n 1 "$CN_DATA/calendars/day.txt" | tr -d '[:space:]')"
        log "calendar_end=$CAL_END"
        DATA_UPDATED=1

        # prune old backups
        mapfile -t OLD_BAKS < <(ls -1dt "$DATA_ROOT"/cn_data.bak_* 2>/dev/null || true)
        if ((${#OLD_BAKS[@]} > KEEP_BACKUPS)); then
          for ((i=KEEP_BACKUPS; i<${#OLD_BAKS[@]}; i++)); do
            log "prune backup ${OLD_BAKS[$i]}"
            rm -rf "${OLD_BAKS[$i]}"
          done
        fi

        patch_yaml_end "$QRUN_YAML" "$CAL_END"
        patch_yaml_end "$STUDIO_YAML" "$CAL_END"

        echo "$TAG" > "$STATE_FILE"
        log "state updated: tag=$TAG"

        # keep last downloaded tar only for current tag
        find "$WORKDIR" -maxdepth 1 -name 'qlib_bin_*.tar.gz' ! -name "qlib_bin_${TAG}.tar.gz" -delete 2>/dev/null || true
      fi
    fi
  fi
fi

# Interim patch when official release lags (weekdays). Catch up day-by-day up to yesterday
# (avoid patching an incomplete session before close).
TODAY="$(date '+%Y-%m-%d')"
DOW="$(date '+%u')"  # 1=Mon .. 5=Fri
PATCH_UNTIL="$TODAY"
# Before 16:00 local, only catch up through previous calendar day.
if [[ "$(date '+%H%M')" < "1600" ]]; then
  PATCH_UNTIL="$("$VENV/bin/python" - <<'PY'
from datetime import date, timedelta
d = date.today() - timedelta(days=1)
while d.weekday() >= 5:
    d -= timedelta(days=1)
print(d.isoformat())
PY
)"
fi
if [[ "$DOW" -le 5 && -n "$CAL_END" && "$CAL_END" < "$PATCH_UNTIL" ]]; then
  log "calendar_end=$CAL_END < patch_until=$PATCH_UNTIL; try sina scaled patch + dump_update"
  PATCH_OK=0
  # Limit catch-up loops to avoid runaway (max 5 trading days).
  for _i in 1 2 3 4 5; do
    CAL_END="$(tail -n 1 "$CN_DATA/calendars/day.txt" | tr -d '[:space:]')"
    [[ "$CAL_END" < "$PATCH_UNTIL" ]] || break
    CSV_DIR="$WORKDIR/scaled_patch_csv"
    if ! "$VENV/bin/python" "$QLIB_ROOT/apps/studio/scripts/patch_cn_data_today_scaled.py" --workers 12; then
      log "WARN: scaled csv build failed at calendar_end=$CAL_END"
      break
    fi
    if ! (
      cd "$QLIB_ROOT"
      "$VENV/bin/python" scripts/dump_bin.py dump_update \
        --data_path "$CSV_DIR" \
        --qlib_dir "$CN_DATA" \
        --include_fields open,close,high,low,volume,amount,factor,change,adjclose,vwap \
        --date_field_name date \
        --symbol_field_name symbol \
        --max_workers 16
    ); then
      log "WARN: dump_update failed after scaled csv"
      break
    fi
    CAL_END="$(tail -n 1 "$CN_DATA/calendars/day.txt" | tr -d '[:space:]')"
    echo "${CAL_END}-sina-scaled" > "$STATE_DIR/last_intraday_patch"
    log "patched+dumped calendar_end=$CAL_END"
    patch_yaml_end "$QRUN_YAML" "$CAL_END"
    patch_yaml_end "$STUDIO_YAML" "$CAL_END"
    PATCH_OK=1
    DATA_UPDATED=1
  done
  if [[ "$PATCH_OK" -eq 0 ]]; then
    log "WARN: interim patch did not advance calendar; continue with calendar_end=$CAL_END"
  fi
fi

# Align csi*/all instrument ends with calendar (avoid stale prediction pool).
log "sync instrument ends"
(
  cd "$QLIB_ROOT/apps/studio"
  export PYTHONPATH="$QLIB_ROOT/apps/studio/backend${PYTHONPATH:+:$PYTHONPATH}"
  "$VENV/bin/python" - <<'PY'
from app.services.production.instruments_sync import sync_instrument_ends
print(sync_instrument_ends())
PY
) || log "WARN: instruments sync failed"

if [[ "$SKIP_QRUN" -eq 1 ]]; then
  log "skip evolve (--data-only/--skip-qrun) data_updated=$DATA_UPDATED"
  log "==== done (data only) ===="
  exit 0
fi

# Production evolve-daily: online + IC history + weight adapt + gated challenger
EVOLVE_ARGS=(evolve-daily)
if [[ "$SKIP_CHALLENGER" -eq 1 ]]; then
  EVOLVE_ARGS+=(--skip-challenger)
fi
log "production_pipeline ${EVOLVE_ARGS[*]}"
if ! (
  cd "$QLIB_ROOT/apps/studio"
  export PYTHONPATH="$QLIB_ROOT/apps/studio/backend${PYTHONPATH:+:$PYTHONPATH}"
  export MLFLOW_TRACKING_URI="file:${QLIB_ROOT}/examples/mlruns"
  "$VENV/bin/python" scripts/production_pipeline.py "${EVOLVE_ARGS[@]}"
); then
  log "WARN: evolve-daily failed; fallback evolve-daily --skip-challenger"
  if ! (
    cd "$QLIB_ROOT/apps/studio"
    export PYTHONPATH="$QLIB_ROOT/apps/studio/backend${PYTHONPATH:+:$PYTHONPATH}"
    export MLFLOW_TRACKING_URI="file:${QLIB_ROOT}/examples/mlruns"
    "$VENV/bin/python" scripts/production_pipeline.py evolve-daily --skip-challenger
  ); then
    log "WARN: production_pipeline failed; fallback qrun"
    cd "$QLIB_ROOT/examples"
    qrun "$QRUN_YAML"
    (
      cd "$QLIB_ROOT/apps/studio/backend"
      export PYTHONPATH="$QLIB_ROOT/apps/studio/backend${PYTHONPATH:+:$PYTHONPATH}"
      "$VENV/bin/python" - <<'PY'
from app.services.board_cache import cache_clear
from app.services.prediction_tracker import backfill_prediction_outcomes, learning_stats
cache_clear()
print("backfill", backfill_prediction_outcomes())
print("stats", learning_stats())
PY
    )
  fi
fi
log "==== done (data + evolve-daily) data_updated=$DATA_UPDATED ===="
