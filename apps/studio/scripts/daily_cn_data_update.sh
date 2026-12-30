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
#   daily_cn_data_update.sh --retry-release    # off-peak retry: install a new release only
#   daily_cn_data_update.sh --allow-sina-patch # stage an interim patch for inspection only
#
# Release download is resumable; the tarball is validated + audited out-of-place before
# an atomic swap. Freshness status: $STATE_DIR/data_update_status.json.
# Optional alert webhook: QLIB_OPS_ALERT_WEBHOOK_URL or QLIB_DATA_ALERT_WEBHOOK_URL.
set -euo pipefail

QLIB_ROOT="${QLIB_ROOT:-/data/ai/qlib}"
VENV="${QLIB_VENV:-$QLIB_ROOT/.venv}"
DATA_ROOT="${QLIB_DATA_ROOT:-$QLIB_ROOT/.qlib/qlib_data}"
CN_DATA="$DATA_ROOT/cn_data"
WORKDIR="${QLIB_UPDATE_WORKDIR:-$QLIB_ROOT/.qlib/update_workdir}"
STATE_DIR="${QLIB_UPDATE_STATE:-$QLIB_ROOT/.qlib/update_state}"
LOG_DIR="${QLIB_UPDATE_LOG:-$QLIB_ROOT/apps/studio/logs}"
STATE_FILE="$STATE_DIR/last_release_tag"
UPDATE_LOCK="$STATE_DIR/daily_cn_data_update.lock"
KEEP_BACKUPS="${QLIB_KEEP_BACKUPS:-2}"
QRUN_YAML="$QLIB_ROOT/examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158_latest.yaml"
STUDIO_YAML="$QLIB_ROOT/apps/studio/configs/qlib_templates/lightgbm_Alpha158_latest.yaml"

FORCE=0
DATA_ONLY=0
SKIP_QRUN=0
SKIP_CHALLENGER=0
SKIP_GITHUB=0
RETRY_RELEASE=0
ALLOW_SINA=0
for arg in "$@"; do
  case "$arg" in
    --force) FORCE=1 ;;
    --data-only|--skip-qrun) DATA_ONLY=1; SKIP_QRUN=1 ;;
    --skip-challenger) SKIP_CHALLENGER=1 ;;
    --skip-github) SKIP_GITHUB=1 ;;
    --retry-release) RETRY_RELEASE=1; SKIP_CHALLENGER=1 ;;
    --allow-sina-patch) ALLOW_SINA=1 ;;
    -h|--help)
      sed -n '2,20p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown arg: $arg" >&2
      exit 2
      ;;
  esac
done

# Without the wrapper this script still has to own the core lock.
if [[ -z "${QLIB_JOB_RUN_ID:-}" ]]; then
  S="$QLIB_ROOT/apps/studio/scripts"
  QLIB_PYTHON="$VENV/bin/python" LOCK_FILE="${QLIB_PIPELINE_LOCK:-}" exec "$S/run_when_pipeline_idle.sh" \
    "$S/daily_cn_data_update.sh" "$@"
fi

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

SCRIPTS="$QLIB_ROOT/apps/studio/scripts"
export QLIB_PYTHON="$VENV/bin/python"
stage() {
  [[ -n "${QLIB_JOB_RUN_ID:-}" ]] || return 0
  timeout 30 "$VENV/bin/python" "$SCRIPTS/ops.py" stage "$1" >/dev/null 2>&1 || true
}
alert() {
  local stage_name="$1" reason="$2" target="$3" msg="$4"
  log "ALERT: $msg"
  "$SCRIPTS/alert.sh" "$stage_name" "$reason" "$msg" --target "$target" --title "[qlib cn_data] ${reason}" \
    >/dev/null || true
}


exec 8>"$UPDATE_LOCK"
if ! flock -n 8; then
  log "Another update is running (lock: $UPDATE_LOCK); exit"
  exit 0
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

# Resumable: the .part file survives failures so the next run (or off-peak retry)
# continues where it stopped instead of restarting a ~580MB transfer.
download_file() {
  local url="$1" out="$2"
  local part="${out}.part"
  local mirrors=(
    "$url"
    "https://ghfast.top/${url}"
    "https://mirror.ghproxy.com/${url}"
  )
  local m rc
  for m in "${mirrors[@]}"; do
    log "download try: $m (resume from $(stat -c %s "$part" 2>/dev/null || echo 0) bytes)" >&2
    rc=0
    curl -fsSL -C - --retry 5 --retry-delay 10 --retry-all-errors --connect-timeout 20 \
      --speed-time 120 --speed-limit 10240 --max-time "${QLIB_DOWNLOAD_MAX_TIME:-3600}" \
      -o "$part" "$m" || rc=$?
    if [[ "$rc" -eq 0 && -s "$part" ]]; then
      mv -f "$part" "$out"
      printf '%s\n' "$m"
      return 0
    fi
    log "download rc=$rc via $m" >&2
    # 33: server refuses byte ranges -> the partial file is useless for this source.
    [[ "$rc" -eq 33 ]] && rm -f "$part"
  done
  return 1
}

STATUS_FILE="$STATE_DIR/data_update_status.json"
set_status() {
  "$VENV/bin/python" "$QLIB_ROOT/apps/studio/scripts/cn_data_release_install.py" status \
    --file "$STATUS_FILE" "$@" >/dev/null || log "WARN: cannot write $STATUS_FILE"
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

stage data_update
RUN_MODE="daily"
[[ "$RETRY_RELEASE" -eq 1 ]] && RUN_MODE="retry"
log "==== daily cn_data update start (mode=$RUN_MODE) ===="
PREV=""
[[ -f "$STATE_FILE" ]] && PREV="$(cat "$STATE_FILE")"
DATA_UPDATED=0
RELEASE_ERROR=""
CAL_END=""
[[ -f "$CN_DATA/calendars/day.txt" ]] && CAL_END="$(tail -n 1 "$CN_DATA/calendars/day.txt" | tr -d '[:space:]')"

INSTALLER="$SCRIPTS/cn_data_release_install.py"
# The sealed provider records its own tag; finish bookkeeping a crashed run left behind.
RECON="$("$VENV/bin/python" - "$CN_DATA" <<'PY'
import json, os, sys
from pathlib import Path
tree = Path(os.path.realpath(sys.argv[1]))
man = tree.with_name(tree.name + ".manifest.json")
if tree.parent.name.endswith(".versions") and man.is_file():
    m = json.loads(man.read_text(encoding="utf-8"))
    src = m.get("source") or {}
    print(m["data_version"], src.get("tag") or "-", m["calendar"]["end"] or "-", src.get("archive_sha256") or "-")
else:
    print("- - - -")
PY
)"
read -r DATA_VERSION SEALED_TAG SEALED_END SEALED_SHA <<< "$RECON"
if [[ "$SEALED_TAG" != "-" && "$SEALED_TAG" != "$PREV" ]]; then
  log "recovering interrupted install: provider is sealed as $SEALED_TAG, state says ${PREV:-none}"
  patch_yaml_end "$QRUN_YAML" "$SEALED_END"
  patch_yaml_end "$STUDIO_YAML" "$SEALED_END"
  echo "$SEALED_END" > "$STATE_DIR/last_release_calendar_end"
  echo "$SEALED_TAG" > "$STATE_FILE.tmp.$$" && mv "$STATE_FILE.tmp.$$" "$STATE_FILE"
  PREV="$SEALED_TAG"
fi

if [[ "$SKIP_GITHUB" -eq 1 ]]; then
  log "skip GitHub full release (--skip-github); calendar_end=$CAL_END"
else
  API_URL="https://api.github.com/repos/chenditc/investment_data/releases/latest"
  REL_JSON="$WORKDIR/latest_release.json"
  if ! SRC="$(fetch_json "$API_URL" "$REL_JSON")"; then
    # API is rate-limited for anonymous callers; the HTML redirect is not.
    REDIRECT="$(curl -fsS -o /dev/null -w '%{redirect_url}' --max-time 30 \
      "https://github.com/chenditc/investment_data/releases/latest" 2>/dev/null || true)"
    if [[ "$REDIRECT" =~ /releases/tag/([0-9]{4}-[0-9]{2}-[0-9]{2})$ ]]; then
      RTAG="${BASH_REMATCH[1]}"
      printf '{"tag_name":"%s","assets":[{"name":"qlib_bin.tar.gz","browser_download_url":"https://github.com/chenditc/investment_data/releases/download/%s/qlib_bin.tar.gz"}]}\n' \
        "$RTAG" "$RTAG" > "$REL_JSON"
      SRC="$REDIRECT"
    fi
  fi
  if [[ -z "${SRC:-}" ]]; then
    log "WARN: cannot fetch latest release metadata"
    RELEASE_ERROR="metadata_unavailable"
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
    DIGEST="$("$VENV/bin/python" - "$REL_JSON" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(next((str(a.get("digest") or "") for a in d.get("assets", []) if a.get("name") == "qlib_bin.tar.gz"), "").removeprefix("sha256:"))
PY
)"
    log "latest tag=$TAG"
    REVISED=0
    if [[ "$PREV" == "$TAG" && -n "$DIGEST" && "$SEALED_SHA" != "-" && "$DIGEST" != "$SEALED_SHA" ]]; then
      REVISED=1
      log "release $TAG was revised upstream ($SEALED_SHA -> $DIGEST)"
    fi

    if [[ "$FORCE" -eq 0 && "$REVISED" -eq 0 && "$PREV" == "$TAG" ]]; then
      log "Already on tag=$TAG (calendar_end=$CAL_END); skip download, continue patch/evolve"
    else
      TAR="$WORKDIR/qlib_bin_${TAG}.tar.gz"
      rm -f "$TAR"
      # Drop partial downloads of superseded tags; keep this tag's .part for resume.
      find "$WORKDIR" -maxdepth 1 -name 'qlib_bin_*.tar.gz.part' ! -name "qlib_bin_${TAG}.tar.gz.part" -delete 2>/dev/null || true
      if ! DL_SRC="$(download_file "$ASSET_URL" "$TAR")"; then
        log "WARN: download failed for $ASSET_URL (partial kept for resume)"
        RELEASE_ERROR="download_failed:$TAG"
      elif ! gzip -t "$TAR" 2>/dev/null; then
        log "WARN: archive is not valid gzip; discarded"
        rm -f "$TAR"
        RELEASE_ERROR="corrupt_archive:$TAG"
      else
        log "downloaded via $DL_SRC size=$(du -h "$TAR" | awk '{print $1}')"
        MIN_END_ARGS=()
        if [[ -f "$STATE_DIR/last_intraday_patch" && -f "$STATE_DIR/last_release_calendar_end" ]]; then
          MIN_END_ARGS=(--min-calendar-end "$(tr -d '[:space:]' < "$STATE_DIR/last_release_calendar_end")")
        fi
        INSTALL_RC=0
        INSTALL_OUT="$("$VENV/bin/python" "$QLIB_ROOT/apps/studio/scripts/cn_data_release_install.py" install \
          --tar "$TAR" --cn-data "$CN_DATA" --keep "$KEEP_BACKUPS" \
          --min-codes "${QLIB_RELEASE_MIN_CODES:-1000}" --tag "$TAG" --sha256 "$DIGEST" "${MIN_END_ARGS[@]}")" || INSTALL_RC=$?
        log "install rc=$INSTALL_RC $INSTALL_OUT"
        if [[ "$INSTALL_RC" -ne 0 ]]; then
          RELEASE_ERROR="release_rejected:$TAG"
        else
          CAL_END="$(tail -n 1 "$CN_DATA/calendars/day.txt" | tr -d '[:space:]')"
          log "calendar_end=$CAL_END"
          DATA_UPDATED=1
          patch_yaml_end "$QRUN_YAML" "$CAL_END"
          patch_yaml_end "$STUDIO_YAML" "$CAL_END"
          DATA_VERSION="$("$VENV/bin/python" -c 'import json,sys; print(json.loads(sys.argv[1])["data_version"])' "$INSTALL_OUT")"
          echo "$CAL_END" > "$STATE_DIR/last_release_calendar_end"
          echo "$TAG" > "$STATE_FILE.tmp.$$" && mv "$STATE_FILE.tmp.$$" "$STATE_FILE"
          rm -f "$STATE_DIR/last_intraday_patch"
          log "state updated: tag=$TAG"
          find "$WORKDIR" -maxdepth 1 -name 'qlib_bin_*.tar.gz' ! -name "qlib_bin_${TAG}.tar.gz" -delete 2>/dev/null || true
        fi
      fi
    fi
  fi
fi

if [[ "$RETRY_RELEASE" -eq 1 && "$DATA_UPDATED" -eq 0 ]]; then
  log "==== retry-release: no new release installed (${RELEASE_ERROR:-up_to_date}); exit ===="
  exit 0
fi

# Interim patch when official release lags (weekdays). Catch up day-by-day up to yesterday
# (avoid patching an incomplete session before close).
TODAY="$(date '+%Y-%m-%d')"
# Releases normally trail by one session; only a lag beyond that is "stale".
read -r PATCH_UNTIL LAG_FLOOR CAL_SOURCE SESSION PROVIDER_MATCH < <(cd "$QLIB_ROOT/apps/studio" && PYTHONPATH="$QLIB_ROOT/apps/studio/backend${PYTHONPATH:+:$PYTHONPATH}" \
  "$VENV/bin/python" - "$CN_DATA" <<'PY'
import os, sys
from datetime import datetime
from app.services.production.admission import target_session
from app.services.production.config import load_pipeline_config
cfg = load_pipeline_config()
same = os.path.realpath(cfg["paths"]["provider_uri"]) == os.path.realpath(sys.argv[1])
cfg["paths"]["provider_uri"] = sys.argv[1]
now = os.environ.get("QLIB_UPDATE_NOW")
t = target_session(cfg, datetime.fromisoformat(now) if now else None)
print(t["target"] or "-", t.get("previous") or "-", t["calendar_source"] if t["target"] else "unknown",
      int(bool(t.get("is_session"))), int(same))
PY
)
if [[ "$PROVIDER_MATCH" != "1" ]]; then
  set_status status=unknown reason=provider_mismatch calendar_end="$CAL_END" data_version="$DATA_VERSION"
  alert data.provider provider_mismatch "$TODAY" "流水线配置的行情目录与日更目录不一致，停止更新信号"
  log "==== failed (provider mismatch) ===="
  exit 5
fi
# Align csi*/all instrument ends with calendar (avoid stale prediction pool).
stage instruments_sync
log "sync instrument ends"
(
  cd "$QLIB_ROOT/apps/studio"
  export PYTHONPATH="$QLIB_ROOT/apps/studio/backend${PYTHONPATH:+:$PYTHONPATH}"
  "$VENV/bin/python" - <<'PY'
from app.services.production.instruments_sync import sync_instrument_ends
print(sync_instrument_ends())
PY
) || log "WARN: instruments sync failed"

if [[ "$DATA_VERSION" == "-" && -n "$CAL_END" ]]; then
  DATA_VERSION="$("$VENV/bin/python" "$INSTALLER" version --cn-data "$CN_DATA" | "$VENV/bin/python" -c 'import json,sys; print(json.load(sys.stdin)["data_version"])')" || DATA_VERSION="-"
  log "unsealed provider data_version=$DATA_VERSION"
fi

if [[ "$CAL_SOURCE" == "unknown" ]]; then
  log "WARN: no trading calendar covers today; target session unknown"
  set_status status=unknown reason=unknown_calendar calendar_end="$CAL_END" tag="$(cat "$STATE_FILE" 2>/dev/null || true)" \
    data_version="$DATA_VERSION"
  alert data.calendar unknown_calendar "$TODAY" "无法确认目标交易日，行情状态未知"
  PATCH_UNTIL=""; LAG_FLOOR=""
else
  "$SCRIPTS/alert.sh" --resolve data.calendar >/dev/null || true
fi
[[ "$LAG_FLOOR" == "-" ]] && LAG_FLOOR=""
if [[ "$SESSION" == "1" && -n "$CAL_END" && "$CAL_END" < "$PATCH_UNTIL" && "$ALLOW_SINA" -eq 0 ]]; then
  if [[ "$CAL_END" < "$LAG_FLOOR" ]]; then
    set_status status=stale reason="${RELEASE_ERROR:-release_lag}" calendar_end="$CAL_END" expected="$PATCH_UNTIL" data_version="$DATA_VERSION" tag="$(cat "$STATE_FILE" 2>/dev/null || true)"
    alert data.stale "${RELEASE_ERROR:-release_lag}" "$PATCH_UNTIL" \
      "数据停更：calendar_end=$CAL_END，期望 $PATCH_UNTIL，原因 ${RELEASE_ERROR:-release_lag}；未做 Sina 补丁（需要时加 --allow-sina-patch）"
  else
    set_status status=lagging reason="${RELEASE_ERROR:-release_lag}" calendar_end="$CAL_END" expected="$PATCH_UNTIL" data_version="$DATA_VERSION" tag="$(cat "$STATE_FILE" 2>/dev/null || true)"
    log "calendar_end=$CAL_END trails $PATCH_UNTIL by one session (normal release lag); no interim patch"
  fi
elif [[ "$SESSION" == "1" && -n "$CAL_END" && "$CAL_END" < "$PATCH_UNTIL" ]]; then
  # The Sina source has neither amount nor VWAP, so its output stays in a staging copy
  # and never replaces the live provider.
  log "calendar_end=$CAL_END < patch_until=$PATCH_UNTIL; --allow-sina-patch: staging only"
  CSV_DIR="$WORKDIR/scaled_patch_csv"
  PATCH_RC=0
  QLIB_PATCH_CN_DATA="$(readlink -f "$CN_DATA")" "$VENV/bin/python" "$SCRIPTS/patch_cn_data_today_scaled.py" \
    --workers 12 --out "$CSV_DIR" || PATCH_RC=$?
  log "staged patch rc=$PATCH_RC; not installed (no amount/vwap facts)"
  set_status status=stale reason=interim_patch_not_admissible calendar_end="$CAL_END" expected="$PATCH_UNTIL" \
    tag="$(cat "$STATE_FILE" 2>/dev/null || true)" data_version="$DATA_VERSION" staged_patch="$CSV_DIR"
elif [[ -z "$PATCH_UNTIL" ]]; then
  :
elif [[ -n "$CAL_END" && ! "$CAL_END" < "$PATCH_UNTIL" ]]; then
  set_status status=ok calendar_end="$CAL_END" expected="$PATCH_UNTIL" tag="$(cat "$STATE_FILE" 2>/dev/null || true)" \
    release_error="$RELEASE_ERROR" data_version="$DATA_VERSION"
elif [[ "$SESSION" == "0" ]]; then
  set_status status=no_session calendar_end="$CAL_END" expected="$PATCH_UNTIL" tag="$(cat "$STATE_FILE" 2>/dev/null || true)" \
    data_version="$DATA_VERSION"
fi
if [[ -n "$CAL_END" && -n "$LAG_FLOOR" && ! "$CAL_END" < "$LAG_FLOOR" ]]; then
  "$SCRIPTS/alert.sh" --resolve data.stale >/dev/null || true
fi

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
run_pipeline() {
  (
    cd "$QLIB_ROOT/apps/studio"
    export PYTHONPATH="$QLIB_ROOT/apps/studio/backend${PYTHONPATH:+:$PYTHONPATH}"
    "$VENV/bin/python" scripts/production_pipeline.py "$@" 8>&-
  )
}
log "production_pipeline ${EVOLVE_ARGS[*]}"
RC=0
run_pipeline "${EVOLVE_ARGS[@]}" || RC=$?
if [[ "$RC" -ne 0 ]]; then
  log "WARN: evolve-daily failed (exit $RC); fallback evolve-daily --skip-challenger"
  RC=0
  run_pipeline evolve-daily --skip-challenger || RC=$?
fi
if [[ "$RC" -ne 0 ]]; then
  # The previous release stays live; an off-pipeline qrun would hide the failure.
  alert daily.publication "exit_$RC" "${CAL_END:-$TODAY}" "日更未发布新信号（exit $RC），继续沿用上一版"
  log "==== failed (evolve-daily exit $RC) data_updated=$DATA_UPDATED ===="
  exit "$RC"
fi
# Read the result the pipeline recorded for this very run.
RECEIPT_RC=0
RECEIPT="$(cd "$QLIB_ROOT/apps/studio" && PYTHONPATH="$QLIB_ROOT/apps/studio/backend${PYTHONPATH:+:$PYTHONPATH}" "$VENV/bin/python" -c '
import json, os, sys
from app.services.production import jobs
from app.services.production.config import load_pipeline_config
r = jobs.batch_receipt(load_pipeline_config(), os.environ["QLIB_JOB_RUN_ID"])
print(json.dumps(r, ensure_ascii=False))
sys.exit(0 if r["core_ok"] else 4)')" || RECEIPT_RC=$?
log "receipt $RECEIPT"
if [[ "$RECEIPT_RC" -ne 0 ]]; then
  alert daily.publication "unconfirmed" "${CAL_END:-$TODAY}" "日更进程退出为 0，但本批没有可确认的发布回执"
  log "==== failed (unconfirmed publication) data_updated=$DATA_UPDATED ===="
  exit 4
fi
"$SCRIPTS/alert.sh" --resolve daily.publication >/dev/null || true
log "==== done (data + evolve-daily) data_updated=$DATA_UPDATED ===="
