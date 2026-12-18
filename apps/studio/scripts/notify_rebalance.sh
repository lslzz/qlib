#!/usr/bin/env bash
# Weekly 14:45 rebalance briefing push via Feishu / WeCom / DingTalk Webhook.
#
# Usage:
#   QLIB_REBALANCE_WEBHOOK_URL="https://open.feishu.cn/open-apis/bot/v2/hook/xxx" \
#     /data/ai/qlib/apps/studio/scripts/notify_rebalance.sh
#
# Optional cron (every Friday 14:45):
#   45 14 * * 5 QLIB_REBALANCE_WEBHOOK_URL="https://..." /data/ai/qlib/apps/studio/scripts/notify_rebalance.sh >> /data/ai/qlib/apps/studio/storage/production/logs/notify_rebalance.log 2>&1

set -euo pipefail

API_BASE="${QLIB_STUDIO_API_BASE:-http://127.0.0.1:8000}"
WEBHOOK_URL="${QLIB_REBALANCE_WEBHOOK_URL:-}"
DRY_RUN="${1:-}"

if [[ "$DRY_RUN" == "--dry-run" ]]; then
  curl -fsS -X POST "${API_BASE}/api/portfolio/notify" \
    -H "Content-Type: application/json" \
    -d '{"live_check": true, "dry_run": true}'
  echo
  exit 0
fi

if [[ -z "$WEBHOOK_URL" ]]; then
  echo "[notify_rebalance] QLIB_REBALANCE_WEBHOOK_URL 未设置，已跳过推送（可用 --dry-run 预览内容）。" >&2
  exit 1
fi

curl -fsS -X POST "${API_BASE}/api/portfolio/notify" \
  -H "Content-Type: application/json" \
  -d "$(python3 -c 'import json, os; print(json.dumps({"webhook_url": os.environ["QLIB_REBALANCE_WEBHOOK_URL"], "live_check": True, "dry_run": False}))')"
echo
