"""Optional Webhook notification service for weekly 14:45 rebalance briefings.

Auto-detects Feishu / WeCom (Enterprise WeChat) / DingTalk / generic JSON webhooks.
Reads `QLIB_REBALANCE_WEBHOOK_URL` from environment when no explicit URL is passed.
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any


def format_rebalance_message(dashboard: dict[str, Any]) -> tuple[str, str]:
    """Render concise Markdown summary of the weekly rebalance execution plan."""
    plan = dashboard.get("plan") or {}
    regime = dashboard.get("regime") or {}
    summary = plan.get("summary") or {}
    schedule = plan.get("schedule") or {}
    cfg = dashboard.get("config") or {}

    asof = plan.get("signal_asof") or "—"
    today_str = schedule.get("today") or ""
    wd_label = schedule.get("today_weekday") or ""
    target_exp = float(regime.get("target_exposure") or 0.0) * 100.0
    cur_exp = float(summary.get("current_exposure") or 0.0) * 100.0

    title = f"Qlib 实战调仓提醒 · {today_str} ({wd_label}) · 信号 {asof}"
    lines: list[str] = [
        f"**{title}**",
        f"- 市况总闸：**{regime.get('regime_label', '—')}**（目标仓位 **{target_exp:.0f}%** / 当前 {cur_exp:.1f}%）",
        f"- 策略档位：`{cfg.get('preset', 'top10')}`（Top{cfg.get('topk', 10)} / Drop{cfg.get('n_drop', 3)} / L2≤{cfg.get('max_per_l2', 2)}）",
        f"- 总资产：¥{float(summary.get('total_equity') or 0):,.0f} · 可用现金：¥{float(summary.get('cash_balance') or 0):,.0f}",
        "",
    ]

    sells = plan.get("sells") or []
    buys = plan.get("buys") or []
    holds = plan.get("holds") or []

    lines.append(f"**① 建议卖出（{len(sells)} 笔）**")
    if not sells:
        lines.append("- 无卖出指令")
    else:
        for s in sells:
            lines.append(
                f"- `{s['instrument']}` {s['name']} · {s['action']} {s['order_shares']}股 @ ¥{s['price']:.2f}（{s['reason']}）"
            )

    lines.append("")
    lines.append(f"**② 建议买入（{len(buys)} 笔）**")
    if not buys:
        lines.append("- 无买入指令")
    else:
        for b in buys:
            f_lvl = (b.get("fundamental") or {}).get("label") or "—"
            e_info = b.get("event_risk") or {}
            e_lvl = e_info.get("label") or "—"
            warn_str = ""
            if e_info.get("level") in {"RED", "YELLOW"}:
                warn_str = f" ⚠️ {e_info.get('summary', '')}"
            lines.append(
                f"- `{b['instrument']}` {b['name']}（{b['l2']} #{b.get('rank', '—')}）· "
                f"{b['order_shares']}股 @ ¥{b['price']:.2f} · {f_lvl} / {e_lvl}{warn_str}"
            )

    # Highlight any RED/YELLOW event warnings on kept holdings too
    hold_alerts = [
        h for h in holds
        if (h.get("event_risk") or {}).get("level") in {"RED", "YELLOW"}
        or (h.get("fundamental") or {}).get("level") == "RED"
    ]
    if hold_alerts:
        lines.append("")
        lines.append("**③ 现有持仓风险提示**")
        for h in hold_alerts:
            e_info = h.get("event_risk") or {}
            f_info = h.get("fundamental") or {}
            note = e_info.get("summary") if e_info.get("level") in {"RED", "YELLOW"} else f_info.get("summary", "")
            lines.append(f"- `{h['instrument']}` {h['name']}：{note}")

    skipped = plan.get("skipped_candidates") or []
    if skipped:
        lines.append("")
        lines.append(f"_已自动跳过 {len(skipped)} 只高分候选（行业上限 / 涨停 / 排雷）_")

    return title, "\n".join(lines)


def build_webhook_payload(webhook_url: str, title: str, markdown_body: str) -> dict[str, Any]:
    """Build platform-compatible JSON payload from the webhook URL."""
    url_l = webhook_url.lower()
    if "feishu.cn" in url_l or "larksuite.com" in url_l:
        return {
            "msg_type": "interactive",
            "card": {
                "header": {
                    "title": {"tag": "plain_text", "content": title},
                    "template": "blue",
                },
                "elements": [
                    {"tag": "markdown", "content": markdown_body},
                ],
            },
        }
    if "qyapi.weixin.qq.com" in url_l:
        return {
            "msgtype": "markdown",
            "markdown": {"content": markdown_body},
        }
    if "oapi.dingtalk.com" in url_l:
        return {
            "msgtype": "markdown",
            "markdown": {"title": title, "text": markdown_body},
        }
    return {"title": title, "text": markdown_body}


def _alert_url(webhook_url: str | None = None) -> str:
    return (webhook_url or os.environ.get("QLIB_OPS_ALERT_WEBHOOK_URL")
            or os.environ.get("QLIB_DATA_ALERT_WEBHOOK_URL") or "").strip()


def send_alert(
    title: str,
    markdown: str,
    *,
    webhook_url: str | None = None,
    timeout: int = 8,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Ops alert on its own channel; never borrows the rebalance webhook."""
    url = _alert_url(webhook_url)
    if dry_run:
        return {"ok": True, "sent": False, "dry_run": True, "configured": bool(url), "title": title,
                "markdown": markdown}
    if not url:
        return {"ok": True, "sent": False, "reason": "webhook_not_configured"}
    if not (url.startswith("https://") or url.startswith("http://")):
        return {"ok": False, "sent": False, "reason": "invalid_webhook_url"}
    payload = build_webhook_payload(url, title, markdown)
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            body = resp.read(2048)
    except Exception as e:
        return {"ok": False, "sent": False, "reason": f"send_failed:{type(e).__name__}"}
    try:
        reply = json.loads(body or b"{}")
    except ValueError:
        reply = {}
    code = (reply.get("code") or reply.get("errcode") or 0) if isinstance(reply, dict) else 0
    if code:
        return {"ok": False, "sent": False, "reason": f"rejected:{code}", "status_code": status}
    ok = 200 <= status < 300
    return {"ok": ok, "sent": ok, "status_code": status}


def send_rebalance_webhook(
    dashboard: dict[str, Any],
    *,
    webhook_url: str | None = None,
    dry_run: bool = False,
    timeout: int = 8,
) -> dict[str, Any]:
    """Send (or preview via dry_run) the weekly rebalance briefing to a Webhook."""
    url = (webhook_url or os.environ.get("QLIB_REBALANCE_WEBHOOK_URL") or "").strip()
    title, markdown_body = format_rebalance_message(dashboard)
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "configured": bool(url),
            "title": title,
            "markdown": markdown_body,
        }
    if not url:
        raise ValueError("未配置 Webhook URL（请传入 webhook_url 或设置环境变量 QLIB_REBALANCE_WEBHOOK_URL）")
    if not (url.startswith("https://") or url.startswith("http://")):
        raise ValueError("Webhook URL 必须以 http:// 或 https:// 开头")

    payload = build_webhook_payload(url, title, markdown_body)
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = getattr(resp, "status", 200)
        resp_text = resp.read().decode("utf-8", "ignore")[:300]

    return {
        "ok": 200 <= status < 300,
        "dry_run": False,
        "status_code": status,
        "title": title,
        "response_preview": resp_text,
    }
