"""Deduplicated ops alerts with a local trail and one recovery notice."""

from __future__ import annotations

import fcntl
import json
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

from app.services.notify_service import send_alert
from app.services.production import ops_state

_URL = re.compile(r"https?://\S+")
_SECRET = re.compile(r"(?i)\b(token|password|passwd|secret|api[_-]?key|authorization)\s*[=:]\s*\S+")


def scrub(text: Any, limit: int = 300) -> str:
    s = _SECRET.sub(r"\1=***", _URL.sub("<url>", str(text)))
    return s[:limit]


@contextmanager
def _book(state: Path | str) -> Iterator[tuple[Path, dict[str, Any]]]:
    d = ops_state.ops_dir(state) / "alerts"
    d.mkdir(exist_ok=True)
    with (d / ".lock").open("a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        path = d / "active.json"
        book = ops_state.read(path) or {}
        yield d, book
        ops_state.write(path, book)


def _deliver(d: Path, event: dict[str, Any], title: str, body: str, send: Callable[..., dict[str, Any]] | None,
             dry_run: bool) -> dict[str, Any]:
    try:
        res = (send or send_alert)(title, body, dry_run=dry_run) if dry_run else (send or send_alert)(title, body)
    except Exception as e:
        res = {"ok": False, "sent": False, "reason": f"send_failed:{type(e).__name__}"}
    why = scrub(res.get("reason"), 120) if res.get("reason") else None
    delivery = "sent" if res.get("sent") else (
        "dry_run" if res.get("dry_run") else "skipped" if res.get("reason") == "webhook_not_configured"
        else "timeout" if why and "time" in why.lower() and "out" in why.lower() else "failed")
    row = {**event, "at": ops_state.now_s(), "title": scrub(title), "body": _URL.sub("<url>", body),
           "delivery": delivery, "delivery_reason": why}
    counts = ops_state.read(d / "delivery_counts.json") or {}
    counts[delivery] = counts.get(delivery, 0) + 1
    ops_state.write(d / "delivery_counts.json", counts)
    with (d / "history.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    ops_state.write(d / "latest.json", row)
    return {"action": event["kind"], "delivery": delivery, "reason": why, "key": event["key"],
            "log": "ops/alerts/history.jsonl"}


def raise_alert(state: Path | str, *, target: str, stage: str, reason: str, detail: str = "", title: str | None = None,
                severity: str = "fail", send: Callable[..., dict[str, Any]] | None = None,
                dry_run: bool = False) -> dict[str, Any]:
    """Notify once per (target day, stage, reason); a failed delivery is retried next time."""
    stage, reason, target = ops_state.safe_name(stage), ops_state.safe_name(reason), ops_state.safe_name(target)
    key = f"{target}|{stage}|{reason}"
    with _book(state) as (d, book):
        prev = book.get(key)
        if prev and prev.get("delivery") in ("sent", "skipped"):
            prev["count"] = prev.get("count", 1) + 1
            prev["last_seen"] = ops_state.now_s()
            return {"action": "suppressed", "delivery": prev["delivery"], "key": key}
        head = title or f"[qlib] {stage} {severity.upper()}"
        body = "\n".join([f"- 目标日：{target}", f"- 阶段：{stage}", f"- 原因：{reason}",
                          *([f"- 说明：{scrub(detail)}"] if detail else [])])
        event = {"kind": "alert", "key": key, "target": target, "stage": stage, "reason": reason,
                 "severity": severity}
        out = _deliver(d, event, head, body, send, dry_run)
        if not dry_run:
            book[key] = {**event, "delivery": out["delivery"], "count": (prev or {}).get("count", 0) + 1,
                         "first_seen": (prev or {}).get("first_seen") or ops_state.now_s(),
                         "last_seen": ops_state.now_s(), "detail": scrub(detail)}
        return out


def resolve(state: Path | str, stage: str, *, send: Callable[..., dict[str, Any]] | None = None,
            dry_run: bool = False, target: str | None = None) -> dict[str, Any]:
    """Clear open alerts of ``stage`` up to ``target`` and announce recovery once."""
    stage = ops_state.safe_name(stage)
    if not (ops_state.peek_dir(state) / "alerts" / "active.json").is_file():
        return {"action": "none"}
    with _book(state) as (d, book):
        keys = [k for k, v in book.items() if v.get("stage") == stage
                and (target is None or str(v.get("target") or "") <= ops_state.safe_name(target))]
        if not keys:
            return {"action": "none"}
        reasons = ", ".join(sorted({book[k]["reason"] for k in keys}))
        out = _deliver(d, {"kind": "recovered", "key": f"*|{stage}", "stage": stage, "reason": reasons,
                           "target": target},
                       f"[qlib] {stage} 已恢复", f"- 阶段：{stage}\n- 此前原因：{reasons}", send, dry_run)
        if not dry_run and out["delivery"] not in ("failed", "timeout"):
            for k in keys:
                book.pop(k)
        return out


def active_alerts(state: Path | str) -> list[dict[str, Any]]:
    return list((ops_state.read(ops_state.peek_dir(state) / "alerts" / "active.json") or {}).values())


def stage_failures(result: Any, prefix: str = "", depth: int = 0) -> list[tuple[str, str, str]]:
    """(stage, reason, detail) for every failed step inside a pipeline result."""
    out: list[tuple[str, str, str]] = []
    if not isinstance(result, dict) or depth > 2:
        return out
    for k, v in result.items():
        name = f"{prefix}{k}"
        if k.endswith("_error") and v:
            out.append((name[:-6], "error", scrub(v)))
        elif isinstance(v, dict):
            status = str(v.get("status") or "")
            if v.get("ok") is False and not v.get("skipped"):
                reason = status if status and status != "ok" else "error"
                detail = v.get("error") or v.get("reason") or v.get("blocked_reason") or ""
                out.append((name, reason, scrub(detail)))
            elif k in ("evolve", "dynamic_bench", "portfolio", "research") or k in ("runs",):
                out.extend(stage_failures(v, f"{name}.", depth + 1))
    return out
