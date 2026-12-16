"""Local watchlist store (JSON under studio storage). No MySQL required."""

from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from app.core.config import STORAGE_DIR
from app.services.leader_service import _board_label, _is_main_board

_LOCK = threading.Lock()
_PATH = STORAGE_DIR / "watchlist.json"


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _empty() -> dict[str, Any]:
    return {"version": 1, "items": []}


def _read() -> dict[str, Any]:
    if not _PATH.exists():
        return _empty()
    try:
        data = json.loads(_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "items" not in data:
            return _empty()
        return data
    except Exception:
        return _empty()


def _write(data: dict[str, Any]) -> None:
    _PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = _PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(_PATH)


def _norm_code(code: str) -> str:
    raw = (code or "").strip().upper().replace(".", "")
    if raw.startswith(("SH", "SZ")) and len(raw) >= 8:
        return raw[:8]
    digits = "".join(ch for ch in raw if ch.isdigit())
    if len(digits) != 6:
        raise ValueError(f"invalid code: {code}")
    if digits.startswith(("5", "6", "9")):
        return f"SH{digits}"
    return f"SZ{digits}"


def is_watchlist_allowed(instrument: str) -> bool:
    """自选仅保留账户可买的主板；创业板/科创板/北交所/ETF 不入库、不展示。"""
    return _is_main_board(instrument)


def prune_non_tradeable() -> list[str]:
    """移除权限外标的，返回被删代码。"""
    removed: list[str] = []
    with _LOCK:
        data = _read()
        kept: list[dict[str, Any]] = []
        for it in data.get("items") or []:
            inst = it.get("instrument") or ""
            if is_watchlist_allowed(inst):
                kept.append(it)
            else:
                removed.append(inst)
        if removed:
            data["items"] = kept
            _write(data)
    return removed


def list_watchlist(tag: str | None = None) -> list[dict[str, Any]]:
    prune_non_tradeable()
    with _LOCK:
        items = list(_read().get("items") or [])
    items = [x for x in items if is_watchlist_allowed(x.get("instrument") or "")]
    if tag:
        items = [x for x in items if (x.get("tag") or "默认") == tag]
    return items


def add_watchlist(code: str, name: str = "", tag: str = "特别关注") -> dict[str, Any]:
    inst = _norm_code(code)
    if not is_watchlist_allowed(inst):
        board = _board_label(inst)
        raise ValueError(f"{inst} 为{board}，账户无权买入，不加入自选")
    resolved = (name or "").strip()
    if not resolved:
        try:
            from app.services.leader_service import _fetch_stock_name

            resolved = _fetch_stock_name(inst, fallback=inst)
        except Exception:
            resolved = inst
    with _LOCK:
        data = _read()
        items: list[dict[str, Any]] = list(data.get("items") or [])
        for it in items:
            if it.get("instrument") == inst:
                it["name"] = resolved or it.get("name") or inst
                it["tag"] = tag or it.get("tag") or "特别关注"
                it["updated_at"] = _now()
                data["items"] = items
                _write(data)
                return it
        row = {
            "instrument": inst,
            "name": resolved or inst,
            "tag": tag or "特别关注",
            "created_at": _now(),
            "updated_at": _now(),
        }
        items.append(row)
        data["items"] = items
        _write(data)
        return row

def remove_watchlist(code: str) -> bool:
    inst = _norm_code(code)
    with _LOCK:
        data = _read()
        items = [x for x in (data.get("items") or []) if x.get("instrument") != inst]
        changed = len(items) != len(data.get("items") or [])
        data["items"] = items
        _write(data)
        return changed


def update_tag(code: str, tag: str) -> dict[str, Any] | None:
    inst = _norm_code(code)
    with _LOCK:
        data = _read()
        for it in data.get("items") or []:
            if it.get("instrument") == inst:
                it["tag"] = tag or "默认"
                it["updated_at"] = _now()
                _write(data)
                return it
    return None


def list_tags() -> list[dict[str, Any]]:
    items = list_watchlist()
    counts: dict[str, int] = {}
    for it in items:
        t = it.get("tag") or "默认"
        counts[t] = counts.get(t, 0) + 1
    return [{"tag": k, "count": v} for k, v in sorted(counts.items(), key=lambda x: (-x[1], x[0]))]


def watchlist_path() -> Path:
    return _PATH
