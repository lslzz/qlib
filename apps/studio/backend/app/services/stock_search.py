"""Chinese-name / code stock search (Sina suggest). Main-board filter for watchlist."""

from __future__ import annotations

import re
import time
import urllib.parse
import urllib.request
from typing import Any

from app.services.leader_service import _board_label, _is_main_board
from app.services.watchlist_store import _norm_code

_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}
_TTL = 120.0
_UA = "Mozilla/5.0 (compatible; QlibStudio/1.0)"


def _sina_suggest(query: str, limit: int = 12) -> list[dict[str, Any]]:
    key = query.strip()
    if not key:
        return []
    now = time.time()
    hit = _CACHE.get(key)
    if hit and now - hit[0] < _TTL:
        return hit[1][:limit]

    url = "https://suggest3.sinajs.cn/suggest/type=11,12&key=" + urllib.parse.quote(key)
    req = urllib.request.Request(
        url,
        headers={"Referer": "https://finance.sina.com.cn", "User-Agent": _UA},
    )
    with urllib.request.urlopen(req, timeout=6) as resp:
        raw = resp.read()
    text = raw.decode("gbk", "ignore")
    # var suggestvalue="a,11,600519,sh600519,...;b,11,...";
    m = re.search(r'="([^"]*)"', text)
    payload = m.group(1) if m else ""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for chunk in payload.split(";"):
        parts = [p.strip() for p in chunk.split(",") if chunk]
        if len(parts) < 4:
            continue
        name, typ, code6, symbol = parts[0], parts[1], parts[2], parts[3]
        if typ not in {"11", "12"}:  # A-share / fund-ish; we still board-filter later
            continue
        digits = "".join(ch for ch in code6 if ch.isdigit())
        if len(digits) != 6:
            continue
        try:
            inst = _norm_code(symbol or digits)
        except ValueError:
            continue
        if inst in seen:
            continue
        seen.add(inst)
        out.append(
            {
                "instrument": inst,
                "code": digits,
                "name": name or inst,
                "board": _board_label(inst),
                "tradeable": _is_main_board(inst),
            }
        )
        if len(out) >= max(limit * 2, 12):
            break
    _CACHE[key] = (now, out)
    return out[:limit]


def search_stocks(query: str, limit: int = 10, tradeable_only: bool = True) -> list[dict[str, Any]]:
    q = (query or "").strip()
    if not q:
        return []
    limit = max(1, min(int(limit), 20))

    # Pure / prefixed code → exact resolve first
    digits = "".join(ch for ch in q if ch.isdigit())
    if len(digits) == 6 and (q.upper().startswith(("SH", "SZ")) or q.isdigit() or "." in q):
        try:
            inst = _norm_code(q)
        except ValueError:
            inst = None
        if inst:
            item = {
                "instrument": inst,
                "code": digits,
                "name": "",
                "board": _board_label(inst),
                "tradeable": _is_main_board(inst),
            }
            if not tradeable_only or item["tradeable"]:
                # Enrich name via suggest if possible
                sug = _sina_suggest(digits, limit=3)
                for s in sug:
                    if s["instrument"] == inst:
                        item["name"] = s["name"]
                        break
                return [item]

    results = _sina_suggest(q, limit=limit * 2 if tradeable_only else limit)
    if tradeable_only:
        results = [r for r in results if r.get("tradeable")]
    return results[:limit]
