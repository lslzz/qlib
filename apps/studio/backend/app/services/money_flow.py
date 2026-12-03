"""个股主力资金流：东财 daykline 直连（无 akshare/MySQL）。"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

# value: (ts, payload). Failures use short TTL so UI can recover.
_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_OK_TTL = 600.0
_FAIL_TTL = 90.0


def _secid(instrument: str) -> str:
    inst = instrument.upper()
    code = inst[2:] if inst.startswith(("SH", "SZ")) else inst
    mkt = "1" if code.startswith(("5", "6", "9")) else "0"
    return f"{mkt}.{code}"


def _friendly_err(exc: BaseException | None) -> str:
    if exc is None:
        return "行情接口繁忙"
    msg = str(exc)
    if "Remote end closed" in msg or "Connection reset" in msg or "timed out" in msg.lower():
        return "行情接口繁忙"
    if len(msg) > 40:
        return "行情接口繁忙"
    return msg or "行情接口繁忙"


def fetch_money_flow(instrument: str) -> dict[str, Any]:
    now = time.time()
    hit = _CACHE.get(instrument)
    if hit and now - hit[0] < (_OK_TTL if hit[1].get("status") == "ok" else _FAIL_TTL):
        return hit[1]

    hosts = (
        "push2his.eastmoney.com",
        "33.push2his.eastmoney.com",
        "82.push2his.eastmoney.com",
        "push2delay.eastmoney.com",
    )
    params = {
        "lmt": "0",
        "klt": "101",
        "secid": _secid(instrument),
        "fields1": "f1,f2,f3,f7",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
    }
    qs = urllib.parse.urlencode(params)
    last_err: BaseException | None = None
    rows: list[dict[str, Any]] = []
    for host in hosts:
        url = f"https://{host}/api/qt/stock/fflow/daykline/get?{qs}"
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
                    "Referer": "https://data.eastmoney.com/",
                    "Accept": "application/json,text/plain,*/*",
                },
            )
            with urllib.request.urlopen(req, timeout=4) as resp:
                data = json.loads(resp.read().decode())
            klines = ((data.get("data") or {}).get("klines")) or []
            for line in klines[-20:]:
                parts = str(line).split(",")
                if len(parts) < 6:
                    continue
                try:
                    main_net = float(parts[1])
                except Exception:
                    continue
                rows.append({"date": parts[0], "main_net": main_net})
            if rows:
                break
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as e:
            last_err = e
            rows = []
        except Exception as e:
            last_err = e
            rows = []

    if not rows:
        out = {
            "status": "missing",
            "latest_main_net": None,
            "five_day_main_net": None,
            "bias": "—",
            "label": f"资金流暂不可用（{_friendly_err(last_err)}）",
        }
        _CACHE[instrument] = (now, out)
        return out

    latest = rows[-1]["main_net"]
    five = sum(r["main_net"] for r in rows[-5:])
    if five > 0:
        bias = "主力净流入"
    elif five < 0:
        bias = "主力净流出"
    else:
        bias = "资金平衡"
    out = {
        "status": "ok",
        "latest_main_net": round(latest, 2),
        "five_day_main_net": round(five, 2),
        "bias": bias,
        "label": f"{bias} · 近5日 {five / 1e8:+.2f}亿",
    }
    _CACHE[instrument] = (now, out)
    return out
