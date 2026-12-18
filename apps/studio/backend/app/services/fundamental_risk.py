"""Pre-trade real-time fundamental red-flag screening (zero lookahead).

Fetches only the latest publicly disclosed financial summary
(`RPT_F10_FINANCE_MAINFINADATA`) and equity pledge ratio (`RPT_CSDC_LIST`)
from EastMoney datacenter-web for active buy/hold candidates (10~20 stocks
per batch, <1s HTTP round-trip, cached 6 hours on disk + memory).
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

from app.core.config import PROJECT_ROOT
from app.services.industry_service import normalize_instrument
from app.services.production.config import load_pipeline_config

_EM_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
_UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
_CACHE_TTL_SEC = 6 * 3600

# Financial sectors naturally carry >80% debt-to-asset ratio
_HIGH_LEVERAGE_INDUSTRIES = {"银行", "保险", "证券", "金融", "非银金融", "多元金融", "房地产"}

_MEM_CACHE: dict[str, dict[str, Any]] = {}
_DISK_LOADED = False


def _cache_file() -> Path:
    try:
        cfg = load_pipeline_config()
        state_dir = Path(cfg["paths"]["state_dir"])
    except Exception:
        state_dir = PROJECT_ROOT / "storage" / "production" / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return state_dir / "fundamental_risk_cache.json"


def _load_disk_cache() -> None:
    global _DISK_LOADED
    if _DISK_LOADED:
        return
    _DISK_LOADED = True
    path = _cache_file()
    if not path.exists():
        return
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            for k, v in raw.items():
                if isinstance(v, dict):
                    _MEM_CACHE[normalize_instrument(k)] = v
    except Exception:
        pass


def _save_disk_cache() -> None:
    path = _cache_file()
    fd, tmp_name = tempfile.mkstemp(prefix=".frisk_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(_MEM_CACHE, fh, ensure_ascii=False, indent=2)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _safe_float(v: Any) -> float | None:
    if v is None or v == "":
        return None
    try:
        f = float(v)
        return f if f == f else None
    except Exception:
        return None


def _code6(inst: str) -> str:
    s = normalize_instrument(inst)
    return s[2:8] if len(s) >= 8 and s[:2] in {"SH", "SZ", "BJ"} else "".join(c for c in s if c.isdigit())[-6:]


def _query_em_report(
    report_name: str,
    columns: str,
    code6_list: list[str],
    sort_col: str,
    timeout: int = 8,
) -> list[dict[str, Any]]:
    if not code6_list:
        return []
    quoted = ",".join(f'"{c}"' for c in code6_list)
    params = urllib.parse.urlencode(
        {
            "reportName": report_name,
            "columns": columns,
            "filter": f"(SECURITY_CODE in ({quoted}))",
            "sortColumns": sort_col,
            "sortTypes": "-1",
            "pageNumber": 1,
            "pageSize": min(500, max(50, len(code6_list) * 8)),
        }
    )
    req = urllib.request.Request(
        f"{_EM_URL}?{params}",
        headers={"User-Agent": _UA, "Referer": "https://emweb.securities.eastmoney.com/"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8", "ignore"))
    return list((data.get("result") or {}).get("data") or [])


def fetch_raw_fundamentals_batch(
    instruments: list[str],
    timeout: int = 8,
) -> dict[str, dict[str, Any]]:
    """Fetch latest disclosed financial summary + pledge ratio for a batch of instruments."""
    normed = [normalize_instrument(x) for x in instruments if x]
    code_to_inst = {_code6(i): i for i in normed if len(_code6(i)) == 6}
    if not code_to_inst:
        return {}

    codes = list(code_to_inst.keys())
    out: dict[str, dict[str, Any]] = {inst: {} for inst in code_to_inst.values()}

    # 1. Latest disclosed earnings summary (RPT_LICO_FN_CPD: fast & 100% batch coverage)
    try:
        fin_rows = _query_em_report(
            "RPT_LICO_FN_CPD",
            "SECURITY_CODE,REPORTDATE,QDATE,DATEMMDD,NOTICE_DATE,PARENT_NETPROFIT,SJLTZ,WEIGHTAVG_ROE,YSTZ",
            codes,
            "REPORTDATE",
            timeout=timeout,
        )
        seen_fin: set[str] = set()
        for row in fin_rows:
            c = str(row.get("SECURITY_CODE") or "").strip()
            inst = code_to_inst.get(c)
            if not inst or inst in seen_fin:
                continue
            seen_fin.add(inst)
            qdate = str(row.get("QDATE") or "").strip()
            datemm = str(row.get("DATEMMDD") or "").strip()
            rep_label = f"{qdate[:4]}{datemm}" if qdate and datemm else (qdate or datemm)
            out[inst].update(
                {
                    "report_name": rep_label,
                    "report_date": str(row.get("REPORTDATE") or "")[:10],
                    "notice_date": str(row.get("NOTICE_DATE") or "")[:10],
                    "parent_net_profit": _safe_float(row.get("PARENT_NETPROFIT")),
                    "profit_yoy": _safe_float(row.get("SJLTZ")),
                    "revenue_yoy": _safe_float(row.get("YSTZ")),
                    "roe": _safe_float(row.get("WEIGHTAVG_ROE")),
                }
            )
    except Exception:
        pass

    # 2. Latest equity pledge ratio
    try:
        pledge_rows = _query_em_report(
            "RPT_CSDC_LIST",
            "SECURITY_CODE,TRADE_DATE,PLEDGE_RATIO",
            codes,
            "TRADE_DATE",
            timeout=timeout,
        )
        seen_pl: set[str] = set()
        for row in pledge_rows:
            c = str(row.get("SECURITY_CODE") or "").strip()
            inst = code_to_inst.get(c)
            if not inst or inst in seen_pl:
                continue
            seen_pl.add(inst)
            out[inst]["pledge_ratio"] = _safe_float(row.get("PLEDGE_RATIO"))
            out[inst]["pledge_date"] = str(row.get("TRADE_DATE") or "")[:10]
    except Exception:
        pass

    return out


def evaluate_fundamental_risk(
    raw: dict[str, Any] | None,
    *,
    l1_industry: str = "",
    l2_industry: str = "",
) -> dict[str, Any]:
    """Pure rule-based pre-trade risk classifier (GREEN / YELLOW / RED)."""
    if not raw or (raw.get("parent_net_profit") is None and raw.get("roe") is None and raw.get("pledge_ratio") is None):
        return {
            "level": "UNKNOWN",
            "label": "待拉取",
            "report_name": "",
            "notice_date": "",
            "roe": None,
            "net_profit_yi": None,
            "profit_yoy": None,
            "deduct_yoy": None,
            "debt_ratio": None,
            "pledge_ratio": None,
            "flags": [],
            "summary": "暂未拉取财务排雷数据",
        }

    pnp = _safe_float(raw.get("parent_net_profit"))
    dnp = _safe_float(raw.get("deduct_net_profit"))
    pyoy = _safe_float(raw.get("profit_yoy"))
    dyoy = _safe_float(raw.get("deduct_yoy"))
    roe = _safe_float(raw.get("roe"))
    debt = _safe_float(raw.get("debt_ratio"))
    pledge = _safe_float(raw.get("pledge_ratio"))

    is_fin_sector = any(
        kw in (l1_industry or "") or kw in (l2_industry or "")
        for kw in _HIGH_LEVERAGE_INDUSTRIES
    )

    red_flags: list[str] = []
    yellow_flags: list[str] = []

    if pnp is not None and pnp < 0 and (dnp is None or dnp < 0):
        red_flags.append(f"归母与扣非双亏损（{pnp/1e8:.2f}亿）")
    elif pnp is not None and pnp < 0:
        yellow_flags.append(f"归母净利润亏损（{pnp/1e8:.2f}亿）")
    elif dnp is not None and dnp < 0:
        yellow_flags.append(f"扣非净利润为负（{dnp/1e8:.2f}亿）")

    if pyoy is not None and pyoy <= -50.0 and (pnp is not None and pnp < 0):
        red_flags.append(f"亏损扩大（净利同比 {pyoy:.0f}%）")
    elif pyoy is not None and pyoy <= -40.0:
        yellow_flags.append(f"归母净利同比下滑 {pyoy:.0f}%")
    elif dyoy is not None and dyoy <= -50.0:
        yellow_flags.append(f"扣非净利同比下滑 {dyoy:.0f}%")

    if debt is not None and not is_fin_sector:
        if debt >= 85.0:
            red_flags.append(f"高负债风险（资产负债率 {debt:.1f}%）")
        elif debt >= 75.0:
            yellow_flags.append(f"负债率偏高（{debt:.1f}%）")

    if pledge is not None:
        if pledge >= 40.0:
            red_flags.append(f"高比例股权质押（{pledge:.1f}%）")
        elif pledge >= 20.0:
            yellow_flags.append(f"股权质押需关注（{pledge:.1f}%）")

    if red_flags:
        level, label = "RED", "财务红灯"
    elif yellow_flags:
        level, label = "YELLOW", "财务提示"
    else:
        level, label = "GREEN", "财务健康"

    flags = red_flags + yellow_flags
    rep_name = str(raw.get("report_name") or "")
    parts = []
    if rep_name:
        parts.append(rep_name)
    if roe is not None:
        parts.append(f"ROE {roe:.1f}%")
    if pyoy is not None:
        parts.append(f"净利同比 {pyoy:+.1f}%")
    if debt is not None:
        parts.append(f"负债率 {debt:.0f}%")
    if pledge is not None and pledge > 0:
        parts.append(f"质押 {pledge:.1f}%")

    summary = " · ".join(parts) if parts else "财务指标正常"
    if flags:
        summary = f"{flags[0]}（{summary}）" if parts else flags[0]

    return {
        "level": level,
        "label": label,
        "report_name": rep_name,
        "notice_date": str(raw.get("notice_date") or ""),
        "roe": round(roe, 2) if roe is not None else None,
        "net_profit_yi": round(pnp / 1e8, 2) if pnp is not None else None,
        "profit_yoy": round(pyoy, 1) if pyoy is not None else None,
        "deduct_yoy": round(dyoy, 1) if dyoy is not None else None,
        "debt_ratio": round(debt, 1) if debt is not None else None,
        "pledge_ratio": round(pledge, 2) if pledge is not None else None,
        "flags": flags,
        "summary": summary,
    }


def screen_fundamentals_batch(
    instruments: list[str],
    *,
    industry_map: dict[str, dict[str, str]] | None = None,
    force_refresh: bool = False,
) -> dict[str, dict[str, Any]]:
    """Screen a batch of instruments using 6-hour cache + live EastMoney fallback."""
    _load_disk_cache()
    now = time.time()
    normed = list(dict.fromkeys(normalize_instrument(i) for i in instruments if i))
    missing: list[str] = []
    for inst in normed:
        hit = _MEM_CACHE.get(inst)
        if force_refresh or not hit or now - float(hit.get("_ts") or 0.0) > _CACHE_TTL_SEC:
            missing.append(inst)

    if missing:
        fetched = fetch_raw_fundamentals_batch(missing)
        dirty = False
        for inst, raw in fetched.items():
            if raw:
                raw["_ts"] = now
                raw["_fetched_at"] = datetime.now().isoformat(timespec="seconds")
                _MEM_CACHE[inst] = raw
                dirty = True
        if dirty:
            try:
                _save_disk_cache()
            except Exception:
                pass

    results: dict[str, dict[str, Any]] = {}
    for inst in normed:
        ind = (industry_map or {}).get(inst) or {}
        results[inst] = evaluate_fundamental_risk(
            _MEM_CACHE.get(inst),
            l1_industry=str(ind.get("l1") or ""),
            l2_industry=str(ind.get("l2") or ""),
        )
    return results
