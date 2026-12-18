"""Pre-trade real-time event & announcement red-flag screening (zero lookahead).

Combines three fast, public, high-signal data sources for active buy/hold stocks:
1. EastMoney official A-share exchange announcements (last 7 days, batch API)
2. EastMoney restricted-share unlock calendar `RPT_LIFT_STAGE` (-3d to +14d, batch API)
3. Sina stock-specific news feed (last 7 days, concurrent per-stock fetch) to catch
   external passive-flow shocks not disclosed by the issuer (e.g. FTSE A50 / MSCI /
   CSI300 index exclusion & rebalancing).

Results are cached in memory + atomic disk JSON for 2 hours, and force-refreshed on
the 14:45 live check. All network calls fail gracefully without blocking rebalance.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from html import unescape
from pathlib import Path
from typing import Any

from app.core.config import PROJECT_ROOT
from app.services.industry_service import normalize_instrument
from app.services.production.config import load_pipeline_config

_EM_ANN_URL = "https://np-anotice-stock.eastmoney.com/api/security/ann"
_EM_DC_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
_SINA_NEWS_URL = "https://vip.stock.finance.sina.com.cn/corp/go.php/vCB_AllNewsStock/symbol/{symbol}.phtml"
_UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"

_CACHE_TTL_SEC = 2 * 3600
_LOOKBACK_DAYS = 7
_UNLOCK_LOOKAHEAD_DAYS = 14
_UNLOCK_LOOKBACK_DAYS = 3

_MEM_CACHE: dict[str, dict[str, Any]] = {}
_DISK_LOADED = False


# ---------------------------------------------------------------------------
# Keyword Rules (high precision, explicit false-positive guards)
# ---------------------------------------------------------------------------

_RE_RED_HALT_DELIST = re.compile(
    r"(退市风险|终止上市|实施风险警示|实施\*ST|实施ST|停牌核查|重大事项停牌|股票交易异常波动停牌)"
)
_RE_RED_REGULATORY = re.compile(
    r"(证监会立案|立案调查|立案告知书|行政处罚事先告知|行政处罚决定|市场禁入|被留置|采取留置|"
    r"违规担保|资金占用|债务违约|破产重整|重整受理)"
)
_RE_RED_EARNINGS = re.compile(
    r"(业绩预亏|业绩预告.*(亏损|首亏|续亏)|业绩.*向下修正|下修.*业绩|重大商誉减值|大额资产减值)"
)

_RE_YELLOW_REGULATORY = re.compile(
    r"(问询函|监管函|警示函|关注函|监管工作函|纪律处分|通报批评|重大诉讼|重大仲裁)"
)
_RE_YELLOW_EARNINGS = re.compile(
    r"(业绩预减|业绩快报.*(下降|下滑|亏损)|计提.*资产减值|计提.*信用减值|商誉减值)"
)
_RE_EARNINGS_POSITIVE_GUARD = re.compile(r"(预增|扭亏|预盈|业绩增长|同比增长)")

_RE_REDUCTION_HIT = re.compile(
    r"(减持计划|减持股份预披露|预披露.*减持|拟减持|大宗交易减持|集中竞价减持|询价转让|股东减持|董事.*减持|高管.*减持)"
)
_RE_REDUCTION_GUARD = re.compile(
    r"(不减持|承诺不减持|终止减持|取消减持|提前终止减持|未减持|减持计划实施完毕|减持结果|回购注销|增持计划)"
)

_RE_UNLOCK_ANN = re.compile(r"(限售股.*上市流通|首发.*限售.*流通|非公开发行.*限售.*流通)")

_RE_INDEX_ADJUST = re.compile(
    r"(重要指数调整|指数.*(调整|调样|调出|剔除)|"
    r"(富时|FTSE|MSCI|沪深300|中证500|中证A500|中证1000|恒生).*?(调整|调出|剔除|生效|变更|纳入)|"
    r"成分股.*?(调整|调出|剔除))"
)
_RE_INDEX_FUTURES_NOISE = re.compile(r"(指数期货|期指|主力合约|夜盘)")
_RE_INDEX_EXCLUSION = re.compile(r"(调出|剔除|移出)")


def _cache_file() -> Path:
    try:
        cfg = load_pipeline_config()
        state_dir = Path(cfg["paths"]["state_dir"])
    except Exception:
        state_dir = PROJECT_ROOT / "storage" / "production" / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return state_dir / "event_risk_cache.json"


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
    fd, tmp_name = tempfile.mkstemp(prefix=".erisk_", suffix=".tmp", dir=str(path.parent))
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


def _code6(inst: str) -> str:
    s = normalize_instrument(inst)
    return s[2:8] if len(s) >= 8 and s[:2] in {"SH", "SZ", "BJ"} else "".join(c for c in s if c.isdigit())[-6:]


def _sina_symbol(inst: str) -> str:
    s = normalize_instrument(inst)
    return s.lower()


def _safe_float(v: Any) -> float | None:
    if v is None or v == "":
        return None
    try:
        f = float(v)
        return f if f == f else None
    except Exception:
        return None


def _parse_iso_date(text: str | None) -> date | None:
    if not text:
        return None
    s = str(text).strip()[:10]
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Data Fetchers (graceful per-source degradation)
# ---------------------------------------------------------------------------

def _fetch_em_announcements(code_to_inst: dict[str, str], timeout: int = 6) -> dict[str, list[dict[str, Any]]]:
    """Batch-fetch recent official A-share announcements from EastMoney."""
    out: dict[str, list[dict[str, Any]]] = {inst: [] for inst in code_to_inst.values()}
    codes = list(code_to_inst.keys())
    if not codes:
        return out

    # Query in chunks of 8 stocks with page_size=80 so busy issuers don't crowd out others
    chunk_size = 8
    for i in range(0, len(codes), chunk_size):
        chunk = codes[i : i + chunk_size]
        try:
            params = urllib.parse.urlencode(
                {
                    "sr": "-1",
                    "page_size": "80",
                    "page_index": "1",
                    "ann_type": "A",
                    "stock_list": ",".join(chunk),
                    "f_node": "0",
                    "s_node": "0",
                }
            )
            req = urllib.request.Request(
                f"{_EM_ANN_URL}?{params}",
                headers={"User-Agent": _UA, "Referer": "https://data.eastmoney.com/"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8", "ignore"))
            rows = (payload.get("data") or {}).get("list") or []
            for row in rows:
                dt_str = str(row.get("notice_date") or "")[:10]
                title = str(row.get("title") or "").strip()
                art_code = str(row.get("art_code") or "").strip()
                cols = [str(c.get("column_name") or "") for c in (row.get("columns") or []) if isinstance(c, dict)]
                for cinfo in row.get("codes") or []:
                    c6 = str(cinfo.get("stock_code") or "").strip()
                    inst = code_to_inst.get(c6)
                    if not inst:
                        continue
                    url = f"https://data.eastmoney.com/notices/detail/{c6}/{art_code}.html" if art_code else ""
                    out[inst].append(
                        {
                            "date": dt_str,
                            "title": title,
                            "columns": cols,
                            "url": url,
                        }
                    )
        except Exception:
            continue
    return out


def _fetch_em_unlocks(
    code_to_inst: dict[str, str],
    ref_date: date,
    timeout: int = 6,
) -> dict[str, list[dict[str, Any]]]:
    """Batch-fetch restricted-share unlock events in [-3d, +14d] from EastMoney."""
    out: dict[str, list[dict[str, Any]]] = {inst: [] for inst in code_to_inst.values()}
    codes = list(code_to_inst.keys())
    if not codes:
        return out

    start_d = (ref_date - timedelta(days=_UNLOCK_LOOKBACK_DAYS)).isoformat()
    end_d = (ref_date + timedelta(days=_UNLOCK_LOOKAHEAD_DAYS)).isoformat()
    quoted = ",".join(f'"{c}"' for c in codes)
    try:
        params = urllib.parse.urlencode(
            {
                "reportName": "RPT_LIFT_STAGE",
                "columns": "SECURITY_CODE,FREE_DATE,FREE_SHARES,FREE_RATIO,LIFT_MARKET_CAP,FREE_SHARES_TYPE",
                "filter": f"(SECURITY_CODE in ({quoted}))(FREE_DATE>='{start_d}')(FREE_DATE<='{end_d}')",
                "sortColumns": "FREE_DATE",
                "sortTypes": "1",
                "pageNumber": 1,
                "pageSize": min(200, max(50, len(codes) * 4)),
            }
        )
        req = urllib.request.Request(
            f"{_EM_DC_URL}?{params}",
            headers={"User-Agent": _UA, "Referer": "https://data.eastmoney.com/"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", "ignore"))
        rows = (payload.get("result") or {}).get("data") or []
        for row in rows:
            c6 = str(row.get("SECURITY_CODE") or "").strip()
            inst = code_to_inst.get(c6)
            if not inst:
                continue
            out[inst].append(
                {
                    "date": str(row.get("FREE_DATE") or "")[:10],
                    "free_ratio": _safe_float(row.get("FREE_RATIO")),
                    "market_cap_wan": _safe_float(row.get("LIFT_MARKET_CAP")),
                    "share_type": str(row.get("FREE_SHARES_TYPE") or "").strip(),
                    "url": f"https://data.eastmoney.com/dxf/detail/{c6}.html",
                }
            )
    except Exception:
        pass
    return out


def _fetch_sina_news_one(inst: str, timeout: int = 5) -> list[dict[str, Any]]:
    """Fetch recent stock-specific news items from Sina Finance."""
    symbol = _sina_symbol(inst)
    url = _SINA_NEWS_URL.format(symbol=symbol)
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": _UA, "Referer": "https://finance.sina.com.cn/"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            html = resp.read().decode("gbk", "ignore")
    except Exception:
        return []

    m = re.search(r'class="datelist"[^>]*>(.*?)</div>', html, re.S)
    if not m:
        return []
    block = m.group(1).replace("&nbsp;", " ")
    pairs = re.findall(
        r"(\d{4}-\d{2}-\d{2})\s+\d{2}:\d{2}\s*<a[^>]+href=[\"']([^\"']+)[\"'][^>]*>(.*?)</a>",
        block,
        re.S,
    )
    items: list[dict[str, Any]] = []
    for dt_str, href, raw_title in pairs[:25]:
        title = unescape(re.sub(r"<[^>]+>", "", raw_title)).strip()
        if title:
            items.append({"date": dt_str, "title": title, "url": href.strip()})
    return items


def fetch_raw_events_batch(
    instruments: list[str],
    *,
    ref_date: date | None = None,
    timeout: int = 6,
) -> dict[str, dict[str, Any]]:
    """Fetch announcements, upcoming unlocks, and stock-specific news for a batch."""
    ref = ref_date or date.today()
    normed = list(dict.fromkeys(normalize_instrument(x) for x in instruments if x))
    code_to_inst = {_code6(i): i for i in normed if len(_code6(i)) == 6}
    if not code_to_inst:
        return {}

    out: dict[str, dict[str, Any]] = {
        inst: {"announcements": [], "unlocks": [], "news": []}
        for inst in code_to_inst.values()
    }

    # Run batch EastMoney calls + per-stock Sina news concurrently
    with ThreadPoolExecutor(max_workers=min(8, max(3, len(code_to_inst) + 2))) as ex:
        fut_ann = ex.submit(_fetch_em_announcements, code_to_inst, timeout)
        fut_lift = ex.submit(_fetch_em_unlocks, code_to_inst, ref, timeout)
        fut_sina = {ex.submit(_fetch_sina_news_one, inst, min(timeout, 5)): inst for inst in code_to_inst.values()}

        try:
            ann_map = fut_ann.result(timeout=timeout + 2)
            for inst, rows in ann_map.items():
                out[inst]["announcements"] = rows
        except Exception:
            pass

        try:
            lift_map = fut_lift.result(timeout=timeout + 2)
            for inst, rows in lift_map.items():
                out[inst]["unlocks"] = rows
        except Exception:
            pass

        for fut in as_completed(fut_sina):
            inst = fut_sina[fut]
            try:
                out[inst]["news"] = fut.result()
            except Exception:
                out[inst]["news"] = []

    return out


# ---------------------------------------------------------------------------
# Pure Rule-Based Classifier (100% deterministic & unit-testable)
# ---------------------------------------------------------------------------

def _classify_announcement_title(title: str, columns: list[str] | None = None) -> tuple[str, str, str] | None:
    """Return (severity, category, category_label) or None if benign."""
    text = f"{title} {' '.join(columns or [])}".strip()
    if not text:
        return None

    if _RE_RED_HALT_DELIST.search(text):
        return ("RED", "HALT_DELIST", "停牌/退市风险")
    if _RE_RED_REGULATORY.search(text):
        return ("RED", "REGULATORY", "监管/立案")
    if _RE_RED_EARNINGS.search(text) and not _RE_EARNINGS_POSITIVE_GUARD.search(title):
        return ("RED", "EARNINGS_WARN", "业绩预亏/下修")

    if _RE_REDUCTION_HIT.search(title) and not _RE_REDUCTION_GUARD.search(title):
        return ("YELLOW", "REDUCTION", "股东减持")
    if _RE_YELLOW_REGULATORY.search(text):
        return ("YELLOW", "REGULATORY", "监管问询")
    if _RE_YELLOW_EARNINGS.search(title) and not _RE_EARNINGS_POSITIVE_GUARD.search(title):
        return ("YELLOW", "EARNINGS_WARN", "业绩预减/减值")
    if _RE_UNLOCK_ANN.search(title):
        return ("YELLOW", "UNLOCK", "限售股解禁")
    if _RE_INDEX_ADJUST.search(title) and not _RE_INDEX_FUTURES_NOISE.search(title):
        sev = "RED" if _RE_INDEX_EXCLUSION.search(title) else "YELLOW"
        return (sev, "INDEX_ADJUST", "指数成分调整")

    return None


def _classify_news_title(title: str, stock_name: str = "") -> tuple[str, str, str] | None:
    """Classify stock-specific external news with strict precision guards."""
    if not title:
        return None

    # 1. Index adjustment / passive-flow shock (FTSE A50, MSCI, CSI300, etc.)
    if _RE_INDEX_ADJUST.search(title) and not _RE_INDEX_FUTURES_NOISE.search(title):
        if _RE_INDEX_EXCLUSION.search(title) and (not stock_name or stock_name in title):
            return ("RED", "INDEX_ADJUST", "指数调出/剔除")
        return ("YELLOW", "INDEX_ADJUST", "指数成分调整")

    # 2. Only flag severe issuer-specific regulatory/halt headlines if stock_name matches (when known)
    if stock_name and stock_name not in title:
        return None

    if _RE_RED_HALT_DELIST.search(title):
        return ("RED", "HALT_DELIST", "停牌/退市风险")
    if _RE_RED_REGULATORY.search(title):
        return ("RED", "REGULATORY", "监管/立案")
    if _RE_REDUCTION_HIT.search(title) and not _RE_REDUCTION_GUARD.search(title):
        return ("YELLOW", "REDUCTION", "股东减持")

    return None


def evaluate_event_risk(
    raw: dict[str, Any] | None,
    *,
    stock_name: str = "",
    ref_date: date | None = None,
    lookback_days: int = _LOOKBACK_DAYS,
) -> dict[str, Any]:
    """Pure rule-based pre-trade event/announcement classifier (GREEN / YELLOW / RED)."""
    if raw is None:
        return {
            "level": "UNKNOWN",
            "label": "待校验",
            "flags": [],
            "events": [],
            "checked_count": 0,
            "summary": "暂未拉取近期公告与事件排雷数据",
        }

    ref = ref_date or date.today()
    cutoff = ref - timedelta(days=lookback_days)
    unlock_start = ref - timedelta(days=_UNLOCK_LOOKBACK_DAYS)
    unlock_end = ref + timedelta(days=_UNLOCK_LOOKAHEAD_DAYS)

    events: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    checked = 0

    # 1. Official announcements (within lookback_days)
    for row in raw.get("announcements") or []:
        dt = _parse_iso_date(row.get("date"))
        if dt is None or dt < cutoff or dt > ref + timedelta(days=1):
            continue
        checked += 1
        title = str(row.get("title") or "").strip()
        hit = _classify_announcement_title(title, row.get("columns"))
        if not hit:
            continue
        sev, cat, cat_label = hit
        dedup_key = (cat, title[:32])
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        events.append(
            {
                "severity": sev,
                "category": cat,
                "category_label": cat_label,
                "date": dt.isoformat(),
                "title": title,
                "source": "东财公告",
                "url": str(row.get("url") or ""),
            }
        )

    # 2. Restricted share unlocks (within [-3d, +14d])
    for row in raw.get("unlocks") or []:
        dt = _parse_iso_date(row.get("date"))
        if dt is None or dt < unlock_start or dt > unlock_end:
            continue
        checked += 1
        ratio = _safe_float(row.get("free_ratio")) or 0.0
        cap_wan = _safe_float(row.get("market_cap_wan")) or 0.0
        cap_yi = cap_wan / 10000.0 if cap_wan > 0 else 0.0
        share_type = str(row.get("share_type") or "限售股")
        # Ignore tiny equity-incentive unlocks (<1% total shares and <500M RMB)
        if ratio < 0.01 and cap_yi < 5.0:
            continue
        sev = "RED" if (ratio >= 0.05 or cap_yi >= 20.0) else "YELLOW"
        days_diff = (dt - ref).days
        when = "今日解禁" if days_diff == 0 else (f"{days_diff}天后解禁" if days_diff > 0 else f"{-days_diff}天前刚解禁")
        title = f"{when}（{dt.strftime('%m-%d')}）：{share_type}占总股本 {ratio*100:.2f}%"
        if cap_yi >= 0.1:
            title += f"，约 {cap_yi:.1f} 亿元"
        dedup_key = ("UNLOCK", dt.isoformat())
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        events.append(
            {
                "severity": sev,
                "category": "UNLOCK",
                "category_label": "大额解禁" if sev == "RED" else "限售解禁",
                "date": dt.isoformat(),
                "title": title,
                "source": "限售解禁",
                "url": str(row.get("url") or ""),
            }
        )

    # 3. Stock-specific news (index adjustments & major external shocks within lookback_days)
    for row in raw.get("news") or []:
        dt = _parse_iso_date(row.get("date"))
        if dt is None or dt < cutoff or dt > ref + timedelta(days=1):
            continue
        checked += 1
        title = str(row.get("title") or "").strip()
        hit = _classify_news_title(title, stock_name=stock_name)
        if not hit:
            continue
        sev, cat, cat_label = hit
        dedup_key = (cat, title[:28])
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        events.append(
            {
                "severity": sev,
                "category": cat,
                "category_label": cat_label,
                "date": dt.isoformat(),
                "title": title,
                "source": "新浪资讯",
                "url": str(row.get("url") or ""),
            }
        )

    # Sort RED before YELLOW, newer before older
    events.sort(key=lambda e: (0 if e["severity"] == "RED" else 1, e["date"]), reverse=False)
    # Within same severity, newest date first
    events.sort(key=lambda e: (0 if e["severity"] == "RED" else 1, -int(e["date"].replace("-", ""))))

    has_red = any(e["severity"] == "RED" for e in events)
    has_yellow = any(e["severity"] == "YELLOW" for e in events)

    if has_red:
        level, label = "RED", "事件红灯"
    elif has_yellow:
        level, label = "YELLOW", "事件提示"
    else:
        level, label = "GREEN", "近7日无雷"

    flags = [f"{e['category_label']}：{e['title']}（{e['date'][5:]}）" for e in events[:4]]
    if events:
        top = events[0]
        extra = f"（共 {len(events)} 条）" if len(events) > 1 else ""
        summary = f"{top['category_label']}：{top['title']}（{top['date'][5:]}）{extra}"
    else:
        summary = f"近 {lookback_days} 日公告、解禁与个股快讯无重大负面事件（已扫 {checked} 条）"

    return {
        "level": level,
        "label": label,
        "flags": flags,
        "events": events[:6],
        "checked_count": checked,
        "summary": summary,
    }


def screen_events_batch(
    instruments: list[str],
    *,
    stock_names: dict[str, str] | None = None,
    force_refresh: bool = False,
    ref_date: date | None = None,
) -> dict[str, dict[str, Any]]:
    """Screen a batch of instruments using 2-hour cache + live fallback."""
    _load_disk_cache()
    now = time.time()
    ref = ref_date or date.today()
    normed = list(dict.fromkeys(normalize_instrument(i) for i in instruments if i))
    missing: list[str] = []
    for inst in normed:
        hit = _MEM_CACHE.get(inst)
        if force_refresh or not hit or now - float(hit.get("_ts") or 0.0) > _CACHE_TTL_SEC:
            missing.append(inst)

    if missing:
        fetched = fetch_raw_events_batch(missing, ref_date=ref)
        dirty = False
        for inst, raw in fetched.items():
            raw["_ts"] = now
            raw["_fetched_at"] = datetime.now().isoformat(timespec="seconds")
            _MEM_CACHE[inst] = raw
            dirty = True
        if dirty:
            try:
                _save_disk_cache()
            except Exception:
                pass

    names = stock_names or {}
    results: dict[str, dict[str, Any]] = {}
    for inst in normed:
        results[inst] = evaluate_event_risk(
            _MEM_CACHE.get(inst),
            stock_name=str(names.get(inst) or ""),
            ref_date=ref,
        )
    return results
