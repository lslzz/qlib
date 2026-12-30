"""Leader-stock decision board for A-shares + ETFs (ASTOCK-style)."""

from __future__ import annotations

import json
import time
import urllib.request
from typing import Any

import numpy as np
import pandas as pd

from app.services.board_cache import cache_get, cache_meta, cache_set, refresh_in_background, release_key
from app.services.decision_service import get_decision_overview

_NAME_CACHE: dict[str, str] = {}
_QUOTE_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_QUOTE_TTL = 45.0

# Common A-share ETFs (not in qlib CSI300 pred pool; quoted live)
_ETF_WATCHLIST = [
    ("SH510300", "沪深300ETF"),
    ("SH510500", "中证500ETF"),
    ("SZ159915", "创业板ETF"),
    ("SH588000", "科创50ETF"),
    ("SH512480", "半导体ETF"),
    ("SH512760", "芯片ETF"),
    ("SZ159992", "创新药ETF"),
    ("SH515790", "光伏ETF"),
    ("SH512880", "证券ETF"),
    ("SZ159819", "人工智能ETF"),
]


def _code6(instrument: str) -> str:
    inst = instrument.upper().replace(".", "")
    if inst.startswith(("SH", "SZ")):
        return inst[2:8]
    return "".join(ch for ch in inst if ch.isdigit())[-6:]


def _is_a_share(instrument: str) -> bool:
    """Keep mainland A-shares only (exclude B-share / weird codes)."""
    inst = instrument.upper()
    raw = _code6(inst)
    if not raw.isdigit() or len(raw) != 6:
        return False
    # SH: 60/68 main+STAR; SZ: 00/30 main+ChiNext
    if inst.startswith("SH") and raw.startswith(("60", "68")):
        return True
    if inst.startswith("SZ") and raw.startswith(("00", "30")):
        return True
    if not inst.startswith(("SH", "SZ")):
        if raw.startswith(("60", "68")):
            return True
        if raw.startswith(("00", "30")):
            return True
    return False


def _is_main_board(instrument: str) -> bool:
    """账户可买：仅沪深主板（60/00）。排除创业板 300/301、科创板 688/689。"""
    raw = _code6(instrument)
    if not raw.isdigit() or len(raw) != 6:
        return False
    return raw.startswith(("60", "00"))


def _board_label(instrument: str) -> str:
    raw = _code6(instrument)
    if raw.startswith(("51", "56", "58", "15", "16", "18")):
        return "ETF"
    if raw.startswith(("300", "301")):
        return "创业板"
    if raw.startswith(("688", "689")):
        return "科创板"
    if raw.startswith(("60", "00")):
        return "主板"
    if raw.startswith(("8", "4")) and len(raw) == 6:
        return "北交所"
    return "其他"


def _tradeable_for_user(instrument: str) -> bool:
    """用户权限：可买主板股票；ETF 可观察但不进龙头候选。"""
    return _is_main_board(instrument)


def _sina_symbol(instrument: str) -> str:
    inst = instrument.upper()
    if inst.startswith("SH"):
        return f"sh{inst[2:]}"
    if inst.startswith("SZ"):
        return f"sz{inst[2:]}"
    raw = inst
    return f"sh{raw}" if raw.startswith(("5", "6", "9")) else f"sz{raw}"


def _parse_sina_payload(payload: str) -> dict[str, Any]:
    if not payload:
        return {}
    parts = payload.split(",")
    if len(parts) < 4:
        return {}
    name = parts[0]
    try:
        prev = float(parts[2]) if parts[2] else None
        price = float(parts[3]) if parts[3] else None
    except Exception:
        return {"name": name}
    change = None
    if prev and price and prev != 0:
        change = price / prev - 1.0
    out = {"name": name, "close": price, "change": change, "prev": prev}
    if len(parts) > 31 and parts[30]:
        out["quote_time"] = f"{parts[30]} {parts[31]}".strip()
    if len(parts) > 32:
        try:
            opened, volume = float(parts[1] or 0), float(parts[8] or 0)
        except ValueError:
            opened, volume = 0.0, 0.0
        out["volume"] = volume
        out["suspended"] = parts[32].strip() in {"02", "03", "-1", "-2", "-3"} or (opened <= 0 and volume <= 0)
    return out


def forget_quotes(instruments: list[str]) -> None:
    """Make the next fetch go to the quote source."""
    for inst in instruments:
        _QUOTE_CACHE.pop(inst, None)


def _fetch_sina_quotes_many(instruments: list[str]) -> dict[str, dict[str, Any]]:
    """Batch Sina quotes; fill per-instrument quote cache."""
    now = time.time()
    out: dict[str, dict[str, Any]] = {}
    need: list[str] = []
    for inst in instruments:
        hit = _QUOTE_CACHE.get(inst)
        if hit and now - hit[0] < _QUOTE_TTL:
            out[inst] = hit[1]
        else:
            need.append(inst)
    if not need:
        return out
    # Sina allows comma-separated list
    for i in range(0, len(need), 40):
        chunk = need[i : i + 40]
        syms = ",".join(_sina_symbol(x) for x in chunk)
        url = f"https://hq.sinajs.cn/list={syms}"
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0",
                    "Referer": "https://finance.sina.com.cn",
                },
            )
            with urllib.request.urlopen(req, timeout=6) as resp:
                text = resp.read().decode("gbk", "ignore")
            # Match on the symbol in each line so a dropped line cannot shift quotes onto other stocks.
            lines = {ln.split("hq_str_", 1)[1].split("=", 1)[0].strip(): ln
                     for ln in text.splitlines() if "hq_str_" in ln and '="' in ln}
            for inst in chunk:
                line = lines.get(_sina_symbol(inst))
                if line is None:
                    out[inst] = {}
                    continue
                payload = line.split('="', 1)[1].rstrip('";\n')
                q = _parse_sina_payload(payload)
                out[inst] = q
                _QUOTE_CACHE[inst] = (now, q)
                if q.get("name"):
                    _NAME_CACHE[inst] = q["name"]
        except Exception:
            for inst in chunk:
                out.setdefault(inst, {})
    return out


def _fetch_sina_quote(instrument: str) -> dict[str, Any]:
    now = time.time()
    hit = _QUOTE_CACHE.get(instrument)
    if hit and now - hit[0] < _QUOTE_TTL:
        return hit[1]
    batch = _fetch_sina_quotes_many([instrument])
    return batch.get(instrument) or {}


def _fetch_stock_name(instrument: str, fallback: str | None = None) -> str:
    if instrument in _NAME_CACHE:
        return _NAME_CACHE[instrument]
    q = _fetch_sina_quote(instrument)
    name = q.get("name") or fallback or instrument
    _NAME_CACHE[instrument] = name
    return name


def _clip01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def _safe_ret(series: pd.Series, n: int) -> float | None:
    if series is None or len(series.dropna()) < n + 1:
        return None
    s = series.dropna()
    try:
        return float(s.iloc[-1] / s.iloc[-(n + 1)] - 1.0)
    except Exception:
        return None


def _ma_bias(series: pd.Series, window: int) -> float | None:
    s = series.dropna()
    if len(s) < window:
        return None
    ma = float(s.iloc[-window:].mean())
    if ma == 0:
        return None
    return float(s.iloc[-1] / ma - 1.0)


def _radar_from_metrics(m: dict[str, Any]) -> dict[str, float]:
    score = m.get("model_score")
    ret5 = m.get("ret_5d") or 0.0
    ret20 = m.get("ret_20d") or 0.0
    vol_ratio = m.get("vol_ratio") or 1.0
    change = m.get("change") or 0.0
    trend = _clip01(0.5 + (ret20 / 0.20)) * 100
    volume = _clip01(vol_ratio / 2.5) * 100
    strength = _clip01(0.5 + float(score or 0.0) * 2.5) * 100
    momentum = _clip01(0.5 + (ret5 / 0.12) * 0.5 + change * 2) * 100
    bias20 = abs(m.get("ma20_bias") or 0.0)
    stability = _clip01(1.0 - bias20 / 0.15) * 100
    return {
        "趋势": round(trend, 1),
        "量能": round(volume, 1),
        "强度": round(strength, 1),
        "动量": round(momentum, 1),
        "稳定性": round(stability, 1),
    }


def _composite_score(radar: dict[str, float], model_score: float | None) -> float:
    base = float(np.mean(list(radar.values()))) if radar else 50.0
    boost = 50.0 + float(model_score or 0.0) * 120.0
    return round(0.65 * base + 0.35 * _clip01(boost / 100) * 100, 1)


def _candidate_advice(c: dict[str, Any], sentiment_label: str) -> str:
    """Plain-language action hint for one leader candidate."""
    name = c.get("name") or c.get("instrument")
    ma5 = c.get("ma5_bias")
    chg = c.get("change")
    score = c.get("model_score") or 0
    parts = [f"【{name}】模型分靠前（{score:.3f}）"]

    if sentiment_label in {"弱", "偏弱"}:
        parts.append("大盘偏弱，不做追高")
    elif sentiment_label in {"强", "偏强"}:
        parts.append("情绪尚可，可按计划观察")
    else:
        parts.append("情绪中性，轻仓试错即可")

    if ma5 is not None:
        if -0.02 <= ma5 <= 0.02:
            parts.append("现价贴近MA5，符合「回踩低吸」观察区")
        elif ma5 > 0.05:
            parts.append("已大幅偏离MA5，建议等回踩再看，不追")
        elif ma5 < -0.03:
            parts.append("跌破MA5较多，先看能否重新站上均线")

    if chg is not None and chg >= 0.09:
        parts.append("接近涨停/大涨，流动性差，不适合追入")
    elif chg is not None and chg <= -0.05:
        parts.append("当日调整较大，优先看承接而非抄底")

    parts.append("模型对应 T+1 尾盘→T+5 持有节奏，次日优先午后/尾盘低吸，不早盘追开盘")
    return "；".join(parts) + "。"


def _market_advice(sentiment: dict[str, Any], picks: list[dict[str, Any]]) -> dict[str, Any]:
    label = sentiment.get("label") or "中性"
    score = sentiment.get("score") or 50
    if label in {"强", "偏强"}:
        stance = "可积极跟踪龙头"
        detail = (
            f"情绪分 {score}（{label}），涨停/强势股活跃。优先看模型高分且回踩MA5的龙头，"
            "仓位可按计划执行，但仍设止损。"
        )
    elif label == "中性":
        stance = "精选个股、控制仓位"
        detail = (
            f"情绪分 {score}（中性）。只做最强的 1～2 只龙头观察，避免发散；"
            "更强调回踩确认，不追连板情绪。"
        )
    else:
        stance = "防守为主、少动多看"
        detail = (
            f"情绪分 {score}（{label}）。不适合猛追热点；可把高分票放进观察池，"
            "等情绪转强或明确回踩企稳再考虑。"
        )

    pick_names = [p.get("name") or p.get("instrument") for p in picks[:2]]
    if pick_names:
        detail += f" 今日主板龙头候选：{'、'.join(pick_names)}。"
    else:
        detail += " 今日无符合权限的主板可买龙头。"

    return {
        "stance": stance,
        "summary": detail,
        "rules": [
            "只做 A 股龙头 + 相关 ETF，不做题材臆测满仓",
            "次日优先等回踩 MA5 附近再观察，不匹配就放弃",
            "涨停/远离均线的票只跟踪不追高",
            "以下内容仅为研究参考，不构成投资建议",
        ],
    }


def _load_market_snapshot(asof: str, instruments: list[str]) -> dict[str, pd.DataFrame]:
    import qlib
    from qlib.constant import REG_CN
    from qlib.data import D
    from app.core.config import qlib_data_path

    qlib.init(provider_uri=qlib_data_path(), region=REG_CN)
    fields = ["$close", "$open", "$high", "$low", "$volume", "$change"]
    start = (pd.Timestamp(asof) - pd.Timedelta(days=60)).strftime("%Y-%m-%d")
    df = D.features(instruments, fields, start_time=start, end_time=asof, freq="day")
    out: dict[str, pd.DataFrame] = {}
    if df is None or df.empty:
        return out
    if isinstance(df.index, pd.MultiIndex):
        for inst, g in df.groupby(level=0):
            out[str(inst)] = g.droplevel(0).sort_index()
    return out


def _market_sentiment(asof: str) -> dict[str, Any]:
    import qlib
    from qlib.constant import REG_CN
    from qlib.data import D
    from app.core.config import qlib_data_path

    qlib.init(provider_uri=qlib_data_path(), region=REG_CN)
    pool = D.list_instruments(D.instruments("csi300"), start_time=asof, end_time=asof, as_list=True)
    pool = [p for p in pool if _is_a_share(p)]
    chg = D.features(pool, ["$change"], start_time=asof, end_time=asof, freq="day")
    if chg is None or chg.empty:
        return {
            "score": 50,
            "label": "中性",
            "limit_up": 0,
            "limit_down": 0,
            "breadth": 0.5,
            "hot_burst": 0,
            "advance": 0,
            "decline": 0,
            "universe": 0,
            "consecutive_limit": 0,
        }

    s = chg["$change"].dropna()
    advance = int((s > 0).sum())
    decline = int((s < 0).sum())
    limit_up = int((s >= 0.095).sum())
    limit_down = int((s <= -0.095).sum())
    breadth = float(advance / max(advance + decline, 1))
    hot_burst = int((s >= 0.07).sum())
    # approximate "连板情绪" with very strong day count proxy
    consecutive_limit = int((s >= 0.098).sum())
    score = int(
        round(
            _clip01(0.35 * breadth + 0.35 * min(limit_up / 30, 1) + 0.30 * min(hot_burst / 40, 1))
            * 100
        )
    )
    if score >= 70:
        label = "强"
    elif score >= 55:
        label = "偏强"
    elif score >= 45:
        label = "中性"
    elif score >= 30:
        label = "偏弱"
    else:
        label = "弱"
    return {
        "score": score,
        "label": label,
        "limit_up": limit_up,
        "limit_down": limit_down,
        "breadth": round(breadth, 2),
        "hot_burst": hot_burst,
        "advance": advance,
        "decline": decline,
        "universe": int(len(s)),
        "consecutive_limit": consecutive_limit,
    }


def _index_quotes_live() -> list[dict[str, Any]]:
    mapping = [
        ("SH000001", "上证指数"),
        ("SH000300", "沪深300"),
        ("SH000905", "中证500"),
        ("SZ399006", "创业板指"),
    ]
    rows = []
    for code, name in mapping:
        q = _fetch_sina_quote(code)
        if not q.get("close"):
            continue
        rows.append(
            {
                "code": code,
                "name": q.get("name") or name,
                "close": round(float(q["close"]), 2),
                "change": None if q.get("change") is None else round(float(q["change"]), 4),
            }
        )
    return rows


def _fetch_hot_sectors(limit: int = 5) -> list[dict[str, Any]]:
    """Eastmoney concept boards: name / pct / leader / leader pct / net inflow."""
    url = (
        "https://push2.eastmoney.com/api/qt/clist/get?"
        "pn=1&pz=30&po=1&np=1&fltt=2&invt=2&fid=f3&fs=m:90+t:3"
        "&fields=f12,f14,f3,f62,f128,f136,f104"
    )
    try:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0",
                "Referer": "https://quote.eastmoney.com/",
            },
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode())
        diff = (data.get("data") or {}).get("diff") or []
    except Exception:
        return []

    # Skip meta / junk boards that are not actionable themes
    skip_kw = (
        "昨日",
        "东方财富热股",
        "连续上涨",
        "高倍数",
        "题材股",
        "最近多板",
        "近期强势",
        "人气龙头",
        "高标股",
        "昨日连板",
        "今日涨停",
    )
    rows = []
    for x in diff:
        name = x.get("f14") or ""
        if any(k in name for k in skip_kw):
            continue
        chg = x.get("f3")
        inflow = x.get("f62")
        leader = x.get("f128") or x.get("f104") or "—"
        leader_chg = x.get("f136")
        # fltt=2 => percent number like 4.5 means +4.5%
        try:
            chg_f = float(chg) / 100.0 if chg is not None else None
        except Exception:
            chg_f = None
        try:
            leader_chg_f = float(leader_chg) / 100.0 if leader_chg is not None else None
        except Exception:
            leader_chg_f = None
        try:
            inflow_f = float(inflow) if inflow is not None else None
        except Exception:
            inflow_f = None
        rows.append(
            {
                "name": name,
                "change": chg_f,
                "net_inflow": inflow_f,
                "leader_name": leader,
                "leader_change": leader_chg_f,
            }
        )
        if len(rows) >= limit:
            break

    for i, r in enumerate(rows, start=1):
        r["rank"] = i
    return rows


def _etf_advice(code: str, name: str, chg: float | None, theme_hint: str) -> str:
    base = f"【{name}】"
    if code in {"SH512480", "SH512760", "SZ159819", "SH588000"}:
        link = "与今日模型高分（算力/半导体方向）可联动观察"
    elif code in {"SH510300", "SH510500", "SZ159915"}:
        link = "宽基敞口，适合情绪回暖时再加大"
    else:
        link = "作主题敞口工具，替代乱买个股"
    if theme_hint:
        link = f"{link}；{theme_hint}"
    if chg is not None and chg >= 0.015:
        action = "今日偏强，已有的可持有跟踪，新开仓勿追尾盘"
    elif chg is not None and chg <= -0.015:
        action = "回调中，先观察不摊大饼"
    else:
        action = "波动不大，可作观察池备用"
    return f"{base}{link}；{action}。"


def _fetch_etf_board(theme_hint: str = "") -> list[dict[str, Any]]:
    rows = []
    codes = [c for c, _ in _ETF_WATCHLIST]
    quotes = _fetch_sina_quotes_many(codes)
    for code, fallback_name in _ETF_WATCHLIST:
        q = quotes.get(code) or {}
        if not q.get("close"):
            continue
        name = q.get("name") or fallback_name
        chg = q.get("change")
        rows.append(
            {
                "instrument": code,
                "name": name,
                "close": round(float(q["close"]), 3),
                "change": None if chg is None else round(float(chg), 4),
                "advice": _etf_advice(code, name, chg, theme_hint),
                "asset_type": "ETF",
            }
        )
    rows.sort(key=lambda x: x.get("change") or -9, reverse=True)
    for i, r in enumerate(rows, start=1):
        r["rank"] = i
    return rows[:8]


def leader_key(tracking_uri: str, topk: int = 2) -> str:
    return f"leaders:{tracking_uri}:{topk}:{release_key()}"


def get_leader_board(tracking_uri: str, topk: int = 2, refresh: bool = False) -> dict[str, Any]:
    cache_key = leader_key(tracking_uri, topk)
    if not refresh:
        fresh = cache_get(cache_key, allow_stale=False)
        if fresh is not None:
            out = dict(fresh)
            warnings = list(out.get("warnings") or [])
            if "cached" not in warnings:
                warnings.append("cached")
            out["warnings"] = list(dict.fromkeys(warnings))
            out["cached"] = True
            out["stale"] = False
            out["cache"] = cache_meta(cache_key, hit=True)
            return out
        stale = cache_get(cache_key, allow_stale=True)
        if stale is not None:
            refresh_in_background(cache_key, lambda: get_leader_board(tracking_uri, topk=topk, refresh=True),
                                  "leaders-swr")
            out = dict(stale)
            warnings = list(out.get("warnings") or [])
            if "stale-cached" not in warnings:
                warnings.append("stale-cached")
            out["warnings"] = list(dict.fromkeys(warnings))
            out["cached"] = True
            out["stale"] = True
            out["cache"] = cache_meta(cache_key, hit=True, stale=True)
            return out
    overview = get_decision_overview(tracking_uri, topk=max(topk * 20, 80))
    asof = overview.get("topk_asof")
    source: dict[str, Any] = {"release_id": None, "scores_status": "unavailable"}
    # Prefer production signal asof when present (overview may still carry legacy run noise)
    try:
        from app.services.production.config import load_pipeline_config
        from app.services.production.publication import current_signal_paths
        import json as _json

        mp = current_signal_paths(load_pipeline_config())["meta"]
        if mp.exists():
            meta = _json.loads(mp.read_text(encoding="utf-8"))
            if meta.get("asof"):
                asof = meta["asof"] or asof
            # Rebuild topk from production scores if overview topk empty/noisy
            from app.services.decision_service import load_latest_day_scores

            prod = load_latest_day_scores(tracking_uri)
            if prod.get("scores"):
                ranked = sorted(prod["scores"].items(), key=lambda x: x[1], reverse=True)
                overview["topk"] = [
                    {"rank": i, "instrument": k, "score": v, "datetime": prod.get("asof")}
                    for i, (k, v) in enumerate(ranked[: max(topk * 20, 80)], start=1)
                ]
                overview["topk_asof"] = prod.get("asof") or asof
                asof = overview["topk_asof"]
                from app.services.focus_service import provenance

                source = {"release_id": prod.get("release_id"), **provenance(prod)}
    except Exception:
        pass
    warnings = [
        w
        for w in (overview.get("warnings") or [])
        if not any(
            str(w).startswith(p) or p in str(w)
            for p in (
                "Could not find port_analysis",
                "Could not find report_normal",
                "No summary metrics",
                "  - ",
                "source=",
                "Available artifacts",
            )
        )
    ]
    empty = {
        "asof": None,
        "run_id": overview.get("run_id"),
        "release_id": source.get("release_id"),
        "provenance": source,
        "universe": "主板可买（已排除创业板/科创板）",
        "strategy_note": "仅推主板最多2只；创业板/科创板因账户权限不纳入可买龙头；次日回踩MA5，不匹配放弃",
        "advice": {
            "stance": "暂无信号",
            "summary": "请先跑最新回测生成预测。",
            "rules": [],
        },
        "sentiment": {},
        "indices": [],
        "candidates": [],
        "hot_sectors": [],
        "etfs": [],
        "hot_leaders": [],
        "summary": overview.get("summary") or {},
        "warnings": warnings or ["无可用信号日期"],
    }
    if not asof:
        return empty

    # 权限过滤：只要主板；创业板/科创板一律不进可买龙头
    top_items = [x for x in (overview.get("topk") or []) if _tradeable_for_user(x["instrument"])]
    if not top_items:
        warnings.append("主板可买池为空（预测高分多在创业板/科创板，已按权限剔除）")
        empty["warnings"] = warnings
        empty["asof"] = asof
        return empty

    instruments = [x["instrument"] for x in top_items]
    snaps = _load_market_snapshot(asof, instruments)
    live_quotes = _fetch_sina_quotes_many(instruments)

    candidates: list[dict[str, Any]] = []
    for item in top_items:
        inst = item["instrument"]
        g = snaps.get(inst)
        close = change = ret5 = ret10 = ret20 = ma5_bias = ma20_bias = vol_ratio = None
        if g is not None and not g.empty:
            close_s = g["$close"]
            close = float(close_s.iloc[-1]) if len(close_s.dropna()) else None
            if "$change" in g.columns and pd.notna(g["$change"].iloc[-1]):
                change = float(g["$change"].iloc[-1])
            ret5 = _safe_ret(close_s, 5)
            ret10 = _safe_ret(close_s, 10)
            ret20 = _safe_ret(close_s, 20)
            ma5_bias = _ma_bias(close_s, 5)
            ma20_bias = _ma_bias(close_s, 20)
            if "$volume" in g.columns and len(g["$volume"].dropna()) >= 6:
                vol = g["$volume"].dropna()
                base = float(vol.iloc[-6:-1].mean())
                vol_ratio = float(vol.iloc[-1] / base) if base > 0 else None

        live = live_quotes.get(inst) or {}
        name = live.get("name") or _NAME_CACHE.get(inst) or inst
        if live.get("close") is not None:
            close = float(live["close"])
        if live.get("change") is not None:
            change = float(live["change"])

        metrics = {
            "model_score": item.get("score"),
            "close": close,
            "change": change,
            "ret_5d": ret5,
            "ret_10d": ret10,
            "ret_20d": ret20,
            "ma5_bias": ma5_bias,
            "ma20_bias": ma20_bias,
            "vol_ratio": vol_ratio,
        }
        radar = _radar_from_metrics(metrics)
        composite = _composite_score(radar, item.get("score"))
        tags = ["#主板", "#可买"]
        if (ret5 or 0) > 0.05:
            tags.append("#短线强势")
        if (ma5_bias or 0) > 0 and (ma20_bias or 0) > 0:
            tags.append("#多头排列")
        if (vol_ratio or 0) > 1.5:
            tags.append("#放量")
        if (item.get("score") or 0) > 0.1:
            tags.append("#模型高分")
        if ma5_bias is not None and -0.02 <= ma5_bias <= 0.02:
            tags.append("#贴近MA5")

        candidates.append(
            {
                "rank": item.get("rank"),
                "instrument": inst,
                "name": name,
                "asset_type": "主板",
                "composite_score": composite,
                "model_score": round(float(item.get("score") or 0), 4),
                "radar": radar,
                "close": None if close is None else round(close, 2),
                "change": None if change is None else round(change, 4),
                "ma5_bias": None if ma5_bias is None else round(ma5_bias, 4),
                "ma20_bias": None if ma20_bias is None else round(ma20_bias, 4),
                "ret_5d": None if ret5 is None else round(ret5, 4),
                "ret_10d": None if ret10 is None else round(ret10, 4),
                "ret_20d": None if ret20 is None else round(ret20, 4),
                "vol_ratio": None if vol_ratio is None else round(vol_ratio, 2),
                "tags": tags,
                "advice": "",  # fill after sentiment
            }
        )

    try:
        sentiment = _market_sentiment(asof)
    except Exception as e:
        sentiment = {"score": 50, "label": "中性", "consecutive_limit": 0}
        warnings.append(f"sentiment failed: {e}")

    label = sentiment.get("label") or "中性"
    weak = label in {"弱", "偏弱"}

    # Always keep model_score as the primary ranking signal; use MA5 / extreme
    # tape conditions only as bounded adjustments so top model picks are never
    # evicted by a hard binary near_ma5 gate.
    def _rank_key(c: dict[str, Any]) -> tuple:
        score = float(c.get("model_score") or 0.0)
        ma5 = c.get("ma5_bias")
        chg = c.get("change")
        adj = 0.0
        # Mild bonus for healthy MA5 pullback within the same score tier
        if ma5 is not None and -0.02 <= ma5 <= 0.025:
            adj += 0.08 if weak else 0.04
        # Penalize unbuyable limit-up / overextended chase setups
        if chg is not None and chg >= 0.085:
            adj -= 0.60
        if ma5 is not None and ma5 > 0.08:
            adj -= 0.50 if weak else 0.35
        # Penalize sharp breakdown falling knives (big red day well below MA5)
        if chg is not None and chg <= -0.05 and ma5 is not None and ma5 < -0.04:
            adj -= 0.50
        return (round(score + adj, 6), score, float(c.get("composite_score") or 0.0))

    ranked = sorted(candidates, key=_rank_key, reverse=True)
    picks = ranked[:topk]
    for i, c in enumerate(picks, start=1):
        c["rank"] = i
        c["advice"] = _candidate_advice(c, label)

    advice = _market_advice(sentiment, picks)

    hot_src = sorted(
        ranked[: max(topk * 2, 10)],
        key=lambda x: ((x.get("change") or -9), (x.get("ret_5d") or -9)),
        reverse=True,
    )[:5]
    hot_leaders = [
        {
            "rank": i,
            "name": c["name"],
            "instrument": c["instrument"],
            "change": c.get("change"),
            "ret_5d": c.get("ret_5d"),
            "composite_score": c.get("composite_score"),
            "tag": (c.get("tags") or ["#关注"])[0],
        }
        for i, c in enumerate(hot_src, start=1)
    ]

    indices = _index_quotes_live()
    hot_sectors = _fetch_hot_sectors(5)
    if not hot_sectors:
        warnings.append("热点板块暂不可用（行情接口繁忙）")
    theme_hint = "今日候选偏算力/半导体，优先相关 ETF" if any(
        n in (p.get("name") or "") for p in picks for n in ("浪潮", "紫光", "芯原", "澜起", "锐捷")
    ) else ""
    etfs = _fetch_etf_board(theme_hint)

    try:
        from app.services.market_state import get_market_state

        market_state = get_market_state(asof)
    except Exception as e:
        market_state = {"regime": "unknown", "label": "未知", "score": 50, "reason": str(e)}
        warnings.append(f"market_state failed: {e}")

    constraint_banner = None
    if market_state.get("regime") == "bear":
        constraint_banner = f"市况{market_state.get('label')}：{market_state.get('reason')}"
    elif market_state.get("regime") == "bull":
        constraint_banner = f"市况{market_state.get('label')}：{market_state.get('reason')}"
    # soft-merge market into advice summary
    if market_state.get("reason") and advice.get("summary"):
        advice["summary"] = f"{advice['summary']}（{market_state['reason']}）"

    if constraint_banner:
        constraint_banner = f"{constraint_banner}；仅主板可买（已排除创业板/科创板）"
    else:
        constraint_banner = "账户权限：仅主板可买；创业板/科创板不展示"

    advice["rules"] = list(advice.get("rules") or [])
    if "只推主板最多2只，创业板/科创板因权限排除" not in advice["rules"]:
        advice["rules"] = [
            "只推主板最多2只，创业板/科创板因权限排除",
            *advice["rules"],
        ]

    # 一眼信号：看 / 等 / 弃
    for c in picks:
        ma5 = c.get("ma5_bias")
        if ma5 is not None and -0.02 <= ma5 <= 0.02 and (c.get("model_score") or 0) > 0:
            c["action"] = "看"
            c["action_hint"] = "贴近MA5，可列入观察"
        elif ma5 is not None and ma5 > 0.05:
            c["action"] = "等"
            c["action_hint"] = "远离均线，先不追"
        else:
            c["action"] = "看"
            c["action_hint"] = "模型偏强，等回踩再定"

    result = {
        "asof": asof,
        "run_id": overview.get("run_id"),
        "release_id": source.get("release_id"),
        "provenance": source,
        "universe": "主板可买（已排除创业板/科创板）",
        "strategy_note": "仅推主板最多2只；权限外板块不给可买建议；次日回踩MA5，不匹配放弃（研究参考）",
        "advice": advice,
        "sentiment": sentiment,
        "market_state": market_state,
        "constraint_banner": constraint_banner,
        "indices": indices,
        "candidates": picks,
        "hot_sectors": hot_sectors,
        "etfs": etfs,
        "hot_leaders": hot_leaders,
        "summary": overview.get("summary") or {},
        "warnings": warnings,
        "cached": False,
    }
    if cache_key == leader_key(tracking_uri, topk):
        cache_set(cache_key, result)
    return {**result, "cache": cache_meta(cache_key, hit=False)}
