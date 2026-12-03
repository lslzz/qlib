"""市场状态：沪深300趋势 + CSI300 涨跌广度（无 Redis）。"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

_BULL = 65.0
_BEAR = 35.0
_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}
_TTL = 600


def get_market_state(asof: str | None = None, force: bool = False) -> dict[str, Any]:
    import time

    now = time.time()
    if not force and _CACHE["data"] and now - float(_CACHE["ts"]) < _TTL:
        return _CACHE["data"]
    state = _compute(asof)
    if state.get("regime") != "unknown":
        _CACHE["ts"] = now
        _CACHE["data"] = state
    return state


def _compute(asof: str | None) -> dict[str, Any]:
    trend = _hs300_trend(asof)
    breadth = _breadth(asof)
    valid = [s for s in (trend, breadth) if s is not None]
    if not valid:
        return {
            "regime": "unknown",
            "label": "未知",
            "score": 50.0,
            "trend_score": trend,
            "breadth_score": breadth,
            "reason": "市况数据不足",
            "as_of": asof or datetime.now().strftime("%Y-%m-%d"),
        }
    composite = sum(valid) / len(valid)
    if composite >= _BULL:
        regime, label = "bull", "偏牛"
    elif composite <= _BEAR:
        regime, label = "bear", "偏熊"
    else:
        regime, label = "range", "震荡"
    return {
        "regime": regime,
        "label": label,
        "score": round(composite, 1),
        "trend_score": trend,
        "breadth_score": breadth,
        "reason": _reason(regime, trend, breadth),
        "as_of": asof or datetime.now().strftime("%Y-%m-%d"),
    }


def _hs300_trend(asof: str | None) -> float | None:
    try:
        import qlib
        from qlib.constant import REG_CN
        from qlib.data import D
        from app.core.config import DEFAULT_QLIB_DATA_PATH

        qlib.init(provider_uri=DEFAULT_QLIB_DATA_PATH, region=REG_CN)
        end = asof or pd.Timestamp.today().strftime("%Y-%m-%d")
        start = (pd.Timestamp(end) - pd.Timedelta(days=120)).strftime("%Y-%m-%d")
        df = D.features(["SH000300"], ["$close"], start_time=start, end_time=end, freq="day")
        if df is None or df.empty:
            return None
        s = df["$close"].dropna()
        if isinstance(s.index, pd.MultiIndex):
            s = s.droplevel(0)
        s = s.sort_index()
        if len(s) < 60:
            return None
        last = float(s.iloc[-1])
        ma20 = float(s.iloc[-20:].mean())
        ma60 = float(s.iloc[-60:].mean())
        base = float(s.iloc[-60])
        chg60 = (last / base - 1.0) * 100 if base else 0.0
        score = 50.0
        if last > ma20 > ma60:
            score += 20
        elif last > ma20:
            score += 10
        elif last < ma20 < ma60:
            score -= 20
        elif last < ma20:
            score -= 10
        score += max(-15.0, min(15.0, chg60 / 2.0))
        return round(max(0.0, min(100.0, score)), 1)
    except Exception:
        return None


def _breadth(asof: str | None) -> float | None:
    if not asof:
        return None
    try:
        import qlib
        from qlib.constant import REG_CN
        from qlib.data import D
        from app.core.config import DEFAULT_QLIB_DATA_PATH
        from app.services.leader_service import _is_a_share

        qlib.init(provider_uri=DEFAULT_QLIB_DATA_PATH, region=REG_CN)
        pool = D.list_instruments(D.instruments("csi300"), start_time=asof, end_time=asof, as_list=True)
        pool = [p for p in pool if _is_a_share(p)]
        chg = D.features(pool, ["$change"], start_time=asof, end_time=asof, freq="day")
        if chg is None or chg.empty:
            return None
        s = chg["$change"].dropna()
        adv = int((s > 0).sum())
        dec = int((s < 0).sum())
        breadth = adv / max(adv + dec, 1)
        return round(breadth * 100.0, 1)
    except Exception:
        return None


def _reason(regime: str, trend: float | None, breadth: float | None) -> str:
    bits = []
    if trend is not None:
        bits.append(f"沪深300趋势分 {trend:.0f}")
    if breadth is not None:
        bits.append(f"CSI300涨跌广度 {breadth:.0f}")
    base = {"bull": "市况偏多，可积极跟踪", "bear": "市况偏空，防守为主", "range": "市况震荡，精选个股"}.get(
        regime, "市况不明"
    )
    return base + ("（" + "，".join(bits) + "）" if bits else "")
