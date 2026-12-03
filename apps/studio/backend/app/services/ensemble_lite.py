"""轻量多策略共振（自 lslzz ensemble 精简）：仅用收盘价序列，无外部依赖。"""

from __future__ import annotations

from typing import Any

import pandas as pd


def _rsi(closes: pd.Series, window: int = 14) -> float | None:
    s = closes.dropna()
    if len(s) < window + 1:
        return None
    delta = s.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    g, l = float(gain.iloc[-1]), float(loss.iloc[-1])
    if l == 0:
        return 100.0
    rs = g / l
    return 100.0 - (100.0 / (1.0 + rs))


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def evaluate_from_closes(closes: pd.Series) -> dict[str, Any]:
    s = closes.dropna()
    if len(s) < 30:
        return {
            "side": "flat",
            "strength": "none",
            "is_strong": False,
            "label": "样本不足",
            "votes": [],
            "rsi14": None,
        }

    c = float(s.iloc[-1])
    ma20 = float(s.iloc[-20:].mean())
    ma60 = float(s.iloc[-60:].mean()) if len(s) >= 60 else float(s.mean())
    votes: list[dict[str, Any]] = []

    if c > ma20 > ma60:
        votes.append({"family": "ma", "side": "bull", "detail": "收盘>MA20>MA60"})
    elif c < ma20 < ma60:
        votes.append({"family": "ma", "side": "bear", "detail": "收盘<MA20<MA60"})
    elif c > ma20:
        votes.append({"family": "ma", "side": "bull", "detail": "站上MA20"})
    elif c < ma20:
        votes.append({"family": "ma", "side": "bear", "detail": "跌破MA20"})
    else:
        votes.append({"family": "ma", "side": "flat", "detail": "均线中性"})

    ema12 = _ema(s, 12)
    ema26 = _ema(s, 26)
    dif = ema12 - ema26
    dea = _ema(dif, 9)
    hist = dif - dea
    d_dif, d_dea, h = float(dif.iloc[-1]), float(dea.iloc[-1]), float(hist.iloc[-1])
    if d_dif > d_dea and h >= 0:
        votes.append({"family": "macd", "side": "bull", "detail": "MACD 金叉运行"})
    elif d_dif < d_dea and h <= 0:
        votes.append({"family": "macd", "side": "bear", "detail": "MACD 死叉运行"})
    else:
        votes.append({"family": "macd", "side": "flat", "detail": "MACD 中性"})

    rsi = _rsi(s)
    if rsi is not None:
        if rsi >= 55:
            votes.append({"family": "rsi", "side": "bull", "detail": f"RSI={rsi:.1f} 偏强"})
        elif rsi <= 45:
            votes.append({"family": "rsi", "side": "bear", "detail": f"RSI={rsi:.1f} 偏弱"})
        else:
            votes.append({"family": "rsi", "side": "flat", "detail": f"RSI={rsi:.1f} 中性"})

    bulls = [v for v in votes if v["side"] == "bull"]
    bears = [v for v in votes if v["side"] == "bear"]
    if len(bulls) >= 2 and len(bulls) > len(bears):
        side, strength = "bull", "strong"
    elif len(bears) >= 2 and len(bears) > len(bulls):
        side, strength = "bear", "strong"
    elif len(bulls) == 1 and len(bears) == 0:
        side, strength = "bull", "weak"
    elif len(bears) == 1 and len(bulls) == 0:
        side, strength = "bear", "weak"
    else:
        side, strength = "flat", "none"

    label = {
        ("bull", "strong"): "强信号·偏多",
        ("bear", "strong"): "强信号·偏空",
        ("bull", "weak"): "弱信号·偏多",
        ("bear", "weak"): "弱信号·偏空",
        ("flat", "none"): "无共振",
    }.get((side, strength), "无共振")

    return {
        "side": side,
        "strength": strength,
        "is_strong": strength == "strong",
        "label": label,
        "agree_count": len(bulls if side == "bull" else bears if side == "bear" else []),
        "votes": votes,
        "rsi14": None if rsi is None else round(float(rsi), 1),
        "ma20": round(ma20, 3),
        "ma60": round(ma60, 3),
    }


def price_position_52w(closes: pd.Series) -> float | None:
    s = closes.dropna()
    if len(s) < 20:
        return None
    window = s.iloc[-min(252, len(s)) :]
    lo, hi = float(window.min()), float(window.max())
    if hi <= lo:
        return 50.0
    return round((float(s.iloc[-1]) - lo) / (hi - lo) * 100.0, 1)
