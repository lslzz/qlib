"""短周期方向概率（自 lslzz 移植，Qlib 主信号可注入 quality_score）。

诚实边界：heuristic_v1，概率夹在 28%–72%，不是点预测涨跌幅。
"""

from __future__ import annotations

import math
from typing import Any

PROB_MIN = 0.28
PROB_MAX = 0.72
TEMPERATURE = 2.2
FLAT_BAND = 0.04


def _clamp(p: float) -> float:
    return max(PROB_MIN, min(PROB_MAX, p))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def estimate_next_day_up_probability(features: dict[str, Any]) -> dict[str, Any]:
    """features: ret_1d(%), ret_5d(%), rsi14, vol_ratio, ma_bull, above_ma20,
    price_position_52w, quality_score(0-100), qlib_score(optional).
    """
    ret_1d = float(features.get("ret_1d") or 0.0)
    ret_5d = float(features.get("ret_5d") or 0.0)
    rsi = float(features.get("rsi14") or 50.0)
    vol_ratio = float(features.get("vol_ratio") or 1.0)
    ma_bull = bool(features.get("ma_bull"))
    above_ma20 = bool(features.get("above_ma20"))
    pos = features.get("price_position_52w")
    q = float(features.get("quality_score") or 50.0)
    qlib_score = features.get("qlib_score")

    score = 0.0
    score += max(-1.0, min(1.0, -ret_1d / 7.0))
    score += max(-0.7, min(0.7, -ret_5d / 18.0))
    score += max(-0.9, min(0.9, (50.0 - rsi) / 28.0))
    if ma_bull:
        score += 0.18
    if above_ma20:
        score += 0.12
    else:
        score -= 0.12
    if 0.9 <= vol_ratio <= 2.2:
        score += 0.1
    elif vol_ratio >= 3.5:
        score -= 0.22
    if pos is not None:
        pos_f = float(pos)
        if pos_f <= 35:
            score += 0.18
        elif pos_f >= 80:
            score -= 0.28
    score += max(-0.22, min(0.22, (q - 55) / 100.0))
    # Qlib 截面分：主信号加权（相对强弱）
    if qlib_score is not None:
        score += max(-0.45, min(0.45, float(qlib_score) * 2.2))

    uncapped = _sigmoid(score / TEMPERATURE)
    up_side = _clamp(uncapped)
    down_side = _clamp(1.0 - uncapped)

    flat = 0.12 + 0.08 * (1.0 - abs(up_side - 0.5) * 2)
    up = up_side * (1.0 - flat)
    down = down_side * (1.0 - flat)
    s = up + down + flat
    up, down, flat = up / s, down / s, flat / s

    delta = uncapped - 0.5
    if abs(delta) < FLAT_BAND:
        direction = "flat"
        direction_label = "震荡"
        direction_probability = round(0.5 + abs(delta), 4)
        headline = "次日方向不明，偏震荡"
    elif delta > 0:
        direction = "up"
        direction_label = "涨"
        direction_probability = round(up_side, 4)
        headline = f"次日偏涨，概率约 {direction_probability * 100:.0f}%"
    else:
        direction = "down"
        direction_label = "跌"
        direction_probability = round(down_side, 4)
        headline = f"次日偏跌，概率约 {direction_probability * 100:.0f}%"

    confidence = "medium" if abs(delta) >= 0.08 else "low"
    return {
        "direction": direction,
        "direction_label": direction_label,
        "direction_probability": direction_probability,
        "headline": headline,
        "up_probability": round(up, 4),
        "down_probability": round(down, 4),
        "flat_probability": round(flat, 4),
        "horizon_days": 1,
        "calibration_method": "heuristic_v1+qlib",
        "confidence": confidence,
        "score_raw": round(score, 4),
        "p_up_raw": round(_clamp(uncapped), 4),
        "note": (
            f"{headline}；概率夹在 {int(PROB_MIN * 100)}–{int(PROB_MAX * 100)}%，"
            "以 Qlib 相对强弱为主、量价为辅，非涨跌幅点预测"
        ),
    }
