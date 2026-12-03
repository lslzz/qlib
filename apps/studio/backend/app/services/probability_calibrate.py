"""分位→涨跌概率：有历史回填用经验校准，否则 Sigmoid 兜底。"""

from __future__ import annotations

import json
import math
from typing import Any

from app.core.config import STORAGE_DIR

_LOG = STORAGE_DIR / "prediction_log.jsonl"
MIN_SAMPLES = 20
FLAT = 0.01


def _sigmoid_fallback(score_0_100: float) -> dict[str, Any]:
    # center 55 → ~50% up
    x = (float(score_0_100) - 55.0) / 18.0
    up = 1.0 / (1.0 + math.exp(-x))
    up = max(0.22, min(0.78, up))
    down = max(0.15, min(0.70, 1.0 - up - 0.12))
    flat = max(0.08, 1.0 - up - down)
    s = up + down + flat
    up, down, flat = up / s, down / s, flat / s
    return {
        "up_probability": round(up, 4),
        "down_probability": round(down, 4),
        "flat_probability": round(flat, 4),
        "calibration_method": "sigmoid_fallback",
        "calibration_samples": 0,
        "confidence": "low",
        "note": "冷启动 Sigmoid；样本积累后可切经验校准",
    }


def _load_filled_rows() -> list[dict[str, Any]]:
    if not _LOG.exists():
        return []
    rows = []
    try:
        for line in _LOG.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("actual_return_5d") is None:
                continue
            if obj.get("percentile") is None and obj.get("quality_score") is None:
                continue
            rows.append(obj)
    except Exception:
        return []
    return rows


def calibrate_from_percentile(percentile: float | None) -> dict[str, Any]:
    score = 50.0 if percentile is None else float(percentile)
    hist = _load_filled_rows()
    if len(hist) < MIN_SAMPLES:
        out = _sigmoid_fallback(score)
        out["score_used"] = score
        return out

    # bucket by 10
    buckets: dict[int, dict[str, int]] = {}
    for r in hist:
        s = float(r.get("percentile") if r.get("percentile") is not None else r.get("quality_score") or 50)
        ret = float(r["actual_return_5d"])
        b = int(min(s // 10, 9)) * 10
        buckets.setdefault(b, {"up": 0, "down": 0, "flat": 0})
        if ret > FLAT:
            buckets[b]["up"] += 1
        elif ret < -FLAT:
            buckets[b]["down"] += 1
        else:
            buckets[b]["flat"] += 1

    b = int(min(score // 10, 9)) * 10
    data = buckets.get(b) or {"up": 0, "down": 0, "flat": 0}
    # smooth with neighbors
    for nb in (b - 10, b + 10):
        if nb in buckets:
            for k in ("up", "down", "flat"):
                data[k] += buckets[nb][k]
    total = data["up"] + data["down"] + data["flat"]
    if total < 5:
        out = _sigmoid_fallback(score)
        out["score_used"] = score
        out["note"] = f"分桶样本不足({total})，用 Sigmoid"
        return out
    up, down, flat = data["up"] / total, data["down"] / total, data["flat"] / total
    conf = "high" if len(hist) >= 80 else ("medium" if len(hist) >= 40 else "low")
    return {
        "up_probability": round(up, 4),
        "down_probability": round(down, 4),
        "flat_probability": round(flat, 4),
        "calibration_method": "empirical_v1",
        "calibration_samples": len(hist),
        "confidence": conf,
        "score_used": score,
        "note": f"基于 {len(hist)} 条已回填预测的经验校准（+5日）",
    }
