"""Event-bound probabilities: each event is calibrated only on its own outcome.

``up_1d`` is close(T+1) > close(T); ``up_5d`` is close(T+5) > close(T). RET5
(T+1 -> T+5) is ranking evidence and never receives a probability here.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime
from typing import Any

from app.core.config import STORAGE_DIR

_LOG = STORAGE_DIR / "prediction_log.jsonl"
MIN_SAMPLES = 30
MIN_DATES = 5
MIN_BUCKET = 10
PRIOR_WEIGHT = 10.0
DIRECTION_BAND = 0.04

EVENTS = {
    "up_1d": {"horizon": 1, "window": "T→T+1", "outcome": "actual_return_1d", "title": "次日上涨"},
    "up_5d": {"horizon": 5, "window": "T→T+5", "outcome": "actual_return_5d", "title": "5日上涨"},
}
RET5_EVENT = {"event_id": "ret5_rank", "horizon": 5, "window": "T+1→T+5", "outcome": "actual_return_t1_t5",
              "title": "RET5 排序旁证"}


def _sigmoid_p(score_0_100: float) -> float:
    x = (float(score_0_100) - 55.0) / 18.0
    return max(0.22, min(0.78, 1.0 / (1.0 + math.exp(-x))))


def load_history() -> list[dict[str, Any]]:
    if not _LOG.exists():
        return []
    rows = []
    for line in _LOG.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def _bucket(p: float) -> int:
    return int(min(max(p, 0.0), 0.999) * 10)


def _raw_of(event_id: str, row: dict[str, Any]) -> float | None:
    ev = (row.get("events") or {}).get(event_id) or {}
    if ev.get("raw_p_up") is not None:
        return float(ev["raw_p_up"])
    if event_id == "up_5d" and not row.get("events") and row.get("percentile") is not None:
        return _sigmoid_p(float(row["percentile"]))
    return None


def provider_days() -> list[str]:
    from pathlib import Path

    from app.core.config import DEFAULT_QLIB_DATA_PATH

    f = Path(DEFAULT_QLIB_DATA_PATH) / "calendars" / "day.txt"
    return f.read_text(encoding="utf-8").split() if f.is_file() else []


def _samples(event_id: str, history: list[dict[str, Any]], asof: str | None,
             calendar: list[str] | None = None) -> list[tuple[float, int, str]]:
    """Outcomes already settled on or before ``asof``."""
    spec = EVENTS[event_id]
    pos = {d: i for i, d in enumerate(calendar or [])}
    out = []
    for r in history:
        ret, day = r.get(spec["outcome"]), str(r.get("asof") or "")
        p = _raw_of(event_id, r)
        if ret is None or p is None or not day or abs(float(ret)) > 1.5:
            continue
        if asof:
            end = r.get(f"{spec['outcome']}_end")
            if end is None and day in pos and pos[day] + spec["horizon"] < len(calendar):
                end = calendar[pos[day] + spec["horizon"]]
            if end is None or end > asof:
                continue
        out.append((p, int(float(ret) > 0), day))
    return out


def probability_event(event_id: str, raw: float | None, *, asof: str | None, engine_version: str,
                      history: list[dict[str, Any]] | None = None, generated_at: str | None = None,
                      data_quality: str = "ok", calendar: list[str] | None = None) -> dict[str, Any]:
    spec = EVENTS[event_id]
    base = {"event_id": event_id, "horizon": spec["horizon"], "window": spec["window"], "title": spec["title"],
            "outcome_field": spec["outcome"], "asof": asof,
            "generated_at": generated_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "engine_version": engine_version}
    if raw is None or not math.isfinite(raw):
        return {**base, "raw_p_up": None, "calibrated_p_up": None, "p_up": None, "p_not_up": None,
                "calibration_version": None, "n_samples": 0, "n_dates": 0, "data_quality": "missing",
                "direction": "unknown", "direction_label": "缺证据", "direction_probability": None,
                "headline": f"{spec['title']}概率缺证据"}
    raw = round(float(raw), 4)
    samples = _samples(event_id, load_history() if history is None else history, asof,
                       provider_days() if calendar is None and asof else calendar)
    dates = {d for _, _, d in samples}
    b = _bucket(raw)
    near = [y for p, y, _ in samples if abs(_bucket(p) - b) <= 1]
    cal, version = None, None
    if len(samples) >= MIN_SAMPLES and len(dates) >= MIN_DATES and len(near) >= MIN_BUCKET:
        cal = round((sum(near) + PRIOR_WEIGHT * raw) / (len(near) + PRIOR_WEIGHT), 4)
        digest = hashlib.sha256(repr(sorted((d, round(p, 4), y) for p, y, d in samples)).encode()).hexdigest()[:10]
        version = f"empirical_bins_v2:{digest}"
    p = cal if cal is not None else raw
    down = round(1.0 - p, 4)
    out = {**base, "raw_p_up": raw, "calibrated_p_up": cal, "p_up": p, "p_not_up": down,
           "calibration_version": version, "n_samples": len(near) if cal is not None else 0,
           "n_dates": len(dates) if cal is not None else 0,
           "data_quality": data_quality if cal is not None else f"uncalibrated:{data_quality}"}
    return {**out, **_direction(spec["title"], p)}


def _direction(title: str, p: float) -> dict[str, Any]:
    if abs(p - 0.5) < DIRECTION_BAND:
        return {"direction": "flat", "direction_label": "方向不明", "direction_probability": None,
                "headline": f"{title}概率约 {p * 100:.0f}%，方向不明"}
    if p > 0.5:
        return {"direction": "up", "direction_label": "偏涨", "direction_probability": p,
                "headline": f"{title}概率约 {p * 100:.0f}%"}
    q = round(1.0 - p, 4)
    return {"direction": "down", "direction_label": "偏弱", "direction_probability": q,
            "headline": f"{title}概率约 {p * 100:.0f}%（未上涨约 {q * 100:.0f}%）"}


def ret5_evidence(percentile: float | None, *, asof: str | None, model_version: str | None,
                  generated_at: str | None = None) -> dict[str, Any]:
    return {"event_id": RET5_EVENT["event_id"], "horizon": 5, "window": RET5_EVENT["window"],
            "title": RET5_EVENT["title"], "outcome_field": RET5_EVENT["outcome"], "asof": asof,
            "generated_at": generated_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "model_version": model_version, "percentile": percentile, "kind": "cross_section_rank",
            "data_quality": "ok" if percentile is not None else "missing",
            "note": "截面相对排序，非次日概率"}


def calibrate_from_percentile(percentile: float | None, *, asof: str | None = None,
                              history: list[dict[str, Any]] | None = None,
                              generated_at: str | None = None,
                              calendar: list[str] | None = None) -> dict[str, Any]:
    raw = None if percentile is None else _sigmoid_p(float(percentile))
    return probability_event("up_5d", raw, asof=asof, engine_version="percentile_sigmoid_v1", history=history,
                             generated_at=generated_at, calendar=calendar)
