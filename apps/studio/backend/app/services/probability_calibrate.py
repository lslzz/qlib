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
CALIBRATOR = "empirical_bins_v3"
ENGINE_1D = "heuristic_v1+qlib"
ENGINE_5D = "percentile_sigmoid_v1"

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
    """Legacy-compatible reading; strict calibration never uses the percentile fallback."""
    ev = (row.get("events") or {}).get(event_id) or {}
    if ev.get("raw_p_up") is not None:
        return float(ev["raw_p_up"])
    if event_id == "up_5d" and not row.get("events") and row.get("percentile") is not None:
        return _sigmoid_p(float(row["percentile"]))
    return None


def provider_days() -> list[str]:
    from pathlib import Path

    from app.core.config import qlib_data_path

    f = Path(qlib_data_path()) / "calendars" / "day.txt"
    return f.read_text(encoding="utf-8").split() if f.is_file() else []


def market_sessions() -> list[str]:
    """Past and scheduled sessions; empty when no forward calendar is known."""
    from app.core.config import qlib_data_path
    from app.services.production.time_contract import exchange_calendar

    try:
        from app.services.production.config import load_pipeline_config

        data = load_pipeline_config().get("data") or {}
    except Exception:
        data = {}
    ahead, _ = exchange_calendar({"data": data, "paths": {"provider_uri": qlib_data_path()}})
    return sorted(set(provider_days()) | set(ahead)) if ahead else []


def session_after(days: list[str], day: str, n: int = 1) -> str | None:
    import bisect

    i = bisect.bisect_left(days, day)
    if i >= len(days) or days[i] != day or i + n >= len(days):
        return None
    return days[i + n]


def _ts(v: Any) -> str | None:
    try:
        return datetime.strptime(str(v), "%Y-%m-%d %H:%M:%S").strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError):
        return None


def _settlement(row: dict[str, Any], event_id: str, cutoff: str) -> dict[str, Any] | None:
    known = [x for x in (row.get("settlements") or {}).get(event_id) or []
             if (t := _ts(x.get("available_at"))) and t <= cutoff]
    return known[-1] if known else None


def admit_samples(event_id: str, history: list[dict[str, Any]], *, asof: str | None, cutoff: str,
                  engine_version: str, model_version: str | None, calendar: list[str] | None = None
                  ) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Formal, on-time, same-version records whose outcome was known by ``cutoff``."""
    spec = EVENTS[event_id]
    days = list(calendar or [])
    out: list[dict[str, Any]] = []
    excluded: dict[str, int] = {}
    seen: set[tuple[str, str]] = set()

    def drop(why: str) -> None:
        excluded[why] = excluded.get(why, 0) + 1

    for r in history:
        evs = r.get("events")
        if not evs:
            drop("legacy_percentile" if r.get("percentile") is not None else "no_events")
            continue
        ev = evs.get(event_id)
        if not ev or ev.get("event_id") != event_id or ev.get("outcome_field") != spec["outcome"]:
            drop("wrong_event")
            continue
        if r.get("record_kind") != "formal":
            drop("diagnostic_record" if r.get("record_kind") else "time_unknown")
            continue
        if ev.get("engine_version") != engine_version or (r.get("model_bundle") or r.get("model_version")) != model_version:
            drop("other_version")
            continue
        day, inst = str(r.get("asof") or ""), str(r.get("instrument") or "")
        p = ev.get("raw_p_up")
        if not day or not inst or not r.get("record_id") or p is None or not 0 <= float(p) <= 1:
            drop("incomplete_record")
            continue
        gen, com, deadline = _ts(r.get("generated_at")), _ts(r.get("committed_at")), _ts(r.get("deadline"))
        if not (gen and com and deadline):
            drop("time_unknown")
            continue
        nxt = session_after(days, day)
        if nxt:
            deadline = min(deadline, f"{nxt} 09:30:00")
        if not (f"{day} 15:00:00" <= gen <= com < deadline):
            drop("late")
            continue
        target = ev.get("target_session")
        if not target or (days and day in days and session_after(days, day, spec["horizon"]) not in (None, target)):
            drop("wrong_target")
            continue
        if (day, inst) in seen:
            drop("duplicate")
            continue
        seen.add((day, inst))
        if asof and (day >= asof or target > asof):
            drop("immature")
            continue
        st = _settlement(r, event_id, cutoff)
        if st is None:
            drop("outcome_not_yet_known" if (r.get("settlements") or {}).get(event_id) else "immature")
            continue
        ret = st.get("value")
        if st.get("target_session") != target or ret is None or not math.isfinite(float(ret)) or abs(float(ret)) > 1.5:
            drop("invalid_outcome")
            continue
        out.append({"p": float(p), "y": int(float(ret) > 0), "day": day, "instrument": inst, "target": target,
                    "record_id": r["record_id"], "available_at": st["available_at"],
                    "calibrated": ev.get("calibrated_p_up"), "calibration_version": ev.get("calibration_version"),
                    "generated_at": gen, "source": r.get("source")})
    return out, dict(sorted(excluded.items()))


def _fit(raw: float, samples: list[dict[str, Any]]) -> tuple[float | None, int, str | None]:
    b = _bucket(raw)
    near = [x["y"] for x in samples if abs(_bucket(x["p"]) - b) <= 1]
    dates = {x["day"] for x in samples}
    if len(samples) < MIN_SAMPLES:
        return None, len(near), "insufficient_samples"
    if len(dates) < MIN_DATES:
        return None, len(near), "insufficient_dates"
    if len(near) < MIN_BUCKET:
        return None, len(near), "insufficient_bucket"
    return round((sum(near) + PRIOR_WEIGHT * raw) / (len(near) + PRIOR_WEIGHT), 4), len(near), None


def training_cutoff(asof: str | None, generated_at: str, calendar: list[str] | None) -> str:
    """Outcomes must be known when this prediction was made and before its own window opens."""
    if not asof:
        return generated_at
    nxt = session_after(list(calendar or []), asof)
    limit = f"{nxt} 09:30:00" if nxt else f"{asof} 23:59:59"
    return min(generated_at, limit)


def probability_event(event_id: str, raw: float | None, *, asof: str | None, engine_version: str,
                      history: list[dict[str, Any]] | None = None, generated_at: str | None = None,
                      data_quality: str = "ok", calendar: list[str] | None = None,
                      model_version: str | None = None, admitted: tuple | None = None) -> dict[str, Any]:
    spec = EVENTS[event_id]
    gen = generated_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cal_days = provider_days() if calendar is None and asof else list(calendar or [])
    base = {"event_id": event_id, "horizon": spec["horizon"], "window": spec["window"], "title": spec["title"],
            "outcome_field": spec["outcome"], "asof": asof, "generated_at": gen, "engine_version": engine_version,
            "model_version": model_version,
            "target_session": session_after(cal_days, str(asof)[:10], spec["horizon"]) if asof else None}
    if raw is None or not math.isfinite(raw):
        return {**base, "raw_p_up": None, "calibrated_p_up": None, "p_up": None, "p_not_up": None,
                "calibration_version": None, "n_samples": 0, "n_dates": 0, "data_quality": "missing",
                "calibration_status": "missing", "calibration_reason": "no_input",
                "direction": "unknown", "direction_label": "缺证据", "direction_probability": None,
                "headline": f"{spec['title']}概率缺证据"}
    raw = round(float(raw), 4)
    cutoff = training_cutoff(asof, gen, cal_days)
    if admitted is None:
        admitted = admit_samples(event_id, load_history() if history is None else history, asof=asof, cutoff=cutoff,
                                 engine_version=engine_version, model_version=model_version, calendar=cal_days)
    samples, excluded = admitted
    dates = {x["day"] for x in samples}
    cal, n_near, why = _fit(raw, samples)
    version = None
    if cal is not None:
        body = [CALIBRATOR, event_id, engine_version, model_version,
                sorted((x["record_id"], round(x["p"], 4), x["y"]) for x in samples)]
        version = f"{CALIBRATOR}:{hashlib.sha256(repr(body).encode()).hexdigest()[:10]}"
    p = cal if cal is not None else raw
    down = round(1.0 - p, 4)
    out = {**base, "raw_p_up": raw, "calibrated_p_up": cal, "p_up": p, "p_not_up": down,
           "calibration_version": version, "n_samples": n_near if cal is not None else 0,
           "n_dates": len(dates) if cal is not None else 0,
           "calibration_status": "calibrated" if cal is not None else "uncalibrated", "calibration_reason": why,
           "admitted_samples": len(samples), "admitted_dates": len(dates), "excluded": excluded,
           "training_cutoff": cutoff, "sample_scope": "watchlist_and_leaders",
           "data_quality": data_quality if cal is not None else f"uncalibrated:{data_quality}"}
    return {**out, **_direction(spec["title"], p)}


def calibration_report(event_id: str, history: list[dict[str, Any]], *, asof: str, cutoff: str,
                       engine_version: str, model_version: str | None, calendar: list[str] | None = None,
                       draws: int = 1000, seed: int = 0) -> dict[str, Any]:
    """Walk-forward Brier comparison on one identical held-out set."""
    import numpy as np

    samples, excluded = admit_samples(event_id, history, asof=asof, cutoff=cutoff, engine_version=engine_version,
                                      model_version=model_version, calendar=calendar)
    held = []
    for day in sorted({x["day"] for x in samples}):
        today = [x for x in samples if x["day"] == day]
        known_at = min(x["generated_at"] for x in today)
        train = [x for x in samples if x["day"] < day and x["target"] <= day and x["available_at"] <= known_at]
        if not train:
            continue
        prior = sum(x["y"] for x in train) / len(train)
        for x in today:
            c, _, _ = _fit(x["p"], train)
            if c is not None:
                held.append({**x, "c": c, "prior": prior})
    out: dict[str, Any] = {"event_id": event_id, "engine_version": engine_version, "model_version": model_version,
                           "calibrator": CALIBRATOR, "asof": asof, "cutoff": cutoff, "admitted": len(samples),
                           "excluded": excluded, "held_out": len(held), "scope": "watchlist_and_leaders",
                           "status": "insufficient_sample"}
    if not held:
        return out
    y = np.array([x["y"] for x in held], float)
    err = {k: (np.array([x[k] for x in held], float) - y) ** 2 for k in ("p", "c", "prior")}
    days = np.array([x["day"] for x in held])
    uniq = sorted(set(days))
    buckets = []
    for b in range(10):
        idx = [i for i, x in enumerate(held) if _bucket(x["c"]) == b]
        if idx:
            buckets.append({"bucket": b / 10, "n": len(idx), "dates": len(set(days[idx])),
                            "predicted": float(np.mean([held[i]["c"] for i in idx])), "observed": float(y[idx].mean())})
    gain = err["p"] - err["c"]
    per = {d: gain[days == d] for d in uniq}
    rng = np.random.default_rng(seed)
    boot = [np.concatenate([per[uniq[i]] for i in rng.integers(0, len(uniq), len(uniq))]).mean() for _ in range(draws)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    out.update(status="measured" if len(held) >= MIN_SAMPLES and len(uniq) >= MIN_DATES else "insufficient_sample",
               instruments=len({x["instrument"] for x in held}), dates=len(uniq),
               brier={"raw": float(err["p"].mean()), "calibrated": float(err["c"].mean()),
                      "base_rate": float(err["prior"].mean())},
               buckets=buckets, brier_gain_ci95={"low": float(lo), "high": float(hi), "method": "date_bootstrap",
                                                 "draws": draws, "seed": seed})
    return out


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
                              calendar: list[str] | None = None, model_version: str | None = None,
                              admitted: tuple | None = None) -> dict[str, Any]:
    raw = None if percentile is None else _sigmoid_p(float(percentile))
    return probability_event("up_5d", raw, asof=asof, engine_version=ENGINE_5D, history=history,
                             generated_at=generated_at, calendar=calendar, model_version=model_version,
                             admitted=admitted)
