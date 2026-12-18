"""简单预测落盘：记录当日倾向，并回填真实收益做校准闭环。"""

from __future__ import annotations

import json
import threading
from datetime import datetime
from typing import Any

import pandas as pd

from app.core.config import DEFAULT_QLIB_DATA_PATH, STORAGE_DIR

_LOCK = threading.Lock()
_PATH = STORAGE_DIR / "prediction_log.jsonl"


def _row_key(r: dict[str, Any]) -> tuple[str, str] | None:
    asof = str(r.get("asof") or "").strip()
    inst = str(r.get("instrument") or "").strip().upper()
    if not asof or not inst:
        return None
    return (asof, inst)


def _merge_row(existing: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    """Merge duplicate (asof, instrument) rows without overwriting initial signal.

    Keeps the earliest logged stance/score so intraday refreshes never rewrite
    history, upgrades source to 'leader' when applicable, and preserves any
    already-filled outcome returns.
    """
    merged = dict(existing)
    if incoming.get("source") == "leader":
        merged["source"] = "leader"
    for field in ("name", "model_score", "percentile", "stance", "direction", "direction_probability", "quality_score"):
        if merged.get(field) is None and incoming.get(field) is not None:
            merged[field] = incoming[field]
    for ret_field in ("actual_return_1d", "actual_return_5d", "actual_return_t1_t5", "filled_at"):
        if merged.get(ret_field) is None and incoming.get(ret_field) is not None:
            merged[ret_field] = incoming[ret_field]
    return merged


def _dedupe_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    order: list[tuple[str, str]] = []
    passthrough: list[dict[str, Any]] = []
    for r in rows:
        k = _row_key(r)
        if k is None:
            passthrough.append(r)
            continue
        if k not in by_key:
            by_key[k] = dict(r)
            by_key[k]["instrument"] = k[1]
            order.append(k)
        else:
            by_key[k] = _merge_row(by_key[k], r)
    return [by_key[k] for k in order] + passthrough


def append_predictions(rows: list[dict[str, Any]]) -> int:
    """Idempotently upsert predictions keyed by (asof, instrument)."""
    if not rows:
        return 0
    _PATH.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _LOCK:
        existing = _dedupe_rows(_read_all())
        by_key: dict[tuple[str, str], int] = {}
        for idx, r in enumerate(existing):
            k = _row_key(r)
            if k is not None:
                by_key[k] = idx
        added = 0
        changed = False
        for r in rows:
            payload = {"logged_at": ts, **r}
            k = _row_key(payload)
            if k is None:
                existing.append(payload)
                added += 1
                changed = True
                continue
            payload["instrument"] = k[1]
            if k in by_key:
                idx = by_key[k]
                merged = _merge_row(existing[idx], payload)
                if merged != existing[idx]:
                    existing[idx] = merged
                    changed = True
            else:
                by_key[k] = len(existing)
                existing.append(payload)
                added += 1
                changed = True
        if changed:
            _write_all(existing)
    return added


def deduplicate_predictions() -> dict[str, int]:
    """Compact prediction_log.jsonl to unique (asof, instrument) rows."""
    with _LOCK:
        raw = _read_all()
        deduped = _dedupe_rows(raw)
        if len(deduped) != len(raw):
            _write_all(deduped)
        return {"before": len(raw), "after": len(deduped), "removed": len(raw) - len(deduped)}


def _read_all() -> list[dict[str, Any]]:
    if not _PATH.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in _PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    return rows


def _write_all(rows: list[dict[str, Any]]) -> None:
    _PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = _PATH.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(_PATH)


def backfill_prediction_outcomes(
    max_rows: int = 500,
    *,
    force_recompute: bool = False,
) -> dict[str, Any]:
    """用 Qlib 行情回填 asof 后 1日(T→T+1)、5日(T→T+5)及标签口径(T+1收→T+5收)收益。"""
    with _LOCK:
        raw_rows = _read_all()
        rows = _dedupe_rows(raw_rows)
        deduped_changed = len(rows) != len(raw_rows)

        def _needs_fill(r: dict[str, Any]) -> bool:
            if not r.get("asof") or not r.get("instrument"):
                return False
            if force_recompute:
                return True
            if r.get("actual_return_5d") is None or r.get("actual_return_t1_t5") is None:
                return True
            # Guard against legacy unadjusted price corruption (e.g. >150% in 5d)
            r5 = r.get("actual_return_5d")
            if r5 is not None and abs(float(r5)) > 1.5:
                return True
            return False

        pending = [r for r in rows if _needs_fill(r)][-max_rows:]
        if not pending:
            if deduped_changed:
                _write_all(rows)
            filled = sum(1 for r in rows if r.get("actual_return_5d") is not None)
            return {"updated": 0, "filled_total": filled, "pending": 0}

        instruments = sorted({str(r["instrument"]) for r in pending})
        asofs = [pd.Timestamp(str(r["asof"])) for r in pending]
        start = (min(asofs) - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
        end = (max(asofs) + pd.Timedelta(days=40)).strftime("%Y-%m-%d")

        try:
            import qlib
            from qlib.constant import REG_CN
            from qlib.data import D

            qlib.init(provider_uri=DEFAULT_QLIB_DATA_PATH, region=REG_CN)
            df = D.features(instruments, ["$close"], start_time=start, end_time=end, freq="day")
        except Exception as e:
            if deduped_changed:
                _write_all(rows)
            return {"updated": 0, "filled_total": 0, "pending": len(pending), "error": str(e)}

        closes: dict[str, pd.Series] = {}
        if df is not None and not df.empty and isinstance(df.index, pd.MultiIndex):
            for inst, g in df.groupby(level=0):
                s = g.droplevel(0)["$close"].sort_index()
                closes[str(inst)] = s

        updated = 0
        for r in rows:
            if not _needs_fill(r):
                continue
            inst = str(r.get("instrument") or "")
            asof = r.get("asof")
            if not inst or not asof or inst not in closes:
                continue
            s = closes[inst].dropna()
            if s.empty:
                continue
            t0 = pd.Timestamp(asof)
            # 用 asof 当日或之前最近收盘作基准
            base_idx = s.index[s.index <= t0]
            if len(base_idx) == 0:
                continue
            base = float(s.loc[base_idx[-1]])
            fut = s[s.index > base_idx[-1]]
            row_changed = False
            if len(fut) >= 1 and base:
                val_1d = round(float(fut.iloc[0]) / base - 1.0, 6)
                if r.get("actual_return_1d") != val_1d:
                    r["actual_return_1d"] = val_1d
                    row_changed = True
            if len(fut) >= 5 and base:
                val_5d = round(float(fut.iloc[4]) / base - 1.0, 6)
                c1 = float(fut.iloc[0])
                val_t1_t5 = round(float(fut.iloc[4]) / c1 - 1.0, 6) if c1 else None
                if r.get("actual_return_5d") != val_5d or r.get("actual_return_t1_t5") != val_t1_t5:
                    r["actual_return_5d"] = val_5d
                    if val_t1_t5 is not None:
                        r["actual_return_t1_t5"] = val_t1_t5
                    r["filled_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    row_changed = True
            if row_changed:
                updated += 1

        if updated or deduped_changed:
            _write_all(rows)
        filled = sum(1 for x in rows if x.get("actual_return_5d") is not None)
        return {"updated": updated, "filled_total": filled, "pending": max(0, len(pending) - updated)}


def learning_stats() -> dict[str, Any]:
    rows = _dedupe_rows(_read_all())
    filled_5d = [r for r in rows if r.get("actual_return_5d") is not None]
    filled_1d = [r for r in rows if r.get("actual_return_1d") is not None]
    filled_t1_t5 = [r for r in rows if r.get("actual_return_t1_t5") is not None]
    if not filled_5d and not filled_1d:
        return {
            "logged": len(rows),
            "filled": 0,
            "buy_n": 0,
            "buy_hit_rate_5d": None,
            "buy_n_1d": 0,
            "buy_hit_rate_1d": None,
            "buy_n_t1_t5": 0,
            "buy_hit_rate_t1_t5": None,
            "sell_n": 0,
            "sell_hit_rate_5d": None,
            "note": "尚无回填样本；持续记录后可经验校准",
        }
    buys_5d = [r for r in filled_5d if r.get("stance") == "BUY"]
    buy_hits_5d = sum(1 for r in buys_5d if float(r.get("actual_return_5d") or 0) > 0)
    buys_1d = [r for r in filled_1d if r.get("stance") == "BUY"]
    buy_hits_1d = sum(1 for r in buys_1d if float(r.get("actual_return_1d") or 0) > 0)
    buys_t1_t5 = [r for r in filled_t1_t5 if r.get("stance") == "BUY"]
    buy_hits_t1_t5 = sum(1 for r in buys_t1_t5 if float(r.get("actual_return_t1_t5") or 0) > 0)
    sell = [r for r in filled_5d if r.get("stance") == "SELL"]
    sell_hits = sum(1 for r in sell if float(r.get("actual_return_5d") or 0) < 0)

    parts = [f"去重已回填 {len(filled_5d)}/{len(rows)}"]
    if buys_1d:
        parts.append(f"BUY次日 {buy_hits_1d}/{len(buys_1d)}({buy_hits_1d / len(buys_1d) * 100:.0f}%)")
    if buys_t1_t5:
        parts.append(
            f"T+1→T+5 {buy_hits_t1_t5}/{len(buys_t1_t5)}({buy_hits_t1_t5 / len(buys_t1_t5) * 100:.0f}%)"
        )
    elif buys_5d:
        parts.append(f"5日 {buy_hits_5d}/{len(buys_5d)}({buy_hits_5d / len(buys_5d) * 100:.0f}%)")

    return {
        "logged": len(rows),
        "filled": len(filled_5d),
        "buy_n": len(buys_5d),
        "buy_hit_rate_5d": None if not buys_5d else round(buy_hits_5d / len(buys_5d), 3),
        "buy_n_1d": len(buys_1d),
        "buy_hit_rate_1d": None if not buys_1d else round(buy_hits_1d / len(buys_1d), 3),
        "buy_n_t1_t5": len(buys_t1_t5),
        "buy_hit_rate_t1_t5": None if not buys_t1_t5 else round(buy_hits_t1_t5 / len(buys_t1_t5), 3),
        "sell_n": len(sell),
        "sell_hit_rate_5d": None if not sell else round(sell_hits / len(sell), 3),
        "note": "；".join(parts),
    }
