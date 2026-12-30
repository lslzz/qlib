"""简单预测落盘：记录当日倾向，并回填真实收益做校准闭环。"""

from __future__ import annotations

import fcntl
import hashlib
import json
import threading
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Callable, Iterator

import pandas as pd

from app.core.config import STORAGE_DIR, qlib_data_path

_LOCK = threading.Lock()
_PATH = STORAGE_DIR / "prediction_log.jsonl"
FORMAL, DIAGNOSTIC = "formal", "diagnostic"
OUTCOMES = {"up_1d": ("actual_return_1d", 1), "up_5d": ("actual_return_5d", 5),
            "ret5_rank": ("actual_return_t1_t5", 5)}


def clock() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@contextmanager
def _writing() -> Iterator[None]:
    """Appends and settlements share one lock across threads and processes."""
    _PATH.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK, _PATH.with_name(_PATH.name + ".lock").open("a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _version_key(r: dict[str, Any]) -> tuple:
    if not r.get("record_kind"):
        return ()
    evs = r.get("events") or {}
    return (r["record_kind"], r.get("model_bundle") or r.get("model_version"),
            tuple(sorted((k, (v or {}).get("engine_version")) for k, v in evs.items())))


def _row_key(r: dict[str, Any]) -> tuple | None:
    asof = str(r.get("asof") or "").strip()
    inst = str(r.get("instrument") or "").strip().upper()
    if not asof or not inst:
        return None
    return (asof, inst, *_version_key(r))


def record_id(r: dict[str, Any]) -> str:
    return "pr-" + hashlib.sha256(repr(_row_key(r)).encode()).hexdigest()[:16]


def _merge_row(existing: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    """Merge duplicate rows without overwriting initial signal.

    Keeps the earliest logged stance/score so intraday refreshes never rewrite
    history, upgrades source to 'leader' when applicable, and preserves any
    already-filled outcome returns.
    """
    merged = dict(existing)
    if incoming.get("source") == "leader":
        merged["source"] = "leader"
    if merged.get("name") is None and incoming.get("name") is not None:
        merged["name"] = incoming["name"]
    if existing.get("record_kind"):
        return merged
    for ret_field in ("actual_return_1d", "actual_return_5d", "actual_return_t1_t5", "filled_at",
                      "actual_return_1d_end", "actual_return_5d_end"):
        if merged.get(ret_field) is None and incoming.get(ret_field) is not None:
            merged[ret_field] = incoming[ret_field]
    return merged


def _dedupe_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key: dict[tuple, dict[str, Any]] = {}
    passthrough: list[dict[str, Any]] = []
    for r in rows:
        k = _row_key(r)
        if k is None:
            passthrough.append(r)
            continue
        if k not in by_key:
            by_key[k] = {**r, "instrument": k[1]}
        else:
            by_key[k] = _merge_row(by_key[k], r)
    return list(by_key.values()) + passthrough


def append_predictions(rows: list[dict[str, Any]], *, stamp: Callable[[dict[str, Any]], dict[str, Any]] | None = None
                       ) -> int:
    """Idempotently append predictions keyed by session, instrument, versions and record kind.

    ``stamp`` runs under the write lock so the commit time it records is the real one.
    """
    if not rows:
        return 0
    with _writing():
        ts = clock()
        existing = _dedupe_rows(_read_all())
        by_key = {k: idx for idx, r in enumerate(existing) if (k := _row_key(r)) is not None}
        added = 0
        changed = False
        for r in rows:
            payload = {"logged_at": ts, **r}
            if stamp is not None:
                payload = stamp(payload)
            k = _row_key(payload)
            if k is None:
                existing.append(payload)
                added += 1
                changed = True
                continue
            payload["instrument"] = k[1]
            if payload.get("record_kind"):
                payload["record_id"] = record_id(payload)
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
    """Compact prediction_log.jsonl to unique records."""
    with _writing():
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


def _close_after(s: pd.Series, k: int, n: int) -> float | None:
    """Close exactly ``n`` sessions ahead; a suspended session stays unsettled."""
    if k + n >= len(s) or pd.isna(s.iloc[k + n]) or not s.iloc[k + n] > 0:
        return None
    return float(s.iloc[k + n])


def _outlier(v: Any) -> bool:
    # Guard against legacy unadjusted price corruption (e.g. >150% in 5d)
    return v is not None and abs(float(v)) > 1.5


def pending_events(r: dict[str, Any]) -> list[str]:
    if not r.get("asof") or not r.get("instrument"):
        return []
    out = []
    for ev, (f, _) in OUTCOMES.items():
        v = r.get(f)
        if v is None or _outlier(v) or (r.get("record_kind") and not (r.get("settlements") or {}).get(ev)):
            out.append(ev)
    return out


def _settle(r: dict[str, Any], ev: str, value: float, target: str, *, at: str, version: str | None,
            reason: str | None) -> bool:
    f, _ = OUTCOMES[ev]
    book = r.setdefault("settlements", {})
    hist = book.setdefault(ev, [])
    prev = hist[-1]["value"] if hist else r.get(f)
    if prev == value and (hist or not r.get("record_kind")):
        return False
    if prev is not None and reason is None:
        return False
    if prev is not None and not hist:
        hist.append({"rev": 0, "value": prev, "target_session": r.get(f"{f}_end"),
                     "available_at": r.get("filled_at"), "data_version": None, "reason": "legacy"})
    hist.append({"rev": len(hist), "value": value, "target_session": target, "available_at": at,
                 "data_version": version, "reason": reason or "initial"})
    r[f] = value
    r[f"{f}_end"] = target
    return True


def _provider_version() -> str | None:
    from app.services.production.publication import data_version

    try:
        from app.services.production.config import load_pipeline_config

        cfg = load_pipeline_config()
        return data_version({"paths": {**cfg["paths"], "provider_uri": qlib_data_path()}})
    except Exception:
        return None


def backfill_prediction_outcomes(
    max_rows: int = 500,
    *,
    force_recompute: bool = False,
    reason: str | None = None,
    through: str | None = None,
) -> dict[str, Any]:
    """用 Qlib 行情回填 asof 后 1日(T→T+1)、5日(T→T+5)及标签口径(T+1收→T+5收)收益。"""
    if force_recompute and not reason:
        reason = "forced_recompute"
    with _writing():
        raw_rows = _read_all()
        rows = _dedupe_rows(raw_rows)
        deduped_changed = len(rows) != len(raw_rows)
        pending = [r for r in rows if r.get("asof") and r.get("instrument")
                   and (force_recompute or pending_events(r))][-max_rows:]
        if not pending:
            if deduped_changed:
                _write_all(rows)
            filled = sum(1 for r in rows if r.get("actual_return_5d") is not None)
            return {"updated": 0, "filled_total": filled, "pending": 0}

        instruments = sorted({str(r["instrument"]) for r in pending})
        asofs = [pd.Timestamp(str(r["asof"])) for r in pending]
        start = (min(asofs) - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
        end = (max(asofs) + pd.Timedelta(days=40)).strftime("%Y-%m-%d")
        if through:
            end = min(end, through)

        try:
            import qlib
            from qlib.constant import REG_CN
            from qlib.data import D

            qlib.init(provider_uri=qlib_data_path(), region=REG_CN)
            df = D.features(instruments, ["$close"], start_time=start, end_time=end, freq="day")
        except Exception as e:
            if deduped_changed:
                _write_all(rows)
            return {"updated": 0, "filled_total": 0, "pending": len(pending), "error": str(e)}

        closes: dict[str, pd.Series] = {}
        if df is not None and not df.empty and isinstance(df.index, pd.MultiIndex):
            for inst, g in df.groupby(level=0):
                closes[str(inst)] = g.droplevel(0)["$close"].sort_index()

        sessions = pd.DatetimeIndex(sorted(df.index.get_level_values(1).unique())) if closes else pd.DatetimeIndex([])
        cal_fn = getattr(D, "calendar", None)
        if closes and cal_fn is not None:
            sessions = pd.DatetimeIndex(cal_fn(start_time=start, end_time=end))
        if through:
            sessions = sessions[sessions <= pd.Timestamp(through)]
        version = _provider_version() if any(r.get("record_kind") for r in pending) else None
        at = clock()
        updated = 0
        for r in pending:
            inst = str(r.get("instrument") or "")
            asof = r.get("asof")
            if not inst or not asof or inst not in closes:
                continue
            if r.get("record_kind") and (cal_fn is None or not version):
                continue
            s = closes[inst].reindex(sessions)
            k = sessions.searchsorted(pd.Timestamp(asof))
            if k >= len(sessions) or sessions[k] != pd.Timestamp(asof) or pd.isna(s.iloc[k]) or not s.iloc[k]:
                continue
            base = float(s.iloc[k])
            c1, c5 = (_close_after(s, k, n) for n in (1, 5))
            vals = {"up_1d": (c1 / base - 1.0) if c1 else None, "up_5d": (c5 / base - 1.0) if c5 else None,
                    "ret5_rank": (c5 / c1 - 1.0) if c1 and c5 else None}
            row_changed = False
            for ev, v in vals.items():
                if v is None:
                    continue
                f, n = OUTCOMES[ev]
                target = str(sessions[k + n].date())
                want = ((r.get("events") or {}).get(ev) or {}).get("target_session")
                if want and want != target:
                    continue
                why = reason if force_recompute else ("outlier_repair" if _outlier(r.get(f)) else None)
                row_changed |= _settle(r, ev, round(v, 6), target, at=at, version=version, reason=why)
            if row_changed:
                if c5:
                    r["filled_at"] = at
                updated += 1

        if updated or deduped_changed:
            _write_all(rows)
        filled = sum(1 for x in rows if x.get("actual_return_5d") is not None)
        left: dict[str, int] = {}
        for x in pending:
            for ev in pending_events(x):
                left[ev] = left.get(ev, 0) + 1
        return {"updated": updated, "filled_total": filled, "pending": max(0, len(pending) - updated),
                "pending_events": left, "data_version": version}


def learning_stats() -> dict[str, Any]:
    seen: dict[tuple, dict[str, Any]] = {}
    for r in _dedupe_rows(_read_all()):
        if r.get("record_kind") != DIAGNOSTIC:
            seen.setdefault((r.get("asof"), r.get("instrument")), r)
    rows = list(seen.values())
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
