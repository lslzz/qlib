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


def append_predictions(rows: list[dict[str, Any]]) -> int:
    if not rows:
        return 0
    _PATH.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _LOCK:
        with _PATH.open("a", encoding="utf-8") as f:
            for r in rows:
                payload = {"logged_at": ts, **r}
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return len(rows)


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


def backfill_prediction_outcomes(max_rows: int = 500) -> dict[str, Any]:
    """用 Qlib 行情回填 asof 后 1/5 日收益，供经验校准使用。"""
    with _LOCK:
        rows = _read_all()
        pending = [
            r
            for r in rows
            if r.get("asof")
            and r.get("instrument")
            and r.get("actual_return_5d") is None
        ][-max_rows:]
        if not pending:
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
            return {"updated": 0, "filled_total": 0, "pending": len(pending), "error": str(e)}

        closes: dict[str, pd.Series] = {}
        if df is not None and not df.empty and isinstance(df.index, pd.MultiIndex):
            for inst, g in df.groupby(level=0):
                s = g.droplevel(0)["$close"].sort_index()
                closes[str(inst)] = s

        updated = 0
        for r in rows:
            if r.get("actual_return_5d") is not None:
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
            if len(fut) >= 1 and base:
                r["actual_return_1d"] = round(float(fut.iloc[0]) / base - 1.0, 6)
            if len(fut) >= 5 and base:
                r["actual_return_5d"] = round(float(fut.iloc[4]) / base - 1.0, 6)
                r["filled_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                updated += 1

        if updated:
            _write_all(rows)
        filled = sum(1 for x in rows if x.get("actual_return_5d") is not None)
        return {"updated": updated, "filled_total": filled, "pending": max(0, len(pending) - updated)}


def learning_stats() -> dict[str, Any]:
    rows = _read_all()
    filled = [r for r in rows if r.get("actual_return_5d") is not None]
    if not filled:
        return {
            "logged": len(rows),
            "filled": 0,
            "buy_hit_rate_5d": None,
            "note": "尚无回填样本；持续记录后可经验校准",
        }
    buys = [r for r in filled if r.get("stance") == "BUY"]
    buy_hits = sum(1 for r in buys if float(r.get("actual_return_5d") or 0) > 0)
    sell = [r for r in filled if r.get("stance") == "SELL"]
    sell_hits = sum(1 for r in sell if float(r.get("actual_return_5d") or 0) < 0)
    return {
        "logged": len(rows),
        "filled": len(filled),
        "buy_n": len(buys),
        "buy_hit_rate_5d": None if not buys else round(buy_hits / len(buys), 3),
        "sell_n": len(sell),
        "sell_hit_rate_5d": None if not sell else round(sell_hits / len(sell), 3),
        "note": f"已回填 {len(filled)}/{len(rows)}；BUY+5日胜率 "
        f"{('n/a' if not buys else f'{buy_hits}/{len(buys)}')}",
    }
