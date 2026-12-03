"""规则健康度：Qlib 高分位（≥70）后 +5/+20 日胜率。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.services.decision_service import load_latest_day_scores
from app.services.backtest_artifact_loader import find_artifact, load_pickle_artifact


_PRED_CACHE: dict[str, pd.DataFrame] = {}


def _load_full_pred(tracking_uri: str) -> tuple[pd.DataFrame | None, list[str]]:
    warnings: list[str] = []
    if tracking_uri in _PRED_CACHE:
        return _PRED_CACHE[tracking_uri], warnings
    meta = load_latest_day_scores(tracking_uri)
    run_id = meta.get("run_id")
    if not run_id:
        return None, meta.get("warnings") or ["no run"]
    art = find_artifact(run_id, ["pred.pkl", "predictions.pkl"], "pred.pkl", tracking_uri)
    path = art.get("resolved_as") or "pred.pkl"
    loaded = load_pickle_artifact(run_id, path, tracking_uri)
    pred = loaded.get("data")
    warnings.extend(loaded.get("warnings") or [])
    if pred is None:
        return None, warnings
    if isinstance(pred, pd.Series):
        df = pred.to_frame("score")
    else:
        df = pred.copy()
    if "score" not in df.columns:
        num = df.select_dtypes(include=[np.number]).columns
        if not len(num):
            return None, warnings + ["no score"]
        df = df[[num[0]]].rename(columns={num[0]: "score"})
    _PRED_CACHE[tracking_uri] = df
    return df, warnings


def qlib_top_rule_health(
    tracking_uri: str,
    instrument: str,
    closes: pd.Series | None,
    *,
    top_pct: float = 0.70,
) -> dict[str, Any]:
    """当该票当日分位≥top_pct 时，统计后续收益胜率。"""
    if closes is None or closes.dropna().empty:
        return {"status": "missing", "label": "无K线", "windows": []}
    df, _ = _load_full_pred(tracking_uri)
    if df is None or not isinstance(df.index, pd.MultiIndex):
        return {"status": "missing", "label": "无历史预测", "windows": []}

    work = df.reset_index()
    cols = list(work.columns)
    # datetime, instrument, score
    dt_col, inst_col = cols[0], cols[1]
    work["datetime"] = pd.to_datetime(work[dt_col], errors="coerce")
    work = work.dropna(subset=["datetime", "score"])
    mine = work[work[inst_col].astype(str) == instrument].sort_values("datetime")
    if mine.empty:
        return {"status": "missing", "label": "预测池无此票历史", "windows": []}

    # daily percentile among all
    work["pct"] = work.groupby("datetime")["score"].rank(pct=True)
    mine = work[work[inst_col].astype(str) == instrument].sort_values("datetime")
    signal_days = mine[mine["pct"] >= top_pct]
    if signal_days.empty:
        return {"status": "insufficient", "label": "历史高分日过少", "windows": []}

    close_s = closes.dropna().sort_index()
    close_s.index = pd.to_datetime(close_s.index)

    windows = []
    for h in (5, 20):
        hits = 0
        n = 0
        for _, row in signal_days.iterrows():
            d = pd.Timestamp(row["datetime"])
            # locate date in closes
            if d not in close_s.index:
                # nearest previous
                prev = close_s.index[close_s.index <= d]
                if len(prev) == 0:
                    continue
                d = prev[-1]
            pos = close_s.index.get_loc(d)
            if isinstance(pos, slice):
                continue
            if isinstance(pos, np.ndarray):
                pos = int(pos[-1])
            if pos + h >= len(close_s):
                continue
            fut = float(close_s.iloc[pos + h] / close_s.iloc[pos] - 1.0)
            n += 1
            if fut > 0:
                hits += 1
        if n == 0:
            continue
        wr = hits / n
        st = "ok" if n >= 5 else "insufficient"
        if st == "ok" and wr < 0.45:
            st = "decaying"
        windows.append({"horizon": h, "n": n, "win_rate": round(wr, 3), "status": st})

    if not windows:
        return {"status": "insufficient", "label": "规则样本不足", "windows": []}
    p = windows[0]
    label = f"高分日后+{p['horizon']}日胜率 {p['win_rate']*100:.0f}%（n={p['n']}）"
    if p["status"] == "decaying":
        label += " · 衰减"
    return {"status": p["status"], "label": label, "windows": windows}
