"""轻量回溯：历史高分日 → 后续收益兑现率（防未来：只用截至 as_of 的收盘）。"""

from __future__ import annotations

from typing import Any

import pandas as pd


def evaluate_score_retrospective(
    closes: pd.Series | None,
    *,
    horizons: tuple[int, ...] = (5, 20),
    samples: int = 24,
) -> dict[str, Any]:
    """用「收盘相对 MA20」作轻量当时偏向，检验后续收益。"""
    if closes is None:
        return {"status": "missing", "windows": [], "label": "无K线，无法回溯"}
    s = closes.dropna().sort_index()
    if len(s) < 80:
        return {"status": "insufficient", "windows": [], "label": "样本不足"}

    # candidate asof indices: every ~5 bars in the last year-ish
    idxs = list(range(60, len(s) - max(horizons) - 1, 5))
    idxs = idxs[-samples:]
    windows = []
    for h in horizons:
        hits = 0
        n = 0
        rets = []
        for i in idxs:
            if i + h >= len(s):
                continue
            window = s.iloc[i - 20 : i + 1]
            if len(window) < 21:
                continue
            ma20 = float(window.iloc[:-1].mean())
            px = float(window.iloc[-1])
            bias = "up" if px >= ma20 else "down"
            fut = float(s.iloc[i + h] / s.iloc[i] - 1.0)
            rets.append(fut)
            ok = (bias == "up" and fut > 0) or (bias == "down" and fut < 0)
            if ok:
                hits += 1
            n += 1
        if n == 0:
            continue
        wr = hits / n
        avg = sum(rets) / len(rets) if rets else 0.0
        status = "ok" if n >= 8 else "insufficient"
        if status == "ok" and wr < 0.42:
            status = "decaying"
        windows.append(
            {
                "horizon": h,
                "n": n,
                "win_rate": round(wr, 3),
                "avg_return": round(avg, 4),
                "status": status,
            }
        )

    if not windows:
        return {"status": "insufficient", "windows": [], "label": "回溯样本不足"}
    primary = next((w for w in windows if w["horizon"] == 5), windows[0])
    label = f"+{primary['horizon']}日胜率 {primary['win_rate']*100:.0f}%（n={primary['n']}）"
    if primary["status"] == "decaying":
        label += " · 近效衰减"
    return {"status": primary["status"], "windows": windows, "label": label}
