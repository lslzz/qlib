"""相对强弱：个股相对沪深300超额收益。"""

from __future__ import annotations

from typing import Any

import pandas as pd


def _period_ret(closes: pd.Series, n: int) -> float | None:
    s = closes.dropna()
    if len(s) < n + 1:
        return None
    a, b = float(s.iloc[-(n + 1)]), float(s.iloc[-1])
    if a == 0:
        return None
    return b / a - 1.0


def compute_relative_strength(
    stock_closes: pd.Series | None,
    bench_closes: pd.Series | None,
) -> dict[str, Any]:
    if stock_closes is None or bench_closes is None:
        return {
            "excess_5d": None,
            "excess_20d": None,
            "vs_index": "—",
            "label": "相对强弱暂不可用",
        }
    s5 = _period_ret(stock_closes, 5)
    s20 = _period_ret(stock_closes, 20)
    b5 = _period_ret(bench_closes, 5)
    b20 = _period_ret(bench_closes, 20)
    e5 = None if s5 is None or b5 is None else s5 - b5
    e20 = None if s20 is None or b20 is None else s20 - b20
    if e5 is None:
        vs = "—"
    elif e5 > 0.01:
        vs = "强于大盘"
    elif e5 < -0.01:
        vs = "弱于大盘"
    else:
        vs = "与大盘相当"
    parts = [vs]
    if e5 is not None:
        parts.append(f"5日超额 {e5 * 100:+.2f}%")
    if e20 is not None:
        parts.append(f"20日超额 {e20 * 100:+.2f}%")
    return {
        "excess_5d": None if e5 is None else round(e5, 4),
        "excess_20d": None if e20 is None else round(e20, 4),
        "vs_index": vs,
        "label": "，".join(parts),
    }


def load_benchmark_closes(asof: str, lookback_days: int = 90) -> pd.Series | None:
    try:
        import qlib
        from qlib.constant import REG_CN
        from qlib.data import D
        from app.core.config import DEFAULT_QLIB_DATA_PATH

        qlib.init(provider_uri=DEFAULT_QLIB_DATA_PATH, region=REG_CN)
        start = (pd.Timestamp(asof) - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")
        df = D.features(["SH000300"], ["$close"], start_time=start, end_time=asof, freq="day")
        if df is None or df.empty:
            return None
        s = df["$close"].dropna()
        if isinstance(s.index, pd.MultiIndex):
            s = s.droplevel(0)
        return s.sort_index()
    except Exception:
        return None
