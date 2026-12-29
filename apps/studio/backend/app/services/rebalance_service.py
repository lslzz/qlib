"""Production weekly TopkDropout portfolio & rebalance engine.

Implements the empirically verified 475-day strategy discipline:
- Weekly TopkDropout (default Friday 14:45 check / 14:50 execution)
- 3 presets: top5 (drop2, L2<=2), top10 (drop3, L2<=2, default), top15 (drop4, L2<=3)
- Causal 4-tier market regime exposure (95% / 70% / 45% / 30%)
- 20-day inverse-volatility position sizing with per-stock weight cap
- 14:45 live limit-up skip & limit-down lock protection + 100-share board-lot rounding
- Persistent SQLite ledger (config, positions, trades, NAV snapshots)
"""

from __future__ import annotations

import json
import math
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from app.core.config import DEFAULT_QLIB_DATA_PATH
from app.db.models import (
    PortfolioConfig,
    PortfolioNavSnapshot,
    PortfolioPosition,
    PortfolioTrade,
)
from app.services.event_risk import screen_events_batch
from app.services.fundamental_risk import screen_fundamentals_batch
from app.services.industry_service import (
    get_industry,
    load_industry_map,
    normalize_instrument,
)
from app.services.leader_service import (
    _board_label,
    _fetch_sina_quotes_many,
    _is_main_board,
)
from app.services.production.config import load_pipeline_config
from app.services.production.publication import current_signal_paths

DEFAULT_ACCOUNT = "default"
BUY_FEE_RATE = 0.0003   # 0.03% brokerage (min 5 RMB when applied)
SELL_FEE_RATE = 0.0013  # 0.03% brokerage + 0.05%~0.10% stamp duty & slippage budget
LIMIT_UP_THRESHOLD = 0.095
LIMIT_DOWN_THRESHOLD = -0.095
HIGH_CHASE_THRESHOLD = 0.070
MIN_TRADE_AMOUNT = 3000.0  # avoid tiny dust rebalances

STRATEGY_PRESETS: dict[str, dict[str, Any]] = {
    "top5": {
        "id": "top5",
        "label": "极简 5 只",
        "tagline": "小资金高效档（5~20万）",
        "topk": 5,
        "n_drop": 2,
        "max_per_l2": 2,
        "rebalance_weekday": 4,
        "backtest_ref": {
            "regime_on": {"ann": 0.090, "mdd": -0.206, "calmar": 0.44, "sharpe": 0.61},
            "full_invest": {"ann": 0.069, "mdd": -0.353, "calmar": 0.19, "sharpe": 0.37},
        },
    },
    "top10": {
        "id": "top10",
        "label": "黄金 10 只",
        "tagline": "主力平衡档（推荐 · 20~100万）",
        "topk": 10,
        "n_drop": 3,
        "max_per_l2": 2,
        "rebalance_weekday": 4,
        "backtest_ref": {
            "regime_on": {"ann": 0.103, "mdd": -0.108, "calmar": 0.95, "sharpe": 0.78},
            "full_invest": {"ann": 0.139, "mdd": -0.281, "calmar": 0.49, "sharpe": 0.61},
        },
    },
    "top15": {
        "id": "top15",
        "label": "稳健 15 只",
        "tagline": "低回撤进阶档（50万+）",
        "topk": 15,
        "n_drop": 4,
        "max_per_l2": 3,
        "rebalance_weekday": 4,
        "backtest_ref": {
            "regime_on": {"ann": 0.097, "mdd": -0.102, "calmar": 0.96, "sharpe": 0.83},
            "full_invest": {"ann": 0.138, "mdd": -0.219, "calmar": 0.63, "sharpe": 0.69},
        },
    },
}

_SIGNAL_CACHE: dict[str, Any] = {"path": None, "mtime": 0.0, "asof": None, "rows": []}
_REGIME_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_VOL_CACHE: dict[str, tuple[float, dict[str, float]]] = {}
_SHADOW_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}


def _is_st_name(name: str | None) -> bool:
    s = (name or "").upper().replace(" ", "")
    return s.startswith(("ST", "*ST", "S*ST", "SST")) or "退" in s


def _weekday_label(wd: int) -> str:
    return ["周一", "周二", "周三", "周四", "周五", "周六", "周日"][wd % 7]


def _trading_days_held(entry_date: str | None, ref_date: str | None) -> int:
    if not entry_date or not ref_date:
        return 0
    try:
        d0 = pd.Timestamp(entry_date).date()
        d1 = pd.Timestamp(ref_date).date()
        if d1 <= d0:
            return 0
        # Approximate trading days (exclude weekends)
        return int(np.busday_count(d0, d1))
    except Exception:
        return 0


def _ensure_qlib() -> None:
    import qlib
    from qlib.constant import REG_CN

    qlib.init(provider_uri=DEFAULT_QLIB_DATA_PATH, region=REG_CN)


# ---------------------------------------------------------------------------
# Signal, Volatility & Regime Data Loaders
# ---------------------------------------------------------------------------

def rank_cross_section(scores: pd.Series) -> list[dict[str, Any]]:
    """Main-board ranking rows consumed by ``build_rebalance_plan``."""
    s = pd.to_numeric(scores, errors="coerce").dropna()
    rows: list[dict[str, Any]] = []
    for inst_raw, val in s.items():
        inst = normalize_instrument(str(inst_raw))
        if not _is_main_board(inst):
            continue
        rows.append({"instrument": inst, "score": float(val)})

    rows.sort(key=lambda r: r["score"], reverse=True)
    total = len(rows)
    for idx, row in enumerate(rows):
        row["rank"] = idx + 1
        row["total_universe"] = total
        row["percentile"] = round((1.0 - idx / max(total - 1, 1)) * 100.0, 2) if total > 1 else 100.0
    return rows


def plan_quote_pool(ranked_rows: list[dict[str, Any]], held: list[str], topk: int) -> list[str]:
    """Holdings plus the ranked candidates that get quotes and volatility."""
    candidate_insts = [r["instrument"] for r in ranked_rows[: max(topk * 4, 40)]]
    return list(dict.fromkeys(list(held) + candidate_insts))


REGIME_BREADTH_SAMPLE = 300


def load_latest_signal_rankings() -> tuple[str | None, list[dict[str, Any]]]:
    """Load latest main-board cross-section sorted descending by model score."""
    cfg = load_pipeline_config()
    cur = current_signal_paths(cfg)
    pred_latest, pred_tradeable = cur["pred"], cur["tradeable"]
    target = pred_tradeable if pred_tradeable.exists() else pred_latest
    if not target.exists():
        return None, []

    mtime = target.stat().st_mtime
    if _SIGNAL_CACHE["path"] == str(target) and _SIGNAL_CACHE["mtime"] == mtime:
        return _SIGNAL_CACHE["asof"], _SIGNAL_CACHE["rows"]

    obj = pd.read_pickle(target)
    if isinstance(obj, pd.Series):
        df = obj.to_frame(name="score")
    elif isinstance(obj, pd.DataFrame):
        df = obj.copy()
    else:
        return None, []

    if df.empty:
        return None, []

    score_col = "score" if "score" in df.columns else df.columns[0]
    if isinstance(df.index, pd.MultiIndex):
        names = [n or "" for n in df.index.names]
        dt_level = names.index("datetime") if "datetime" in names else 0
        inst_level = 1 - dt_level
        max_dt = df.index.get_level_values(dt_level).max()
        asof = pd.Timestamp(max_dt).strftime("%Y-%m-%d")
        sub = df.xs(max_dt, level=dt_level)
        if isinstance(sub.index, pd.MultiIndex):
            sub.index = sub.index.get_level_values(inst_level)
    else:
        asof = datetime.now().strftime("%Y-%m-%d")
        sub = df

    rows = rank_cross_section(sub[score_col])

    _SIGNAL_CACHE.update({"path": str(target), "mtime": mtime, "asof": asof, "rows": rows})
    return asof, rows


def classify_regime_exposure(
    hs300_close: float | None,
    hs300_ma20: float | None,
    hs300_ma60: float | None,
    breadth_above_ma20: float | None,
    use_market_regime: bool = True,
) -> dict[str, Any]:
    """Pure 4-tier causal market regime exposure classifier (95/70/45/30%)."""
    if not use_market_regime:
        return {
            "regime": "full",
            "regime_label": "满仓模式（已关动态仓位）",
            "target_exposure": 0.95,
            "hs300_close": hs300_close,
            "hs300_ma20": hs300_ma20,
            "hs300_ma60": hs300_ma60,
            "breadth_above_ma20": breadth_above_ma20,
            "reason": "已关闭市况动态仓位，保持 95% 目标投资仓位（预留 5% 现金缓冲）。",
        }

    if hs300_close is None or hs300_ma20 is None or hs300_ma60 is None:
        return {
            "regime": "neutral",
            "regime_label": "数据不足·中性默认",
            "target_exposure": 0.70,
            "hs300_close": hs300_close,
            "hs300_ma20": hs300_ma20,
            "hs300_ma60": hs300_ma60,
            "breadth_above_ma20": breadth_above_ma20,
            "reason": "暂缺沪深300完整均线，默认按 70% 中性仓位执行。",
        }

    br = breadth_above_ma20 if breadth_above_ma20 is not None else 0.50
    above_ma20 = hs300_close > hs300_ma20
    above_ma60 = hs300_close > hs300_ma60
    ma20_above_ma60 = hs300_ma20 > hs300_ma60

    if above_ma20 and ma20_above_ma60 and br >= 0.55:
        regime, label, exp = "bull", "强势多头", 0.95
        reason = f"沪深300多头排列且 {br*100:.0f}% 主板站上MA20，满攻 95% 仓位。"
    elif above_ma20 or (above_ma60 and br >= 0.50):
        regime, label, exp = "constructive", "偏多震荡", 0.70
        reason = f"沪深300位于均线上方（广度 {br*100:.0f}%），按 70% 平衡仓位执行。"
    elif (not above_ma20) and (not above_ma60) and (not ma20_above_ma60) and br < 0.35:
        regime, label, exp = "bear", "熊市避险", 0.30
        reason = f"沪深300空头排列且广度仅 {br*100:.0f}%，强制压降至 30% 防守底仓。"
    else:
        regime, label, exp = "defensive", "弱势防守", 0.45
        reason = f"沪深300承压于短期均线（广度 {br*100:.0f}%），收缩至 45% 防守仓位。"

    return {
        "regime": regime,
        "regime_label": label,
        "target_exposure": exp,
        "hs300_close": round(hs300_close, 2),
        "hs300_ma20": round(hs300_ma20, 2),
        "hs300_ma60": round(hs300_ma60, 2),
        "breadth_above_ma20": round(br, 4),
        "reason": reason,
    }


def compute_regime_exposure(
    asof: str | None,
    use_market_regime: bool = True,
    sample_instruments: list[str] | None = None,
) -> dict[str, Any]:
    """Compute causal market regime exposure using local Qlib daily bins."""
    cache_key = f"{asof or 'latest'}:{int(use_market_regime)}"
    now = time.time()
    hit = _REGIME_CACHE.get(cache_key)
    if hit and now - hit[0] < 300:
        return hit[1]

    hs300_close = hs300_ma20 = hs300_ma60 = breadth = None
    try:
        _ensure_qlib()
        from qlib.data import D

        end = asof or pd.Timestamp.today().strftime("%Y-%m-%d")
        start = (pd.Timestamp(end) - pd.Timedelta(days=130)).strftime("%Y-%m-%d")

        idx_df = D.features(["SH000300"], ["$close"], start_time=start, end_time=end, freq="day")
        if idx_df is not None and not idx_df.empty:
            s = idx_df["$close"].dropna()
            if isinstance(s.index, pd.MultiIndex):
                s = s.droplevel(0)
            s = s.sort_index()
            if len(s) >= 60:
                hs300_close = float(s.iloc[-1])
                hs300_ma20 = float(s.iloc[-20:].mean())
                hs300_ma60 = float(s.iloc[-60:].mean())

        # Market breadth: % of main-board universe trading above 20-day MA
        pool = sample_instruments
        if not pool:
            pool = D.list_instruments(D.instruments("csi300"), start_time=end, end_time=end, as_list=True)
            pool = [p for p in pool if _is_main_board(p)]
        if pool:
            b_start = (pd.Timestamp(end) - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
            bdf = D.features(pool[:300], ["$close"], start_time=b_start, end_time=end, freq="day")
            if bdf is not None and not bdf.empty:
                above = 0
                valid = 0
                for _, grp in bdf["$close"].groupby(level=0):
                    g = grp.dropna()
                    if len(g) >= 20:
                        valid += 1
                        if float(g.iloc[-1]) > float(g.iloc[-20:].mean()):
                            above += 1
                if valid > 0:
                    breadth = above / valid
    except Exception:
        pass

    result = classify_regime_exposure(
        hs300_close, hs300_ma20, hs300_ma60, breadth, use_market_regime=use_market_regime
    )
    _REGIME_CACHE[cache_key] = (now, result)
    return result


def load_vol_20d(instruments: list[str], asof: str | None) -> dict[str, float]:
    """Compute 20-day daily return standard deviation for inverse-volatility weighting."""
    unique_insts = sorted({normalize_instrument(x) for x in instruments if x})
    if not unique_insts:
        return {}
    cache_key = f"{asof or 'latest'}:{','.join(unique_insts[:10])}:{len(unique_insts)}"
    now = time.time()
    hit = _VOL_CACHE.get(cache_key)
    if hit and now - hit[0] < 600:
        return hit[1]

    vols: dict[str, float] = {}
    try:
        _ensure_qlib()
        from qlib.data import D

        end = asof or pd.Timestamp.today().strftime("%Y-%m-%d")
        start = (pd.Timestamp(end) - pd.Timedelta(days=50)).strftime("%Y-%m-%d")
        df = D.features(unique_insts, ["$close"], start_time=start, end_time=end, freq="day")
        if df is not None and not df.empty:
            for inst, grp in df["$close"].groupby(level=0):
                s = grp.dropna().sort_index()
                if len(s) >= 10:
                    rets = s.pct_change().dropna().iloc[-20:]
                    if len(rets) >= 8:
                        v = float(rets.std(ddof=1))
                        if math.isfinite(v) and v > 0:
                            vols[normalize_instrument(str(inst))] = v
    except Exception:
        pass

    _VOL_CACHE[cache_key] = (now, vols)
    return vols


def _load_fallback_qlib_prices(instruments: list[str], asof: str | None) -> dict[str, float]:
    """Fallback price lookup from Qlib ($close / $factor) if Sina is offline."""
    prices: dict[str, float] = {}
    if not instruments:
        return prices
    try:
        _ensure_qlib()
        from qlib.data import D

        end = asof or pd.Timestamp.today().strftime("%Y-%m-%d")
        start = (pd.Timestamp(end) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
        df = D.features(instruments, ["$close", "$factor"], start_time=start, end_time=end, freq="day")
        if df is not None and not df.empty:
            for inst, grp in df.groupby(level=0):
                g = grp.dropna(subset=["$close"]).sort_index()
                if g.empty:
                    continue
                close = float(g["$close"].iloc[-1])
                factor = float(g["$factor"].iloc[-1]) if pd.notna(g["$factor"].iloc[-1]) else 1.0
                if factor <= 0:
                    factor = 1.0
                # If factor < 0.99, close/factor approximates raw price
                raw_p = close / factor if factor < 0.99 else close
                if math.isfinite(raw_p) and raw_p > 0:
                    prices[normalize_instrument(str(inst))] = round(raw_p, 2)
    except Exception:
        pass
    return prices


def _load_shadow_curves() -> dict[str, Any]:
    """Load production TopkDropout shadow NAV curves for benchmark comparison."""
    now = time.time()
    if _SHADOW_CACHE["data"] is not None and now - float(_SHADOW_CACHE["ts"]) < 300:
        return _SHADOW_CACHE["data"]

    out: dict[str, Any] = {"available": False, "curves": [], "summary": {}}
    try:
        cfg = load_pipeline_config()
        state_dir = Path(cfg["paths"]["state_dir"])
        report_dir = Path(cfg["paths"]["report_dir"])

        # Prefer production portfolio report_normal.pkl if present
        pdir = report_dir / "portfolio_topk_dropout"
        pkl_candidates = [
            pdir / "report_normal.pkl",
            pdir / "report_normal_1day.pkl",
        ]
        summary_file = pdir / "summary.json"
        if not summary_file.exists():
            summary_file = state_dir / "last_topk_dropout.json"
        if summary_file.exists():
            try:
                out["summary"] = json.loads(summary_file.read_text(encoding="utf-8"))
            except Exception:
                pass

        for pkl in pkl_candidates:
            if not pkl.exists():
                continue
            df = pd.read_pickle(pkl)
            if not isinstance(df, pd.DataFrame) or df.empty:
                continue
            ret = pd.to_numeric(df.get("return"), errors="coerce").fillna(0.0)
            cost = pd.to_numeric(df.get("cost"), errors="coerce").fillna(0.0)
            bench = pd.to_numeric(df.get("bench"), errors="coerce").fillna(0.0)
            net_ret = ret - cost
            strat_nav = (1.0 + net_ret).cumprod()
            bench_nav = (1.0 + bench).cumprod()
            # Keep last 252 trading days for crisp frontend chart
            strat_nav = strat_nav.iloc[-252:]
            bench_nav = bench_nav.iloc[-252:]
            if len(strat_nav) > 0:
                s0 = float(strat_nav.iloc[0]) or 1.0
                b0 = float(bench_nav.iloc[0]) or 1.0
                curves = []
                for idx_dt, sv in strat_nav.items():
                    dt_str = pd.Timestamp(idx_dt).strftime("%Y-%m-%d")
                    bv = float(bench_nav.loc[idx_dt])
                    curves.append(
                        {
                            "date": dt_str,
                            "strategy_nav": round(float(sv) / s0, 4),
                            "benchmark_nav": round(bv / b0, 4),
                            "excess_nav": round((float(sv) / s0) / max(bv / b0, 1e-6), 4),
                        }
                    )
                out["available"] = True
                out["curves"] = curves
                break
    except Exception:
        pass

    _SHADOW_CACHE["ts"] = now
    _SHADOW_CACHE["data"] = out
    return out


# ---------------------------------------------------------------------------
# Pure Rebalance Engine (100% deterministic & unit-testable)
# ---------------------------------------------------------------------------

def compute_inverse_vol_weights(
    instruments: list[str],
    vol_map: dict[str, float],
    use_inverse_vol: bool = True,
) -> dict[str, float]:
    """Compute normalized portfolio weights with inverse-volatility & single-stock cap."""
    n = len(instruments)
    if n == 0:
        return {}
    if not use_inverse_vol:
        w = 1.0 / n
        return {inst: w for inst in instruments}

    valid_vols = [v for v in vol_map.values() if math.isfinite(v) and v > 0]
    median_vol = float(np.median(valid_vols)) if valid_vols else 0.025

    raw: dict[str, float] = {}
    for inst in instruments:
        v = vol_map.get(inst, median_vol)
        if not math.isfinite(v) or v <= 0:
            v = median_vol
        v_clipped = max(0.010, min(0.080, float(v)))
        raw[inst] = 1.0 / v_clipped

    total = sum(raw.values()) or 1.0
    weights = {k: v / total for k, v in raw.items()}

    # Cap any single position at min(0.25, 1.8 / n) and redistribute excess
    cap = min(0.25, 1.8 / max(n, 1))
    if cap >= 1.0 / n:
        for _ in range(4):
            over = {k: w - cap for k, w in weights.items() if w > cap + 1e-9}
            if not over:
                break
            excess = sum(over.values())
            under_keys = [k for k, w in weights.items() if w < cap - 1e-9]
            if not under_keys:
                break
            for k in over:
                weights[k] = cap
            under_sum = sum(weights[k] for k in under_keys) or 1.0
            for k in under_keys:
                weights[k] += excess * (weights[k] / under_sum)

    norm = sum(weights.values()) or 1.0
    return {k: v / norm for k, v in weights.items()}


def build_rebalance_plan(
    *,
    ranked_rows: list[dict[str, Any]],
    positions: list[dict[str, Any]],
    cash_balance: float,
    total_capital: float,
    topk: int,
    n_drop: int,
    max_per_l2: int,
    target_exposure: float,
    use_inverse_vol: bool,
    industry_map: dict[str, dict[str, str]],
    vol_map: dict[str, float],
    quotes: dict[str, dict[str, Any]],
    fallback_prices: dict[str, float] | None = None,
    live_check: bool = False,
    signal_asof: str | None = None,
    today: date | None = None,
    rebalance_weekday: int = 4,
) -> dict[str, Any]:
    """Build actionable weekly TopkDropout sell/buy/hold instructions."""
    fallback_prices = fallback_prices or {}
    today = today or date.today()
    rank_by_inst = {r["instrument"]: r for r in ranked_rows}

    def _quote_info(inst: str) -> tuple[str, float, float | None, bool]:
        q = quotes.get(inst) or {}
        ind_name = (industry_map.get(inst) or {}).get("name") or ""
        name = str(q.get("name") or ind_name or inst)
        price = float(q.get("close") or 0.0)
        chg = q.get("change")
        chg_f = float(chg) if chg is not None and math.isfinite(float(chg)) else None
        is_suspended = bool(live_check and q and price <= 0.0)
        if price <= 0.0:
            price = float(fallback_prices.get(inst) or 0.0)
        return name, price, chg_f, is_suspended

    # 1. Enrich current positions and compute total equity
    active_pos: list[dict[str, Any]] = []
    pos_market_value = 0.0
    for p in positions:
        shares = int(p.get("shares") or 0)
        if shares <= 0:
            continue
        inst = normalize_instrument(str(p["instrument"]))
        q_name, price, chg, suspended = _quote_info(inst)
        if price <= 0.0:
            price = float(p.get("avg_cost") or 0.0)
        mv = shares * price
        pos_market_value += mv
        ind = get_industry(inst, industry_map)
        rk = rank_by_inst.get(inst)
        active_pos.append(
            {
                "instrument": inst,
                "name": p.get("name") or q_name,
                "shares": shares,
                "avg_cost": float(p.get("avg_cost") or 0.0),
                "price": round(price, 3),
                "change": chg,
                "market_value": round(mv, 2),
                "entry_date": p.get("entry_date") or "",
                "held_days": _trading_days_held(p.get("entry_date"), signal_asof or today.isoformat()),
                "l1": ind["l1"],
                "l2": ind["l2"],
                "score": rk["score"] if rk else None,
                "rank": rk["rank"] if rk else None,
                "percentile": rk["percentile"] if rk else None,
                "suspended": suspended,
                "limit_down": bool(
                    live_check and ((chg is not None and chg <= LIMIT_DOWN_THRESHOLD) or suspended)
                ),
            }
        )

    if active_pos:
        total_equity = float(cash_balance) + pos_market_value
    else:
        # Empty account: anchor total_equity on cash_balance or total_capital
        total_equity = float(cash_balance) if cash_balance > 0 else float(total_capital)

    invest_budget = max(0.0, total_equity * float(target_exposure))

    # 2. Weekly TopkDropout: decide exits from current holdings
    # Sort holdings best-to-worst by model score (missing score goes to the very bottom)
    active_pos.sort(
        key=lambda x: (x["score"] is not None, x["score"] if x["score"] is not None else -1e9),
        reverse=True,
    )

    current_count = len(active_pos)
    keep_list: list[dict[str, Any]] = []
    exit_candidates: list[dict[str, Any]] = []

    if current_count > 0:
        # Always trim excess holdings if user switched to a smaller topk preset
        excess_over_topk = max(0, current_count - topk)
        # Drop up to n_drop worst holdings that are outside top (topk - n_drop) rank
        # or whenever holding >= topk (matches Qlib TopkDropoutStrategy semantics)
        normal_drop_quota = 0
        if current_count >= topk:
            normal_drop_quota = min(n_drop, max(0, current_count - excess_over_topk))
        else:
            # Even with partial portfolio, exit holdings that fell out of Top 35% or ST
            pass

        # Evaluate from worst to best
        dropped = 0
        marked_exit: set[str] = set()
        for pos in reversed(active_pos):
            force_st = _is_st_name(pos["name"])
            fell_deep = pos["percentile"] is None or pos["percentile"] < 65.0
            if force_st:
                marked_exit.add(pos["instrument"])
                pos["_exit_reason"] = "ST/退市风险剔除"
            elif excess_over_topk > 0:
                marked_exit.add(pos["instrument"])
                excess_over_topk -= 1
                pos["_exit_reason"] = f"策略缩容至 Top{topk}，尾部换出"
            elif dropped < normal_drop_quota:
                # Check whether there is a clearly higher-ranked non-held stock
                marked_exit.add(pos["instrument"])
                dropped += 1
                pos["_exit_reason"] = f"周频 TopkDropout 尾部轮出（Top{topk}/Drop{n_drop}）"
            elif current_count < topk and fell_deep:
                marked_exit.add(pos["instrument"])
                pos["_exit_reason"] = "评分跌出前 35%，主动止盈/换出"

        for pos in active_pos:
            if pos["instrument"] in marked_exit:
                if pos["limit_down"]:
                    pos["_lock_reason"] = "停牌/跌停受限（<=-9.5%），暂无法卖出继续持有"
                    keep_list.append(pos)
                else:
                    exit_candidates.append(pos)
            else:
                keep_list.append(pos)

    # 3. Track L2 industry usage from kept holdings and select new entries
    l2_counts: dict[str, int] = {}
    for pos in keep_list:
        l2 = pos["l2"]
        l2_counts[l2] = l2_counts.get(l2, 0) + 1

    held_insts = {p["instrument"] for p in active_pos}
    slots_needed = max(0, topk - len(keep_list))
    new_entries: list[dict[str, Any]] = []
    skipped_candidates: list[dict[str, Any]] = []

    for row in ranked_rows:
        if len(new_entries) >= slots_needed:
            break
        inst = row["instrument"]
        if inst in held_insts:
            continue
        q_name, price, chg, suspended = _quote_info(inst)
        ind = get_industry(inst, industry_map)
        l2 = ind["l2"]

        if _is_st_name(q_name):
            skipped_candidates.append(
                {
                    "instrument": inst,
                    "name": q_name,
                    "rank": row["rank"],
                    "l2": l2,
                    "reason": "ST/退市风险排雷过滤",
                    "tag": "ST_FILTER",
                }
            )
            continue

        if l2_counts.get(l2, 0) >= max_per_l2:
            if len(skipped_candidates) < 12:
                skipped_candidates.append(
                    {
                        "instrument": inst,
                        "name": q_name,
                        "rank": row["rank"],
                        "l2": l2,
                        "reason": f"同二级行业「{l2}」已达上限 {max_per_l2} 只，顺延分散",
                        "tag": "INDUSTRY_CAP",
                    }
                )
            continue

        if live_check and (suspended or (chg is not None and chg >= LIMIT_UP_THRESHOLD)):
            skipped_candidates.append(
                {
                    "instrument": inst,
                    "name": q_name,
                    "rank": row["rank"],
                    "l2": l2,
                    "reason": "停牌/涨停受限（>=+9.5%）买不进，自动顺延下一顺位",
                    "tag": "LIMIT_UP_SKIP",
                }
            )
            continue

        if price <= 0.0:
            continue

        limit_status = "OK"
        risk_note = ""
        if live_check and chg is not None and chg >= HIGH_CHASE_THRESHOLD:
            limit_status = "HIGH_CHASE_WARN"
            risk_note = f"盘中涨幅 {chg*100:.1f}% 偏高，建议 14:45 后确认不封板再挂单"

        v20 = vol_map.get(inst)
        ann_vol = (v20 * math.sqrt(252)) if (v20 and math.isfinite(v20)) else None
        if ann_vol and ann_vol > 0.65:
            risk_note = (risk_note + "；" if risk_note else "") + f"20日年化波动 {ann_vol*100:.0f}% 偏高，已逆波降权"

        l2_counts[l2] = l2_counts.get(l2, 0) + 1
        new_entries.append(
            {
                "instrument": inst,
                "name": q_name,
                "price": round(price, 3),
                "change": chg,
                "l1": ind["l1"],
                "l2": l2,
                "l2_slot": f"{l2_counts[l2]}/{max_per_l2}",
                "score": round(row["score"], 4),
                "rank": row["rank"],
                "percentile": row["percentile"],
                "vol_20d": round(v20, 4) if v20 is not None else None,
                "limit_status": limit_status,
                "risk_note": risk_note,
            }
        )

    # 4. Compute target weights across keep_list + new_entries
    target_insts = [p["instrument"] for p in keep_list] + [e["instrument"] for e in new_entries]
    weights = compute_inverse_vol_weights(target_insts, vol_map, use_inverse_vol=use_inverse_vol)

    # 5. Translate target weights into concrete 100-share board-lot orders
    sells: list[dict[str, Any]] = []
    buys: list[dict[str, Any]] = []
    holds: list[dict[str, Any]] = []

    est_sell_proceeds = 0.0
    est_buy_cost = 0.0
    est_fees = 0.0

    # Full exits
    for pos in exit_candidates:
        amt = pos["shares"] * pos["price"]
        fee = max(5.0, amt * SELL_FEE_RATE) if amt > 0 else 0.0
        est_sell_proceeds += amt
        est_fees += fee
        pnl_pct = ((pos["price"] / pos["avg_cost"]) - 1.0) if pos["avg_cost"] > 0 else None
        sells.append(
            {
                "action": "EXIT",
                "instrument": pos["instrument"],
                "name": pos["name"],
                "l1": pos["l1"],
                "l2": pos["l2"],
                "current_shares": pos["shares"],
                "order_shares": pos["shares"],
                "target_shares": 0,
                "price": pos["price"],
                "change": pos["change"],
                "est_amount": round(amt, 2),
                "avg_cost": round(pos["avg_cost"], 3),
                "pnl_pct": round(pnl_pct, 4) if pnl_pct is not None else None,
                "held_days": pos["held_days"],
                "rank": pos["rank"],
                "percentile": pos["percentile"],
                "limit_status": "OK",
                "reason": pos.get("_exit_reason", "周频轮出"),
            }
        )

    # Kept holdings: check if regime shift requires trimming or adding
    for pos in keep_list:
        inst = pos["instrument"]
        w = weights.get(inst, 0.0)
        target_amt = invest_budget * w
        target_shares = int(math.floor(target_amt / max(pos["price"], 1e-6) / 100.0)) * 100
        delta_shares = target_shares - pos["shares"]
        delta_amt = abs(delta_shares) * pos["price"]
        pnl_pct = ((pos["price"] / pos["avg_cost"]) - 1.0) if pos["avg_cost"] > 0 else None
        cur_weight = (pos["market_value"] / total_equity) if total_equity > 0 else 0.0

        # Trim if overweight by >25% AND amount >= MIN_TRADE_AMOUNT AND not limit-down
        if delta_shares <= -100 and delta_amt >= MIN_TRADE_AMOUNT and not pos["limit_down"] and abs(delta_shares) >= pos["shares"] * 0.25:
            trim_shares = abs(delta_shares)
            amt = trim_shares * pos["price"]
            fee = max(5.0, amt * SELL_FEE_RATE)
            est_sell_proceeds += amt
            est_fees += fee
            sells.append(
                {
                    "action": "TRIM",
                    "instrument": inst,
                    "name": pos["name"],
                    "l1": pos["l1"],
                    "l2": pos["l2"],
                    "current_shares": pos["shares"],
                    "order_shares": trim_shares,
                    "target_shares": target_shares,
                    "price": pos["price"],
                    "change": pos["change"],
                    "est_amount": round(amt, 2),
                    "avg_cost": round(pos["avg_cost"], 3),
                    "pnl_pct": round(pnl_pct, 4) if pnl_pct is not None else None,
                    "held_days": pos["held_days"],
                    "rank": pos["rank"],
                    "percentile": pos["percentile"],
                    "limit_status": "OK",
                    "reason": f"市况仓位降至 {target_exposure*100:.0f}%，按权重减仓至目标股数",
                }
            )
        elif delta_shares >= 100 and delta_amt >= MIN_TRADE_AMOUNT and abs(delta_shares) >= max(pos["shares"] * 0.30, 100):
            add_amt = delta_shares * pos["price"]
            fee = max(5.0, add_amt * BUY_FEE_RATE)
            est_buy_cost += add_amt
            est_fees += fee
            buys.append(
                {
                    "action": "ADD",
                    "instrument": inst,
                    "name": pos["name"],
                    "l1": pos["l1"],
                    "l2": pos["l2"],
                    "l2_slot": f"{l2_counts.get(pos['l2'], 1)}/{max_per_l2}",
                    "current_shares": pos["shares"],
                    "order_shares": delta_shares,
                    "target_shares": target_shares,
                    "price": pos["price"],
                    "change": pos["change"],
                    "target_weight": round(w * target_exposure, 4),
                    "est_amount": round(add_amt, 2),
                    "rank": pos["rank"],
                    "percentile": pos["percentile"],
                    "vol_20d": round(vol_map[inst], 4) if inst in vol_map else None,
                    "limit_status": "OK",
                    "risk_note": "",
                    "reason": f"市况仓位提升至 {target_exposure*100:.0f}%，补足目标权重",
                }
            )

        holds.append(
            {
                "instrument": inst,
                "name": pos["name"],
                "l1": pos["l1"],
                "l2": pos["l2"],
                "shares": pos["shares"],
                "avg_cost": round(pos["avg_cost"], 3),
                "price": pos["price"],
                "change": pos["change"],
                "market_value": pos["market_value"],
                "pnl_amount": round((pos["price"] - pos["avg_cost"]) * pos["shares"], 2),
                "pnl_pct": round(pnl_pct, 4) if pnl_pct is not None else None,
                "entry_date": pos["entry_date"],
                "held_days": pos["held_days"],
                "rank": pos["rank"],
                "percentile": pos["percentile"],
                "current_weight": round(cur_weight, 4),
                "target_weight": round(w * target_exposure, 4),
                "limit_status": "LIMIT_DOWN_LOCKED" if pos["limit_down"] else "OK",
                "note": pos.get("_lock_reason", "排名保持安全区，继续持有"),
            }
        )

    # New entries
    available_cash = float(cash_balance) + est_sell_proceeds - est_fees - est_buy_cost
    # If account was completely empty and cash_balance==0, use total_capital
    if not active_pos and cash_balance <= 0:
        available_cash = float(total_capital)

    for entry in new_entries:
        inst = entry["instrument"]
        w = weights.get(inst, 0.0)
        target_amt = invest_budget * w
        # Never exceed remaining cash budget
        alloc_amt = min(target_amt, max(0.0, available_cash))
        lot_shares = int(math.floor(alloc_amt / max(entry["price"], 1e-6) / 100.0)) * 100
        if lot_shares < 100:
            # Record why it couldn't fit a 100-share lot (e.g. high-priced stock on small capital)
            skipped_candidates.append(
                {
                    "instrument": inst,
                    "name": entry["name"],
                    "rank": entry["rank"],
                    "l2": entry["l2"],
                    "reason": f"单手需 ¥{entry['price']*100:,.0f}，超出该槽位预算 ¥{target_amt:,.0f}",
                    "tag": "LOT_TOO_LARGE",
                }
            )
            continue
        amt = lot_shares * entry["price"]
        fee = max(5.0, amt * BUY_FEE_RATE)
        available_cash -= amt + fee
        est_buy_cost += amt
        est_fees += fee
        buys.append(
            {
                "action": "ENTER",
                "instrument": inst,
                "name": entry["name"],
                "l1": entry["l1"],
                "l2": entry["l2"],
                "l2_slot": entry["l2_slot"],
                "current_shares": 0,
                "order_shares": lot_shares,
                "target_shares": lot_shares,
                "price": entry["price"],
                "change": entry["change"],
                "target_weight": round(w * target_exposure, 4),
                "est_amount": round(amt, 2),
                "rank": entry["rank"],
                "percentile": entry["percentile"],
                "vol_20d": entry["vol_20d"],
                "limit_status": entry["limit_status"],
                "risk_note": entry["risk_note"],
                "reason": f"周频 Top{topk} 新进（排名 #{entry['rank']} · Top {100 - entry['percentile']:.1f}%）",
            }
        )

    # 6. Industry breakdown of target portfolio (kept + newly bought)
    ind_agg: dict[str, dict[str, Any]] = {}
    target_total_mv = 0.0
    for h in holds:
        # Use target weight for breakdown
        l2 = h["l2"]
        slot = ind_agg.setdefault(l2, {"l2": l2, "l1": h["l1"], "count": 0, "weight": 0.0, "stocks": []})
        slot["count"] += 1
        slot["weight"] += float(h["target_weight"])
        slot["stocks"].append(h["name"])
        target_total_mv += h["market_value"]
    for b in buys:
        if b["action"] != "ENTER":
            continue
        l2 = b["l2"]
        slot = ind_agg.setdefault(l2, {"l2": l2, "l1": b["l1"], "count": 0, "weight": 0.0, "stocks": []})
        slot["count"] += 1
        slot["weight"] += float(b["target_weight"])
        slot["stocks"].append(b["name"])

    industry_breakdown = sorted(
        [
            {
                "l1": v["l1"],
                "l2": v["l2"],
                "count": v["count"],
                "max_allowed": max_per_l2,
                "weight": round(v["weight"], 4),
                "stocks": v["stocks"],
            }
            for v in ind_agg.values()
        ],
        key=lambda x: (-x["weight"], -x["count"]),
    )

    is_rebalance_day = today.weekday() == rebalance_weekday
    days_until = (rebalance_weekday - today.weekday()) % 7
    current_exposure = (pos_market_value / total_equity) if total_equity > 0 else 0.0

    return {
        "signal_asof": signal_asof,
        "live_checked": live_check,
        "checked_at": datetime.now().isoformat(timespec="seconds"),
        "schedule": {
            "today": today.isoformat(),
            "today_weekday": _weekday_label(today.weekday()),
            "rebalance_weekday": rebalance_weekday,
            "rebalance_weekday_label": _weekday_label(rebalance_weekday),
            "is_rebalance_day": is_rebalance_day,
            "days_until_rebalance": days_until,
            "window_hint": (
                "今日为周频调仓日，建议 14:45 执行实时涨跌停校验、14:50 统一成交"
                if is_rebalance_day
                else f"非调仓日（距下次{_weekday_label(rebalance_weekday)}调仓还有 {days_until} 天）· 盘中管住手，按既定持仓观察"
            ),
        },
        "summary": {
            "total_equity": round(total_equity, 2),
            "cash_balance": round(float(cash_balance), 2),
            "market_value": round(pos_market_value, 2),
            "current_exposure": round(current_exposure, 4),
            "target_exposure": round(float(target_exposure), 4),
            "invest_budget": round(invest_budget, 2),
            "est_sell_proceeds": round(est_sell_proceeds, 2),
            "est_buy_cost": round(est_buy_cost, 2),
            "est_fees": round(est_fees, 2),
            "post_cash_balance": round(
                (float(cash_balance) if (active_pos or cash_balance > 0) else float(total_capital))
                + est_sell_proceeds
                - est_buy_cost
                - est_fees,
                2,
            ),
            "position_count": len(active_pos),
            "target_count": len(holds) + sum(1 for b in buys if b["action"] == "ENTER"),
        },
        "sells": sells,
        "buys": buys,
        "holds": holds,
        "skipped_candidates": skipped_candidates,
        "industry_breakdown": industry_breakdown,
    }


# ---------------------------------------------------------------------------
# Persistent Ledger CRUD & High-Level Service Functions
# ---------------------------------------------------------------------------

def get_or_create_config(db: Session, account_key: str = DEFAULT_ACCOUNT) -> PortfolioConfig:
    cfg = db.query(PortfolioConfig).filter(PortfolioConfig.account_key == account_key).first()
    if cfg:
        return cfg
    p = STRATEGY_PRESETS["top10"]
    cfg = PortfolioConfig(
        account_key=account_key,
        preset="top10",
        topk=p["topk"],
        n_drop=p["n_drop"],
        max_per_l2=p["max_per_l2"],
        total_capital=300000.0,
        cash_balance=300000.0,
        use_market_regime=True,
        use_inverse_vol=True,
        rebalance_weekday=p["rebalance_weekday"],
    )
    db.add(cfg)
    db.commit()
    db.refresh(cfg)
    return cfg


def config_to_dict(cfg: PortfolioConfig) -> dict[str, Any]:
    return {
        "account_key": cfg.account_key,
        "preset": cfg.preset,
        "topk": cfg.topk,
        "n_drop": cfg.n_drop,
        "max_per_l2": cfg.max_per_l2,
        "total_capital": round(float(cfg.total_capital), 2),
        "cash_balance": round(float(cfg.cash_balance), 2),
        "use_market_regime": bool(cfg.use_market_regime),
        "use_inverse_vol": bool(cfg.use_inverse_vol),
        "rebalance_weekday": int(cfg.rebalance_weekday),
        "updated_at": cfg.updated_at.isoformat(timespec="seconds") if cfg.updated_at else None,
    }


def update_portfolio_config(
    db: Session,
    updates: dict[str, Any],
    account_key: str = DEFAULT_ACCOUNT,
) -> PortfolioConfig:
    cfg = get_or_create_config(db, account_key)
    preset_id = updates.get("preset")
    if preset_id and preset_id in STRATEGY_PRESETS:
        p = STRATEGY_PRESETS[preset_id]
        cfg.preset = preset_id
        cfg.topk = int(updates.get("topk") or p["topk"])
        cfg.n_drop = int(updates.get("n_drop") or p["n_drop"])
        cfg.max_per_l2 = int(updates.get("max_per_l2") or p["max_per_l2"])
    else:
        if updates.get("topk") is not None:
            cfg.topk = max(1, min(50, int(updates["topk"])))
        if updates.get("n_drop") is not None:
            cfg.n_drop = max(1, min(cfg.topk, int(updates["n_drop"])))
        if updates.get("max_per_l2") is not None:
            cfg.max_per_l2 = max(1, min(10, int(updates["max_per_l2"])))

    if updates.get("total_capital") is not None:
        new_cap = max(10000.0, float(updates["total_capital"]))
        # If no open positions exist and cash_balance was still equal to old capital, keep them synced
        pos_count = (
            db.query(PortfolioPosition)
            .filter(PortfolioPosition.account_key == account_key, PortfolioPosition.shares > 0)
            .count()
        )
        if pos_count == 0 and updates.get("cash_balance") is None:
            cfg.cash_balance = new_cap
        cfg.total_capital = new_cap

    if updates.get("cash_balance") is not None:
        cfg.cash_balance = max(0.0, float(updates["cash_balance"]))
    if updates.get("use_market_regime") is not None:
        cfg.use_market_regime = bool(updates["use_market_regime"])
    if updates.get("use_inverse_vol") is not None:
        cfg.use_inverse_vol = bool(updates["use_inverse_vol"])
    if updates.get("rebalance_weekday") is not None:
        cfg.rebalance_weekday = int(updates["rebalance_weekday"]) % 7

    db.commit()
    db.refresh(cfg)
    return cfg


def upsert_position(
    db: Session,
    *,
    instrument: str,
    shares: int,
    avg_cost: float,
    name: str = "",
    entry_date: str = "",
    notes: str = "",
    account_key: str = DEFAULT_ACCOUNT,
) -> dict[str, Any]:
    inst = normalize_instrument(instrument)
    if not _is_main_board(inst):
        raise ValueError(f"{inst} 不是沪深主板股票，仅支持 60/00 主板持仓")
    shares_i = int(shares)
    if shares_i < 0:
        raise ValueError("持仓股数不能为负数")
    if shares_i == 0:
        delete_position(db, inst, account_key=account_key)
        return {"deleted": True, "instrument": inst}

    ind_map, _ = load_industry_map(auto_refresh=False)
    ind = get_industry(inst, ind_map)
    resolved_name = (name or "").strip() or (ind_map.get(inst) or {}).get("name") or inst
    edate = entry_date.strip() or date.today().isoformat()

    pos = (
        db.query(PortfolioPosition)
        .filter(
            PortfolioPosition.account_key == account_key,
            PortfolioPosition.instrument == inst,
        )
        .first()
    )
    if pos:
        pos.shares = shares_i
        pos.avg_cost = float(avg_cost)
        pos.name = resolved_name
        if entry_date.strip():
            pos.entry_date = entry_date.strip()
        pos.l1_industry = ind["l1"]
        pos.l2_industry = ind["l2"]
        pos.notes = notes
    else:
        pos = PortfolioPosition(
            account_key=account_key,
            instrument=inst,
            name=resolved_name,
            shares=shares_i,
            avg_cost=float(avg_cost),
            entry_date=edate,
            last_rebalance_date=date.today().isoformat(),
            l1_industry=ind["l1"],
            l2_industry=ind["l2"],
            notes=notes,
        )
        db.add(pos)

    db.commit()
    db.refresh(pos)
    return {
        "instrument": pos.instrument,
        "name": pos.name,
        "shares": pos.shares,
        "avg_cost": pos.avg_cost,
        "entry_date": pos.entry_date,
        "l1": pos.l1_industry,
        "l2": pos.l2_industry,
    }


def delete_position(
    db: Session,
    instrument: str,
    account_key: str = DEFAULT_ACCOUNT,
) -> bool:
    inst = normalize_instrument(instrument)
    deleted = (
        db.query(PortfolioPosition)
        .filter(
            PortfolioPosition.account_key == account_key,
            PortfolioPosition.instrument == inst,
        )
        .delete()
    )
    db.commit()
    return deleted > 0


def execute_rebalance_orders(
    db: Session,
    orders: list[dict[str, Any]],
    *,
    trade_date: str | None = None,
    signal_asof: str | None = None,
    account_key: str = DEFAULT_ACCOUNT,
) -> dict[str, Any]:
    """Commit executed sell/buy orders to positions, cash_balance, trade ledger, and NAV snapshot."""
    cfg = get_or_create_config(db, account_key)
    ind_map, _ = load_industry_map(auto_refresh=False)
    tdate = (trade_date or date.today().isoformat()).strip()
    asof = (signal_asof or tdate).strip()

    # Execute SELL orders before BUY orders so proceeds fund buys
    ordered = sorted(orders, key=lambda o: 0 if str(o.get("side", "")).upper() == "SELL" else 1)
    executed: list[dict[str, Any]] = []
    cash = float(cfg.cash_balance)

    for raw in ordered:
        side = str(raw.get("side") or "").upper()
        if side not in {"BUY", "SELL"}:
            raise ValueError(f"Unsupported side: {side}")
        inst = normalize_instrument(str(raw.get("instrument") or ""))
        shares = int(raw.get("shares") or 0)
        price = float(raw.get("price") or 0.0)
        if not inst or shares <= 0 or price <= 0:
            continue

        ind = get_industry(inst, ind_map)
        name = str(raw.get("name") or (ind_map.get(inst) or {}).get("name") or inst)
        reason = str(raw.get("reason") or ("周频调仓卖出" if side == "SELL" else "周频调仓买入"))
        amt = round(shares * price, 2)
        fee_rate = SELL_FEE_RATE if side == "SELL" else BUY_FEE_RATE
        commission = round(max(5.0, amt * fee_rate), 2)

        pos = (
            db.query(PortfolioPosition)
            .filter(
                PortfolioPosition.account_key == account_key,
                PortfolioPosition.instrument == inst,
            )
            .first()
        )

        if side == "SELL":
            if pos is None or pos.shares <= 0:
                continue
            sell_shares = min(shares, pos.shares)
            amt = round(sell_shares * price, 2)
            commission = round(max(5.0, amt * SELL_FEE_RATE), 2)
            pos.shares -= sell_shares
            pos.last_rebalance_date = tdate
            if pos.shares <= 0:
                db.delete(pos)
            cash += amt - commission
            shares = sell_shares
        else:
            if pos is None:
                pos = PortfolioPosition(
                    account_key=account_key,
                    instrument=inst,
                    name=name,
                    shares=shares,
                    avg_cost=price,
                    entry_date=tdate,
                    last_rebalance_date=tdate,
                    l1_industry=ind["l1"],
                    l2_industry=ind["l2"],
                    notes="",
                )
                db.add(pos)
            else:
                total_cost = pos.shares * pos.avg_cost + shares * price
                pos.shares += shares
                pos.avg_cost = round(total_cost / max(pos.shares, 1), 4)
                pos.last_rebalance_date = tdate
                pos.l1_industry = ind["l1"]
                pos.l2_industry = ind["l2"]
            cash = max(0.0, cash - amt - commission)

        tr = PortfolioTrade(
            account_key=account_key,
            trade_date=tdate,
            instrument=inst,
            name=name,
            side=side,
            shares=shares,
            price=price,
            amount=amt,
            commission=commission,
            reason=reason,
            signal_asof=asof,
        )
        db.add(tr)
        executed.append(
            {
                "instrument": inst,
                "name": name,
                "side": side,
                "shares": shares,
                "price": price,
                "amount": amt,
                "commission": commission,
                "reason": reason,
            }
        )

    cfg.cash_balance = round(cash, 2)
    db.flush()

    # Record NAV snapshot after execution
    open_positions = (
        db.query(PortfolioPosition)
        .filter(PortfolioPosition.account_key == account_key, PortfolioPosition.shares > 0)
        .all()
    )
    price_lookup = {normalize_instrument(str(o.get("instrument", ""))): float(o.get("price") or 0) for o in orders}
    mv = 0.0
    for p in open_positions:
        px = price_lookup.get(p.instrument) or p.avg_cost
        mv += p.shares * px
    total_eq = round(cfg.cash_balance + mv, 2)

    snap = (
        db.query(PortfolioNavSnapshot)
        .filter(
            PortfolioNavSnapshot.account_key == account_key,
            PortfolioNavSnapshot.snap_date == tdate,
        )
        .first()
    )
    if snap:
        snap.total_equity = total_eq
        snap.cash_balance = cfg.cash_balance
        snap.market_value = round(mv, 2)
        snap.position_count = len(open_positions)
    else:
        db.add(
            PortfolioNavSnapshot(
                account_key=account_key,
                snap_date=tdate,
                total_equity=total_eq,
                cash_balance=cfg.cash_balance,
                market_value=round(mv, 2),
                position_count=len(open_positions),
            )
        )

    db.commit()
    return {
        "ok": True,
        "executed_count": len(executed),
        "executed": executed,
        "cash_balance": cfg.cash_balance,
        "total_equity": total_eq,
        "position_count": len(open_positions),
    }


def get_portfolio_dashboard(
    db: Session,
    *,
    live_check: bool = False,
    account_key: str = DEFAULT_ACCOUNT,
) -> dict[str, Any]:
    """Assemble full实战执行台 payload in one fast backend call."""
    cfg = get_or_create_config(db, account_key)
    asof, ranked_rows = load_latest_signal_rankings()
    ind_map, ind_meta = load_industry_map(auto_refresh=True)

    pos_rows = (
        db.query(PortfolioPosition)
        .filter(PortfolioPosition.account_key == account_key, PortfolioPosition.shares > 0)
        .all()
    )
    positions = [
        {
            "instrument": p.instrument,
            "name": p.name,
            "shares": p.shares,
            "avg_cost": p.avg_cost,
            "entry_date": p.entry_date,
            "l1": p.l1_industry,
            "l2": p.l2_industry,
            "notes": p.notes,
        }
        for p in pos_rows
    ]

    # Collect candidate + held instruments for price/vol lookups
    quote_pool = plan_quote_pool(ranked_rows, [p["instrument"] for p in positions], int(cfg.topk))

    quotes = _fetch_sina_quotes_many(quote_pool) if quote_pool else {}
    missing_price_insts = [i for i in quote_pool if not (quotes.get(i) or {}).get("close")]
    fallback_prices = _load_fallback_qlib_prices(missing_price_insts, asof) if missing_price_insts else {}

    vol_map = load_vol_20d(quote_pool, asof)
    regime = compute_regime_exposure(
        asof,
        use_market_regime=bool(cfg.use_market_regime),
        sample_instruments=[r["instrument"] for r in ranked_rows[:REGIME_BREADTH_SAMPLE]],
    )

    plan = build_rebalance_plan(
        ranked_rows=ranked_rows,
        positions=positions,
        cash_balance=float(cfg.cash_balance),
        total_capital=float(cfg.total_capital),
        topk=int(cfg.topk),
        n_drop=int(cfg.n_drop),
        max_per_l2=int(cfg.max_per_l2),
        target_exposure=float(regime["target_exposure"]),
        use_inverse_vol=bool(cfg.use_inverse_vol),
        industry_map=ind_map,
        vol_map=vol_map,
        quotes=quotes,
        fallback_prices=fallback_prices,
        live_check=live_check,
        signal_asof=asof,
        rebalance_weekday=int(cfg.rebalance_weekday),
    )

    # Attach zero-lookahead pre-trade fundamental + 7-day event/announcement risk badges
    screen_insts = list(
        dict.fromkeys(
            [b["instrument"] for b in plan["buys"]]
            + [h["instrument"] for h in plan["holds"]]
        )
    )
    if screen_insts:
        stock_names = {
            item["instrument"]: item.get("name") or ""
            for item in (plan["buys"] + plan["holds"])
        }
        try:
            fmap = screen_fundamentals_batch(
                screen_insts,
                industry_map=ind_map,
                force_refresh=live_check,
            )
        except Exception:
            fmap = {}
        try:
            emap = screen_events_batch(
                screen_insts,
                stock_names=stock_names,
                force_refresh=live_check,
            )
        except Exception:
            emap = {}
        for b in plan["buys"]:
            finfo = fmap.get(b["instrument"])
            if finfo:
                b["fundamental"] = finfo
                if finfo["level"] == "RED":
                    b["risk_note"] = (b.get("risk_note") + "；" if b.get("risk_note") else "") + finfo["summary"]
            einfo = emap.get(b["instrument"])
            if einfo:
                b["event_risk"] = einfo
                if einfo["level"] in {"RED", "YELLOW"}:
                    b["risk_note"] = (b.get("risk_note") + "；" if b.get("risk_note") else "") + einfo["summary"]
        for h in plan["holds"]:
            finfo = fmap.get(h["instrument"])
            if finfo:
                h["fundamental"] = finfo
            einfo = emap.get(h["instrument"])
            if einfo:
                h["event_risk"] = einfo

    trades = (
        db.query(PortfolioTrade)
        .filter(PortfolioTrade.account_key == account_key)
        .order_by(PortfolioTrade.id.desc())
        .limit(30)
        .all()
    )
    trade_history = [
        {
            "id": t.id,
            "trade_date": t.trade_date,
            "instrument": t.instrument,
            "name": t.name,
            "side": t.side,
            "shares": t.shares,
            "price": round(float(t.price), 3),
            "amount": round(float(t.amount), 2),
            "commission": round(float(t.commission), 2),
            "reason": t.reason,
            "signal_asof": t.signal_asof,
        }
        for t in trades
    ]

    snaps = (
        db.query(PortfolioNavSnapshot)
        .filter(PortfolioNavSnapshot.account_key == account_key)
        .order_by(PortfolioNavSnapshot.snap_date.asc())
        .limit(252)
        .all()
    )
    account_nav = []
    if snaps:
        base_eq = float(snaps[0].total_equity) or float(cfg.total_capital) or 1.0
        for s in snaps:
            account_nav.append(
                {
                    "date": s.snap_date,
                    "total_equity": round(float(s.total_equity), 2),
                    "nav": round(float(s.total_equity) / base_eq, 4),
                    "position_count": s.position_count,
                }
            )

    shadow = _load_shadow_curves()

    return {
        "config": config_to_dict(cfg),
        "presets": list(STRATEGY_PRESETS.values()),
        "industry_meta": ind_meta,
        "regime": regime,
        "plan": plan,
        "trades": trade_history,
        "account_nav": account_nav,
        "shadow": shadow,
    }


def get_universe_rankings(
    db: Session,
    *,
    limit: int = 30,
    account_key: str = DEFAULT_ACCOUNT,
) -> dict[str, Any]:
    """Return latest main-board Top-N rankings enriched with industry, vol & live price."""
    limit = max(5, min(100, int(limit)))
    asof, ranked_rows = load_latest_signal_rankings()
    ind_map, ind_meta = load_industry_map(auto_refresh=True)
    top_rows = ranked_rows[:limit]
    insts = [r["instrument"] for r in top_rows]
    quotes = _fetch_sina_quotes_many(insts) if insts else {}
    vol_map = load_vol_20d(insts, asof)

    held = {
        p.instrument
        for p in db.query(PortfolioPosition)
        .filter(PortfolioPosition.account_key == account_key, PortfolioPosition.shares > 0)
        .all()
    }

    items: list[dict[str, Any]] = []
    for r in top_rows:
        inst = r["instrument"]
        q = quotes.get(inst) or {}
        ind = get_industry(inst, ind_map)
        name = str(q.get("name") or (ind_map.get(inst) or {}).get("name") or inst)
        v20 = vol_map.get(inst)
        items.append(
            {
                "rank": r["rank"],
                "instrument": inst,
                "name": name,
                "board": _board_label(inst),
                "l1": ind["l1"],
                "l2": ind["l2"],
                "score": round(r["score"], 4),
                "percentile": r["percentile"],
                "price": q.get("close"),
                "change": q.get("change"),
                "vol_20d": round(v20, 4) if v20 is not None else None,
                "is_held": inst in held,
                "is_st": _is_st_name(name),
            }
        )

    return {
        "asof": asof,
        "total_universe": len(ranked_rows),
        "industry_meta": ind_meta,
        "items": items,
    }


def record_daily_nav_snapshot(
    db: Session,
    *,
    snap_date: str | None = None,
    account_key: str = DEFAULT_ACCOUNT,
) -> dict[str, Any]:
    """Idempotently record today's account equity, cash, positions & benchmark close."""
    cfg = get_or_create_config(db, account_key)
    asof, _ = load_latest_signal_rankings()
    sdate = (snap_date or asof or date.today().isoformat()).strip()

    open_positions = (
        db.query(PortfolioPosition)
        .filter(PortfolioPosition.account_key == account_key, PortfolioPosition.shares > 0)
        .all()
    )
    insts = [p.instrument for p in open_positions]
    quotes = _fetch_sina_quotes_many(insts + ["SH000300"]) if insts else _fetch_sina_quotes_many(["SH000300"])
    missing = [i for i in insts if not (quotes.get(i) or {}).get("close")]
    fallbacks = _load_fallback_qlib_prices(missing, sdate) if missing else {}

    mv = 0.0
    for p in open_positions:
        px = float((quotes.get(p.instrument) or {}).get("close") or fallbacks.get(p.instrument) or p.avg_cost or 0.0)
        mv += p.shares * px

    total_eq = round(float(cfg.cash_balance) + mv, 2)
    bench_close = (quotes.get("SH000300") or {}).get("close")
    shadow = _load_shadow_curves()
    shadow_nav = None
    if shadow.get("curves"):
        shadow_nav = shadow["curves"][-1].get("strategy_nav")

    snap = (
        db.query(PortfolioNavSnapshot)
        .filter(
            PortfolioNavSnapshot.account_key == account_key,
            PortfolioNavSnapshot.snap_date == sdate,
        )
        .first()
    )
    if snap:
        snap.total_equity = total_eq
        snap.cash_balance = round(float(cfg.cash_balance), 2)
        snap.market_value = round(mv, 2)
        snap.position_count = len(open_positions)
        snap.benchmark_close = float(bench_close) if bench_close else snap.benchmark_close
        snap.shadow_nav = float(shadow_nav) if shadow_nav else snap.shadow_nav
    else:
        db.add(
            PortfolioNavSnapshot(
                account_key=account_key,
                snap_date=sdate,
                total_equity=total_eq,
                cash_balance=round(float(cfg.cash_balance), 2),
                market_value=round(mv, 2),
                position_count=len(open_positions),
                benchmark_close=float(bench_close) if bench_close else None,
                shadow_nav=float(shadow_nav) if shadow_nav else None,
            )
        )
    db.commit()
    return {
        "ok": True,
        "snap_date": sdate,
        "total_equity": total_eq,
        "cash_balance": round(float(cfg.cash_balance), 2),
        "market_value": round(mv, 2),
        "position_count": len(open_positions),
        "benchmark_close": bench_close,
    }
