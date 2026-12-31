"""Production weekly TopkDropout portfolio & rebalance engine.

Strategy discipline:
- Weekly TopkDropout (default Friday 14:45 check / 14:50 execution)
- 3 presets: top5 (drop2, L2<=2), top10 (drop3, L2<=2, default), top15 (drop4, L2<=3)
- Causal 4-tier market regime exposure (95% / 70% / 45% / 30%)
- 20-day inverse-volatility position sizing with per-stock weight cap
- 14:45 live limit-up skip & limit-down lock protection + 100-share board-lot rounding
- Persistent SQLite ledger (config, positions, trades, NAV snapshots)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session

from app.core.config import qlib_data_path
from app.db.models import (
    PortfolioConfig,
    PortfolioDecisionEvent,
    PortfolioLedgerEvent,
    PortfolioNavRevision,
    PortfolioNavSnapshot,
    PortfolioOrderRequest,
    PortfolioPosition,
    PortfolioTrade,
)
from app.services.order_rules import commission, sellable_shares, settle
from app.services.event_risk import screen_events_batch
from app.services.fundamental_risk import screen_fundamentals_batch
from app.services.industry_service import (
    get_industry,
    load_industry_map,
    normalize_instrument,
)
from app.services.leader_service import (
    forget_quotes,
    _board_label,
    _fetch_sina_quotes_many,
    _is_main_board,
)
from app.services.production.config import load_pipeline_config
from app.services.production.publication import current_signal_paths

DEFAULT_ACCOUNT = "default"
QUOTE_MAX_AGE_S = 600
LIMIT_UP_THRESHOLD = 0.095
LIMIT_DOWN_THRESHOLD = -0.095
HIGH_CHASE_THRESHOLD = 0.070
MIN_TRADE_AMOUNT = 3000.0  # avoid tiny dust rebalances

STRATEGY_PRESETS: dict[str, dict[str, Any]] = {
    "top5": {
        "id": "top5",
        "label": "极简 5 只",
        "tagline": "参数模板 · 集中持仓",
        "topk": 5,
        "n_drop": 2,
        "max_per_l2": 2,
        "rebalance_weekday": 4,
    },
    "top10": {
        "id": "top10",
        "label": "黄金 10 只",
        "tagline": "参数模板 · 默认档",
        "topk": 10,
        "n_drop": 3,
        "max_per_l2": 2,
        "rebalance_weekday": 4,
    },
    "top15": {
        "id": "top15",
        "label": "稳健 15 只",
        "tagline": "参数模板 · 分散持仓",
        "topk": 15,
        "n_drop": 4,
        "max_per_l2": 3,
        "rebalance_weekday": 4,
    },
}

def presets_with_evidence() -> list[dict[str, Any]]:
    """Presets, each tied to a matching replay report or labelled as a bare template."""
    report: dict[str, Any] = {}
    missing = "no_report"
    try:
        from app.services.production.research_store import matching
        from app.services.production.weekly_replay import report_problem

        conf = load_pipeline_config()
        found, refused = matching(conf, "state_dir", "last_weekly_replay.json", lambda r: report_problem(conf, r))
        report = found or {}
        if refused:
            missing = refused[0]["reason"]
    except Exception as e:
        missing = f"unavailable:{type(e).__name__}"

    def ref(run: dict[str, Any]) -> dict[str, Any]:
        ann, mdd = run["annualized_return"], run["max_drawdown"]
        return {"ann": ann, "mdd": mdd, "calmar": round(ann / abs(mdd), 2) if mdd else None,
                "fees": run.get("total_fees"), "net_return": run.get("total_return"),
                "n_filled": run.get("n_filled"), "target_exposure": run.get("avg_target_exposure"),
                "actual_exposure": run.get("avg_daily_exposure"), "n_weeks": run.get("n_weeks")}

    out = []
    for p in STRATEGY_PRESETS.values():
        item = {**p, "backtest_ref": None, "evidence": None, "evidence_missing": missing if not report
                else "other_preset"}
        params = report.get("params") or {}
        runs = report.get("runs") or {}
        if report and all(params.get(k) == p[k] for k in ("topk", "n_drop", "max_per_l2", "rebalance_weekday")):
            sig = report.get("signal") or {}
            dyn = runs["dynamic"]
            item["evidence_missing"] = None
            item["backtest_ref"] = {"regime_on": ref(dyn), "full_invest": ref(runs["frozen"])}
            item["evidence"] = {
                "report_id": f"{report['protocol']}@{report.get('finished_at')}", "run_id": report["run_id"],
                "kind": sig.get("kind"), "release_id": sig.get("release_id"),
                "data_version": report.get("data_version"), "scope_id": report["identity"]["scope_id"],
                "window": [dyn.get("start"), dyn.get("end")], "n_rebalances": dyn.get("n_rebalances"),
                "execution_model": report["execution_model"]["kind"],
                "limitations": report["execution_model"].get("limitations") or [],
                "forward_dates": sig.get("forward_dates"), "replay_dates": sig.get("replay_dates"),
                "use_inverse_vol": params.get("use_inverse_vol"), "initial_cash": report.get("initial_cash"),
                "fees": report["identity"]["fees"], "fixed_target": report.get("fixed_target"),
                "validated": False,
            }
        out.append(item)
    return out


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

    qlib.init(provider_uri=qlib_data_path(), region=REG_CN)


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
    _, asof, rows = load_signal_snapshot()
    return asof, rows


def load_signal_snapshot(release_id: str | None = None) -> tuple[str | None, str | None, list[dict[str, Any]]]:
    """(release_id, asof, ranking) of one release, the current one by default."""
    cfg = load_pipeline_config()
    if release_id:
        from app.services.production.publication import OFFICIAL, OFFICIAL_TRADEABLE, open_release

        d = open_release(cfg, release_id).path
        cur = {"release_id": release_id, "pred": d / OFFICIAL, "tradeable": d / OFFICIAL_TRADEABLE}
    else:
        cur = current_signal_paths(cfg)
    asof, rows = _rankings_from(cur["pred"], cur["tradeable"], cfg)
    return cur["release_id"], asof, rows


def _scope_stamp(cfg: dict[str, Any]) -> tuple:
    from app.services.board_cache import file_stamp
    from app.services.production.universe import scopes

    sc = scopes(cfg)
    uri = (cfg.get("paths") or {}).get("provider_uri")
    f = Path(str(uri or "")) / "instruments" / f"{sc['execution_pool']}.txt"
    return sc["execution_pool"], tuple(sc["exclude_prefixes"]), str(f), file_stamp(f)


def _rankings_from(pred_latest: Path, pred_tradeable: Path, cfg: dict[str, Any] | None = None
                   ) -> tuple[str | None, list[dict[str, Any]]]:
    target = pred_tradeable if pred_tradeable.exists() else pred_latest
    if not target.exists():
        return None, []

    cfg = load_pipeline_config() if cfg is None else cfg
    mtime = (target.stat().st_mtime, _scope_stamp(cfg))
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

    from app.services.production.universe import ExecutionScope

    scope = ExecutionScope.from_cfg(cfg)
    unknown = scope.unknown_on(asof)
    if unknown is None:
        members = scope.members(asof)
        sub = sub[sub.index.isin(members)]
    rows = rank_cross_section(sub[score_col])

    _SIGNAL_CACHE.update({"path": str(target), "mtime": mtime, "asof": asof, "rows": rows,
                          "scope": {"scope_id": scope.scope_id,
                                    "membership": unknown or "verified"}})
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
    cache_key = f"{asof or 'latest'}:{hashlib.sha1(','.join(unique_insts).encode()).hexdigest()}"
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


def _load_reference_prices(instruments: list[str], asof: str | None) -> dict[str, dict[str, Any]]:
    """Unadjusted daily closes from Qlib, usable only as reference marks."""
    out: dict[str, dict[str, Any]] = {}
    if not instruments:
        return out
    try:
        _ensure_qlib()
        from qlib.data import D

        end = asof or pd.Timestamp.today().strftime("%Y-%m-%d")
        start = (pd.Timestamp(end) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
        df = D.features(instruments, ["$close", "$factor"], start_time=start, end_time=end, freq="day")
        if df is not None and not df.empty:
            for inst, grp in df.groupby(level=0):
                g = grp.droplevel(0).dropna(subset=["$close"]).sort_index()
                if g.empty:
                    continue
                close, factor = float(g["$close"].iloc[-1]), g["$factor"].iloc[-1]
                if pd.isna(factor) or not float(factor) > 0:
                    continue
                raw_p = close / float(factor)
                if math.isfinite(raw_p) and raw_p > 0:
                    out[normalize_instrument(str(inst))] = {
                        "price": round(raw_p, 2), "time": str(pd.Timestamp(g.index[-1]).date())}
    except Exception:
        pass
    return out


def _now() -> datetime:
    return datetime.now()


def _session_days() -> list[str]:
    d = Path(qlib_data_path()) / "calendars"
    days: set[str] = set()
    for name in ("day.txt", "day_future.txt"):
        f = d / name
        if f.is_file():
            days.update(f.read_text(encoding="utf-8").split())
    try:
        ext = (load_pipeline_config().get("data") or {}).get("exchange_calendar")
        if ext and Path(ext).is_file():
            days.update(Path(ext).read_text(encoding="utf-8").split())
    except Exception:
        pass
    return sorted(days)


def latest_open_session(now: datetime | None = None) -> str | None:
    """Most recent trading session that has opened."""
    stamp = (now or _now()).strftime("%Y-%m-%d %H:%M:%S")
    opened = [d for d in _session_days() if f"{d} 09:15:00" <= stamp]
    return opened[-1] if opened else None


TRADING_WINDOWS = (("09:30:00", "11:30:00"), ("13:00:00", "15:00:00"))
PHASE_LABEL = {"pre_open": "尚未开盘", "lunch": "午间休市", "closed": "已收盘", "holiday": "非交易日",
               "calendar_unknown": "交易日历未知", "trading": "交易中"}


def market_phase(now: datetime | None = None, days: list[str] | None = None) -> str:
    now = now or _now()
    days = _session_days() if days is None else days
    today, hms = now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")
    if not days or days[-1] < today:
        return "calendar_unknown"
    if today not in days:
        return "holiday"
    if hms < TRADING_WINDOWS[0][0]:
        return "pre_open"
    if any(a <= hms < b for a, b in TRADING_WINDOWS):
        return "trading"
    return "lunch" if hms < TRADING_WINDOWS[1][0] else "closed"


def _window_of(t: datetime) -> tuple[str, str] | None:
    hms = t.strftime("%H:%M:%S")
    return next(((a, b) for a, b in TRADING_WINDOWS if a <= hms <= b), None)


def last_closed_session(now: datetime | None = None) -> str | None:
    stamp = (now or _now()).strftime("%Y-%m-%d %H:%M:%S")
    done = [d for d in _session_days() if f"{d} 15:00:00" <= stamp]
    return done[-1] if done else None


def classify_quote(q: dict[str, Any] | None, *, session: str | None, now: datetime | None = None,
                   phase: str | None = None) -> dict[str, Any]:
    """Separate display, valuation and simulated-fill uses of one quote."""
    q = q or {}
    now = now or _now()
    if phase is None:
        phase = market_phase(now)
    px = float(q.get("close") or 0.0)
    out = {"executable": False, "display": False, "valuation": None, "phase": phase,
           "price": px if px > 0 else None, "price_source": "sina_quote" if px > 0 else None,
           "price_time": q.get("quote_time"), "fetched_at": now.strftime("%Y-%m-%d %H:%M:%S"),
           "reason": None, "code": None}

    def no(code: str, why: str, **kw: Any) -> dict[str, Any]:
        return {**out, **kw, "code": code, "reason": why}

    if q.get("suspended"):
        return no("suspended", "停牌", display=px > 0)
    if not (math.isfinite(px) and px > 0):
        return no("no_quote", "无有效报价", price=None, price_source=None)
    out["display"] = True
    try:
        t = datetime.strptime(str(q.get("quote_time") or ""), "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return no("quote_time_missing", "报价缺少时间")
    if (t - now).total_seconds() > 5:
        return no("future_quote", "报价时间晚于当前")
    if session is None or t.strftime("%Y-%m-%d") != session:
        return no("stale_session", f"报价过期（{t:%Y-%m-%d}）")
    hms = t.strftime("%H:%M:%S")
    closed = now.strftime("%Y-%m-%d") > session or now.strftime("%H:%M:%S") >= "15:00:00"
    if closed and hms >= "14:57:00":
        out["valuation"] = "close"
    if phase != "trading" or now.strftime("%Y-%m-%d") != session:
        if not closed and phase == "lunch" and hms >= "11:20:00":
            out["valuation"] = "intraday"
        return no(phase if phase != "trading" else "stale_session", f"{PHASE_LABEL.get(phase, phase)}，不可模拟成交")
    if (now - t).total_seconds() > QUOTE_MAX_AGE_S:
        return no("quote_too_old", "盘中报价长时间未更新")
    if _window_of(t) != _window_of(now):
        return no("other_window", "报价不属于当前交易时段")
    return {**out, "executable": True, "valuation": "intraday"}


def side_block(q: dict[str, Any] | None, side: str) -> str | None:
    q = q or {}
    chg = q.get("change")
    if chg is None or not math.isfinite(float(chg)):
        return "缺少涨跌幅，无法判断涨跌停"
    if side == "BUY" and float(chg) >= LIMIT_UP_THRESHOLD:
        return "涨停，无法模拟买入"
    if side == "SELL" and float(chg) <= LIMIT_DOWN_THRESHOLD:
        return "跌停，无法模拟卖出"
    if side == "BUY" and _is_st_name(q.get("name")):
        return "ST 股票不可模拟买入"
    return None


def executable_quotes(instruments: list[str], *, fresh: bool = False
                      ) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    if fresh:
        forget_quotes(instruments)
    quotes = _fetch_sina_quotes_many(instruments) if instruments else {}
    now = _now()
    session, phase = latest_open_session(now), market_phase(now)
    return quotes, {i: classify_quote(quotes.get(i), session=session, now=now, phase=phase) for i in instruments}


def _load_shadow_curves() -> dict[str, Any]:
    """Load production TopkDropout shadow NAV curves for benchmark comparison."""
    now = time.time()
    if _SHADOW_CACHE["data"] is not None and now - float(_SHADOW_CACHE["ts"]) < 300:
        return _SHADOW_CACHE["data"]

    out: dict[str, Any] = {"available": False, "curves": [], "summary": {}}
    try:
        from app.services.production.research_store import locate

        cfg = load_pipeline_config()
        # Prefer production portfolio report_normal.pkl if present
        pdir = locate(cfg, "report_dir", "portfolio_topk_dropout")
        pkl_candidates = [
            pdir / "report_normal.pkl",
            pdir / "report_normal_1day.pkl",
        ]
        summary_file = pdir / "summary.json"
        if not summary_file.exists():
            summary_file = locate(cfg, "state_dir", "last_topk_dropout.json")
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
                summ = out["summary"] if isinstance(out["summary"], dict) else {}
                sig = summ.get("signal") if isinstance(summ.get("signal"), dict) else {}
                ex = summ.get("execution") if isinstance(summ.get("execution"), dict) else {}
                r, c = ret.iloc[-252:].iloc[1:], cost.iloc[-252:].iloc[1:]
                out["disclosure"] = {
                    "kind": sig.get("kind") or "legacy_unverified",
                    "release_id": sig.get("release_id"),
                    "forward_dates": sig.get("forward_dates"),
                    "replay_dates": sig.get("replay_dates"),
                    "n_days": len(r),
                    "gross_return": round(float((1.0 + r).prod() - 1.0), 6),
                    "net_return": round(float((1.0 + (r - c)).prod() - 1.0), 6),
                    "cost_rate_sum": round(float(c.sum()), 6),
                    "deal_price": ex.get("deal_price"),
                    "finished_at": summ.get("finished_at"),
                }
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


_OFF_SESSION_PHASES = ("pre_open", "lunch", "closed", "holiday")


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
    pricing: dict[str, dict[str, Any]] | None = None,
    reference_times: dict[str, str] | None = None,
    require_executable: bool = True,
    preview: bool = False,
) -> dict[str, Any]:
    """Build actionable weekly TopkDropout sell/buy/hold instructions.

    ``pricing`` decides whether each instrument has an executable quote; with
    ``require_executable`` orders priced only by reference are withheld.
    """
    reference_times = reference_times or {}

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
        is_suspended = bool(q.get("suspended")) or bool(live_check and q and price <= 0.0)
        if price <= 0.0:
            price = float(fallback_prices.get(inst) or 0.0)
        return name, price, chg_f, is_suspended

    def _provenance(inst: str, price: float) -> dict[str, Any]:
        q = quotes.get(inst) or {}
        info = (pricing or {}).get(inst)
        if info is not None and info.get("price"):
            return {"executable": bool(info["executable"]), "price_source": info["price_source"],
                    "price_time": info["price_time"], "price_note": info["reason"],
                    "valuation_use": info.get("valuation"), "price_code": info.get("code")}
        if info is None and float(q.get("close") or 0.0) > 0:
            return {"executable": True, "price_source": "quote", "price_time": q.get("ts"),
                    "price_note": None}
        if fallback_prices.get(inst):
            return {"executable": False, "price_source": "qlib_close", "price_time": reference_times.get(inst),
                    "price_note": "仅有日线参考收盘价"}
        if price > 0:
            return {"executable": False, "price_source": "avg_cost", "price_time": None,
                    "price_note": "无行情，以成本占位"}
        return {"executable": False, "price_source": None, "price_time": None, "price_note": "无行情"}

    def _plannable(info: dict[str, Any]) -> bool:
        # Outside trading hours a current-session quote still drafts a preview order;
        # the order keeps executable=False so it can never be filled in simulation.
        return (not require_executable or bool(info["executable"])
                or info.get("price_code") in _OFF_SESSION_PHASES)

    def _blocked(inst: str) -> bool:
        return not _plannable(_provenance(inst, 1.0))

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
                "sellable": sellable_shares(shares, int(p.get("locked_shares") or 0)),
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
                **_provenance(inst, price),
                "limit_down": bool(
                    live_check and ((chg is not None and chg <= LIMIT_DOWN_THRESHOLD) or suspended)
                ),
            }
        )

    total_equity = float(cash_balance) + pos_market_value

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
                elif not _plannable(pos):
                    pos["_lock_reason"] = f"{pos['price_note'] or '无可成交报价'}，暂不生成卖出单"
                    keep_list.append(pos)
                elif pos["sellable"] < pos["shares"]:
                    pos["_lock_reason"] = "当日买入的股份受 T+1 限制，下一交易日再卖出"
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
            if len(skipped_candidates) < 40:
                skipped_candidates.append({"instrument": inst, "name": q_name, "rank": row["rank"], "l2": l2,
                                           "reason": "无行情，暂无法生成买入单", "tag": "NO_EXECUTABLE_PRICE"})
            continue

        if _blocked(inst):
            if len(skipped_candidates) < 40:
                info = _provenance(inst, price)
                skipped_candidates.append({"instrument": inst, "name": q_name, "rank": row["rank"], "l2": l2,
                                           "reason": f"{info['price_note'] or '无可成交报价'}，仅供参考",
                                           "tag": "NO_EXECUTABLE_PRICE"})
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
        amt = round(amt, 2)
        fee = commission("SELL", amt) if amt > 0 else 0.0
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
        if -delta_shares > pos["sellable"]:
            delta_shares = -(pos["sellable"] // 100 * 100)
            target_shares = pos["shares"] + delta_shares
        delta_amt = abs(delta_shares) * pos["price"]
        pnl_pct = ((pos["price"] / pos["avg_cost"]) - 1.0) if pos["avg_cost"] > 0 else None
        cur_weight = (pos["market_value"] / total_equity) if total_equity > 0 else 0.0

        # Trim if overweight by >25% AND amount >= MIN_TRADE_AMOUNT AND not limit-down
        tradable = _plannable(pos)
        can_add = tradable and not (live_check and (pos["suspended"] or (pos["change"] or 0) >= LIMIT_UP_THRESHOLD))
        if tradable and delta_shares <= -100 and delta_amt >= MIN_TRADE_AMOUNT and not pos["limit_down"] and abs(delta_shares) >= pos["shares"] * 0.25:
            trim_shares = abs(delta_shares)
            amt = round(trim_shares * pos["price"], 2)
            fee = commission("SELL", amt)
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
        elif can_add and delta_shares >= 100 and delta_amt >= MIN_TRADE_AMOUNT and abs(delta_shares) >= max(pos["shares"] * 0.30, 100):
            add_amt = delta_shares * pos["price"]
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
                "sellable_shares": pos["sellable"],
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
                "exit_blocked": bool(pos.get("_lock_reason")),
            }
        )

    # New entries
    available_cash = round(float(cash_balance) + est_sell_proceeds - est_fees, 2)
    additions, buys = buys, []
    for add in additions:
        fill = settle("BUY", add["order_shares"], add["price"], cash=available_cash, held=0, clip=True)
        if fill is None:
            continue
        add.update(order_shares=fill.shares, target_shares=add["current_shares"] + fill.shares,
                   est_amount=fill.amount)
        available_cash = fill.cash_after
        est_buy_cost += fill.amount
        est_fees += fill.fee
        buys.append(add)

    for entry in new_entries:
        inst = entry["instrument"]
        w = weights.get(inst, 0.0)
        target_amt = invest_budget * w
        # Never exceed remaining cash budget, commission included
        want = int(math.floor(target_amt / max(entry["price"], 1e-6) / 100.0)) * 100
        fill = settle("BUY", want, entry["price"], cash=available_cash, held=0, clip=True) if want >= 100 else None
        lot_shares = fill.shares if fill else 0
        if fill is None:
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
        amt = fill.amount
        available_cash = fill.cash_after
        est_buy_cost += amt
        est_fees += fill.fee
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

    prov = {p["instrument"]: p for p in active_pos}
    keys = ("executable", "price_source", "price_time", "price_note", "valuation_use", "price_code")
    for o in sells + buys + holds:
        src = prov.get(o["instrument"]) or _provenance(o["instrument"], o["price"])
        o.update({k: src.get(k) for k in keys})
        if "action" in o:
            o["est_fee"] = commission("SELL" if o["action"] in ("EXIT", "TRIM") else "BUY", o["est_amount"])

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

    unvalued = [p["instrument"] for p in active_pos if not (p["executable"] or p.get("valuation_use"))]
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
            "post_cash_balance": round(float(cash_balance) + est_sell_proceeds - est_buy_cost - est_fees, 2),
            "valuation": "reference" if unvalued else ("close" if active_pos and all(
                p.get("valuation_use") == "close" for p in active_pos) else "live"),
            "reference_priced": unvalued,
            "preview": preview,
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

class LedgerConflict(RuntimeError):
    pass


class BookingRefused(LedgerConflict):
    """A refused scheduled booking with the facts kept for the audit trail."""

    def __init__(self, code: str, text: str, **facts: Any):
        super().__init__(f"{text}（{code}）")
        self.code, self.facts = code, facts


_LEDGER_LOCK = threading.RLock()
PLAN_TTL_S = 600
_BOOKABLE_OWNERS = {"official", "genesis_unverified"}


def _stamp(t: datetime | None = None) -> str:
    return (t or _now()).strftime("%Y-%m-%d %H:%M:%S")


@contextmanager
def _ledger_txn(db: Session, account_key: str) -> Iterator[None]:
    """Serialize ledger writes in this process and across database connections."""
    with _LEDGER_LOCK:
        try:
            db.rollback()
            db.execute(text("UPDATE portfolio_configs SET cash_balance = cash_balance WHERE account_key = :k"),
                       {"k": account_key})
            db.expire_all()
            yield
            db.commit()
        except IntegrityError as e:
            db.rollback()
            raise LedgerConflict("账本已被另一请求更新，请刷新后重试") from e
        except OperationalError as e:
            db.rollback()
            if "locked" in str(e).lower():
                raise LedgerConflict("账本正被另一请求写入，请稍后重试") from e
            raise
        except BaseException:
            db.rollback()
            raise


def _holdings(db: Session, account_key: str) -> dict[str, int]:
    return {p.instrument: int(p.shares) for p in sorted(_open_positions(db, account_key), key=lambda x: x.instrument)}


def _journal(db: Session, cfg: PortfolioConfig, kind: str, *, day: str | None = None, cash_delta: float = 0.0,
             shares: dict[str, int] | None = None, **detail: Any) -> None:
    db.flush()
    db.add(PortfolioLedgerEvent(
        account_key=cfg.account_key, day=day or _now().date().isoformat(), recorded_at=_stamp(), kind=kind,
        cash_delta=round(cash_delta, 2), cash_after=round(float(cfg.cash_balance), 2),
        positions_after=json.dumps(_holdings(db, cfg.account_key), sort_keys=True),
        detail=json.dumps({"shares": shares or {}, **detail}, sort_keys=True, ensure_ascii=False, default=str)))
    db.flush()


def _events(db: Session, account_key: str) -> list[PortfolioLedgerEvent]:
    return (db.query(PortfolioLedgerEvent).filter(PortfolioLedgerEvent.account_key == account_key)
            .order_by(PortfolioLedgerEvent.id).all())


def _open_journal(db: Session, cfg: PortfolioConfig, day: str | None = None) -> None:
    """Anchor the journal at the balances seen before the first journaled change."""
    if db.query(PortfolioLedgerEvent.id).filter(PortfolioLedgerEvent.account_key == cfg.account_key).first():
        return
    last = (db.query(PortfolioTrade.trade_date).filter(PortfolioTrade.account_key == cfg.account_key)
            .order_by(PortfolioTrade.trade_date.desc()).first())
    anchor = day or _now().date().isoformat()
    if last and last[0] > anchor:
        anchor = last[0]
    _journal(db, cfg, "opening", day=anchor, cash_delta=float(cfg.cash_balance),
             shares=_holdings(db, cfg.account_key))


def account_version(db: Session, cfg: PortfolioConfig) -> str | None:
    if cfg.id is None:
        return None
    key = cfg.account_key
    pos = sorted((p.instrument, int(p.shares), round(float(p.avg_cost), 4), p.entry_date)
                 for p in _open_positions(db, key))
    trade = (db.query(PortfolioTrade.id).filter(PortfolioTrade.account_key == key)
             .order_by(PortfolioTrade.id.desc()).first())
    ev = (db.query(PortfolioLedgerEvent.id).filter(PortfolioLedgerEvent.account_key == key)
          .order_by(PortfolioLedgerEvent.id.desc()).first())
    conf = {k: v for k, v in config_to_dict(cfg).items() if k != "updated_at"}
    body = json.dumps([conf, pos, list(trade or ()), list(ev or ())], sort_keys=True, default=str)
    return "acct-" + hashlib.sha256(body.encode()).hexdigest()[:16]


def get_config(db: Session, account_key: str = DEFAULT_ACCOUNT) -> PortfolioConfig | None:
    return db.query(PortfolioConfig).filter(PortfolioConfig.account_key == account_key).first()


def get_or_create_config(db: Session, account_key: str = DEFAULT_ACCOUNT) -> PortfolioConfig:
    cfg = get_config(db, account_key)
    if cfg:
        return cfg
    cfg = _default_config(account_key)
    db.add(cfg)
    _open_journal(db, cfg)
    db.commit()
    db.refresh(cfg)
    return cfg


def _default_config(account_key: str) -> PortfolioConfig:
    p = STRATEGY_PRESETS["top10"]
    return PortfolioConfig(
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
        "initialized": cfg.id is not None,
    }


def update_portfolio_config(
    db: Session,
    updates: dict[str, Any],
    account_key: str = DEFAULT_ACCOUNT,
) -> PortfolioConfig:
    get_or_create_config(db, account_key)
    with _ledger_txn(db, account_key):
        cfg = get_config(db, account_key)
        _open_journal(db, cfg)
        before = round(float(cfg.cash_balance), 2)
        _apply_config(db, cfg, updates, account_key)
        delta = round(float(cfg.cash_balance) - before, 2)
        if delta:
            _journal(db, cfg, "cash_flow", cash_delta=delta, source="user_input")
    db.refresh(cfg)
    return cfg


def _apply_config(db: Session, cfg: PortfolioConfig, updates: dict[str, Any], account_key: str) -> None:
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
        traded = db.query(PortfolioTrade).filter(PortfolioTrade.account_key == account_key).first() is not None
        pristine = pos_count == 0 and not traded and abs(float(cfg.cash_balance) - float(cfg.total_capital)) < 0.01
        if pristine and updates.get("cash_balance") is None:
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
    get_or_create_config(db, account_key)
    with _ledger_txn(db, account_key):
        cfg = get_config(db, account_key)
        _open_journal(db, cfg)
        pos = _set_position(db, account_key, inst, shares_i, avg_cost, resolved_name, entry_date, edate, ind, notes)
        out = {"instrument": pos.instrument, "name": pos.name, "shares": pos.shares, "avg_cost": pos.avg_cost,
               "entry_date": pos.entry_date, "l1": pos.l1_industry, "l2": pos.l2_industry}
    return out


def _set_position(db, account_key, inst, shares_i, avg_cost, resolved_name, entry_date, edate, ind, notes):
    pos = (
        db.query(PortfolioPosition)
        .filter(
            PortfolioPosition.account_key == account_key,
            PortfolioPosition.instrument == inst,
        )
        .first()
    )
    was = int(pos.shares) if pos else 0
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

    _journal(db, get_config(db, account_key), "position_edit", shares={inst: shares_i - was},
             avg_cost=float(avg_cost), source="user_input")
    return pos


def delete_position(
    db: Session,
    instrument: str,
    account_key: str = DEFAULT_ACCOUNT,
) -> bool:
    inst = normalize_instrument(instrument)
    with _ledger_txn(db, account_key):
        cfg = get_config(db, account_key)
        pos = db.query(PortfolioPosition).filter(PortfolioPosition.account_key == account_key,
                                                 PortfolioPosition.instrument == inst).first()
        if pos is None:
            return False
        if cfg is not None:
            _open_journal(db, cfg)
        was = int(pos.shares)
        db.delete(pos)
        if cfg is not None:
            _journal(db, cfg, "position_edit", shares={inst: -was}, source="user_input")
    return True


def _release_id() -> str | None:
    try:
        from app.services.production.publication import current_release_id

        return current_release_id(load_pipeline_config())
    except Exception:
        return None


def _parse_stamp(value: str, fmt: str, field: str) -> datetime:
    try:
        return datetime.strptime(value, fmt)
    except ValueError as e:
        raise ValueError(f"{field} 格式无效: {value}") from e


def _write_nav(db: Session, account_key: str, snap_date: str, cash: float, positions: list[Any],
               marks: dict[str, float], *, source: str = "close_valuation", stale: dict[str, str] | None = None,
               **extra: Any) -> dict[str, Any]:
    """Persist one NAV point; identical inputs are idempotent and changes add a revision."""
    missing = [p.instrument for p in positions if not (marks.get(p.instrument) or 0) > 0]
    if missing:
        return {"ok": False, "reason": "unpriced_positions", "instruments": missing,
                "message": f"以下持仓缺少行情，未记录净值: {', '.join(missing)}"}
    mv = round(sum(p.shares * marks[p.instrument] for p in positions), 2)
    cash = round(float(cash), 2)
    total = round(cash + mv, 2)
    body = {"total_equity": total, "cash_balance": cash, "market_value": mv, "position_count": len(positions),
            "positions": {p.instrument: [int(p.shares), round(float(marks[p.instrument]), 4)] for p in positions},
            "stale_marks": stale or {}, **{k: (float(v) if v else None) for k, v in extra.items()}}
    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    revs = (db.query(PortfolioNavRevision)
            .filter(PortfolioNavRevision.account_key == account_key, PortfolioNavRevision.snap_date == snap_date)
            .order_by(PortfolioNavRevision.revision).all())
    out = {"ok": True, "snap_date": snap_date, "total_equity": total, "cash_balance": cash, "market_value": mv,
           "position_count": len(positions), "stale_marks": stale or {}}
    if revs and revs[-1].digest == digest:
        return {**out, "revision": revs[-1].revision, "unchanged": True}
    snap = (db.query(PortfolioNavSnapshot)
            .filter(PortfolioNavSnapshot.account_key == account_key, PortfolioNavSnapshot.snap_date == snap_date)
            .first())
    n = revs[-1].revision + 1 if revs else 0
    if snap is not None and not revs:
        old = {k: getattr(snap, k) for k in ("total_equity", "cash_balance", "market_value", "position_count",
                                             "benchmark_close", "shadow_nav")}
        db.add(PortfolioNavRevision(account_key=account_key, snap_date=snap_date, revision=0, digest="legacy",
                                    source="legacy_unknown", recorded_at=_stamp(), body=json.dumps(old)))
        n = 1
    if snap is None:
        snap = PortfolioNavSnapshot(account_key=account_key, snap_date=snap_date)
        db.add(snap)
    snap.total_equity, snap.cash_balance, snap.market_value = total, cash, mv
    snap.position_count = len(positions)
    for k, v in extra.items():
        setattr(snap, k, float(v) if v else None)
    db.add(PortfolioNavRevision(account_key=account_key, snap_date=snap_date, revision=n, digest=digest,
                                source=source, recorded_at=_stamp(), body=json.dumps(body, sort_keys=True)))
    return {**out, "revision": n, "unchanged": False}


def _trade_dict(t: PortfolioTrade) -> dict[str, Any]:
    return {
        "id": t.id, "trade_date": t.trade_date, "instrument": t.instrument, "name": t.name, "side": t.side,
        "shares": t.shares, "price": round(float(t.price), 3), "amount": round(float(t.amount), 2),
        "commission": round(float(t.commission), 2), "reason": t.reason, "signal_asof": t.signal_asof,
        "source": t.source or "legacy_unknown", "price_source": t.price_source, "price_time": t.price_time,
        "filled_at": t.filled_at, "fee_source": t.fee_source, "dedupe_key": t.dedupe_key,
        "release_id": t.release_id,
    }


def _open_positions(db: Session, account_key: str) -> list[PortfolioPosition]:
    return (db.query(PortfolioPosition)
            .filter(PortfolioPosition.account_key == account_key, PortfolioPosition.shares > 0).all())


def _locked_shares(db: Session, account_key: str, day: str) -> dict[str, int]:
    """Shares bought on or after ``day``; T+1 keeps them from being sold that day."""
    locked: dict[str, int] = {}
    rows = (db.query(PortfolioTrade.instrument, PortfolioTrade.shares)
            .filter(PortfolioTrade.account_key == account_key, PortfolioTrade.side == "BUY",
                    PortfolioTrade.trade_date >= day))
    for inst, shares in rows:
        locked[inst] = locked.get(inst, 0) + int(shares)
    return locked


def _normalize_order(raw: dict[str, Any], default_source: str) -> dict[str, Any]:
    side = str(raw.get("side") or "").upper()
    if side not in {"BUY", "SELL"}:
        raise ValueError(f"Unsupported side: {side}")
    inst = normalize_instrument(str(raw.get("instrument") or ""))
    shares, price = int(raw.get("shares") or 0), float(raw.get("price") or 0.0)
    if not inst or shares <= 0 or not math.isfinite(price) or price <= 0:
        raise ValueError(f"{inst or '订单'} 的数量或价格无效")
    source = raw.get("source") or default_source
    if source not in {"manual", "simulated"}:
        raise ValueError(f"Unsupported source: {source}")
    if side == "BUY" and not _is_main_board(inst):
        raise ValueError(f"{inst} 不是沪深主板股票")
    fee = raw.get("commission")
    filled_at = raw.get("filled_at")
    if source == "simulated":
        if fee is not None or filled_at:
            raise ValueError("模拟成交的费用和时间由系统记录")
        if side == "BUY" and shares % 100:
            raise ValueError(f"{inst} 模拟买入须为 100 股整数倍")
    elif fee is not None and (not math.isfinite(float(fee)) or float(fee) < 0):
        raise ValueError("费用无效")
    out = {"instrument": inst, "side": side, "shares": shares, "price": price, "source": source,
           "commission": None if fee is None else float(fee), "filled_at": filled_at or None,
           "name": str(raw.get("name") or ""), "reason": str(raw.get("reason") or "")}
    if raw.get("order_id"):
        out["order_id"] = str(raw["order_id"])
    return out


def signal_owner(release_id: str | None, asof: str | None) -> dict[str, Any]:
    if not release_id or not asof:
        return {"scores_release_id": None, "scores_status": "legacy_unverified"}
    from app.services.production.publication import official_days, open_release, provenance_of

    try:
        cfg = load_pipeline_config()
        day = str(asof)[:10]
        o = official_days(cfg, open_release(cfg, release_id), [day])[day]
    except Exception:
        return {"scores_release_id": None, "scores_status": "owner_unknown"}
    return provenance_of(o)


def _plan_dir() -> Path:
    from app.services import board_cache as bc

    return bc._DISK_DIR.with_name(bc._DISK_DIR.name + "_plans")


def _plan_id(body: dict[str, Any]) -> str:
    return "plan-" + hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:24]


PLAN_PURPOSE = {"desk": "desk_fill", "scheduled": "reviewed_fill"}


def _origin(plan: Any) -> str:
    """Server-assigned origin of a plan body; plans issued before it was recorded have none."""
    if not isinstance(plan, dict):
        return "legacy_unknown"
    o = plan.get("origin")
    if o not in PLAN_PURPOSE or plan.get("purpose") != PLAN_PURPOSE[o]:
        return "legacy_unknown"
    if (o == "scheduled") != bool(plan.get("scheduled_event")):
        return "legacy_unknown"
    return o


def issue_plan(plan: dict[str, Any], *, account_key: str, release_id: str | None, owner: dict[str, Any],
               version: str | None, scheduled_event: str | None = None) -> dict[str, Any]:
    """Remember exactly what the server offered so a later fill can be matched to it."""
    now = _now()
    orders = [{"instrument": o["instrument"], "side": side, "shares": int(o["order_shares"])}
              for side, key in (("SELL", "sells"), ("BUY", "buys")) for o in plan[key] if o.get("executable")]
    phase = market_phase(now)
    asof = plan.get("signal_asof")
    why = ("account_not_initialized" if not version else "release_missing" if not release_id else
           f"owner:{owner.get('scores_status')}" if owner.get("scores_status") not in _BOOKABLE_OWNERS
           or not owner.get("scores_release_id") else
           phase if phase != "trading" else "no_orders" if not orders else None)
    if why is None:
        prev = [d for d in _session_days() if d < now.date().isoformat()]
        if not prev or asof != prev[-1]:
            why = "stale_signal"
    if why:
        return {"plan_id": None, "blocked": why, "account_version": version, "release_id": release_id,
                "scores_release_id": owner.get("scores_release_id"), "signal_asof": asof}
    close = datetime.strptime(f"{now:%Y-%m-%d} {_window_of(now)[1]}", "%Y-%m-%d %H:%M:%S")
    body = {"account_key": account_key, "release_id": release_id, "scores_release_id": owner["scores_release_id"],
            "signal_asof": asof, "account_version": version, "issued_at": _stamp(now),
            "review_deadline": _stamp(min(now + timedelta(seconds=PLAN_TTL_S), close)),
            "live_checked": bool(plan.get("live_checked")), "orders": orders, "decision": decision_snapshot(plan)}
    body["origin"] = "scheduled" if scheduled_event else "desk"
    body["purpose"] = PLAN_PURPOSE[body["origin"]]
    if scheduled_event:
        body["scheduled_event"] = scheduled_event
    pid = _plan_id(body)
    d = _plan_dir()
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f".{pid}.{os.getpid()}.{threading.get_ident()}"
    tmp.write_text(json.dumps(body, sort_keys=True), encoding="utf-8")
    tmp.replace(d / f"{pid}.json")
    for old in d.glob("plan-*.json"):
        try:
            if time.time() - old.stat().st_mtime > 86400:
                old.unlink()
        except OSError:
            pass
    return {"plan_id": pid, "blocked": None,
            **{k: v for k, v in body.items() if k not in ("orders", "account_key", "decision")}}


_ORDER_FIELDS = ("instrument", "name", "action", "rank", "order_shares", "shares", "price", "price_source",
                 "price_time", "executable", "price_code", "limit_status", "reason", "note", "tag")


def decision_snapshot(plan: dict[str, Any]) -> dict[str, Any]:
    """The parts of a desk plan needed to explain it later."""
    def rows(key: str) -> list[dict[str, Any]]:
        return [{f: o[f] for f in _ORDER_FIELDS if o.get(f) is not None} for o in plan.get(key) or []]

    return json.loads(json.dumps({
        "signal_asof": plan.get("signal_asof"), "summary": plan.get("summary") or {},
        "universe": plan.get("universe") or {}, "sells": rows("sells"), "buys": rows("buys"),
        "holds": rows("holds"), "skipped_candidates": rows("skipped_candidates")}, default=str))


def _decision(db: Session, account_key: str, key: str, kind: str, body: dict[str, Any], *, day: str,
              release_id: str | None = None, plan_id: str | None = None) -> PortfolioDecisionEvent:
    ev = PortfolioDecisionEvent(account_key=account_key, event_key=key[:160], day=day, kind=kind,
                                recorded_at=_stamp(), release_id=release_id, plan_id=plan_id,
                                body=json.dumps(body, ensure_ascii=False, sort_keys=True, default=str))
    db.add(ev)
    db.flush()
    return ev


def _body_of(e: PortfolioDecisionEvent) -> dict[str, Any] | None:
    try:
        b = json.loads(e.body)
    except (TypeError, ValueError):
        return None
    return b if isinstance(b, dict) else None


def _decision_summary(kind: str, b: dict[str, Any]) -> dict[str, Any]:
    """Keep the plan's own block, the review verdict and booked fills apart."""
    out: dict[str, Any] = {"stage": "unknown", "plan_blocked": None, "review": None, "booked": None,
                           "origin": None, "refused": None}
    if b.get("unreadable"):
        return {**out, "stage": "unreadable"}
    if kind == "scheduled_plan":
        binding = b.get("binding") if isinstance(b.get("binding"), dict) else {}
        orig = b.get("original") if isinstance(b.get("original"), dict) else {}
        out.update(stage="plan", plan_blocked=binding.get("blocked"),
                   origin="scheduled" if binding.get("blocked") else _origin(orig.get("plan")),
                   deadline=orig.get("effective_deadline"))
    elif kind == "scheduled_review":
        rows = [o for o in b.get("orders") or [] if isinstance(o, dict)]
        passed = sum(o.get("review") == "passed" for o in rows)
        out.update(stage="review", origin="scheduled", plan_blocked=b.get("plan_blocked"), review={
            "status": b.get("review_status") or "legacy_unverified", "blocked": b.get("review_blocked"),
            "passed": passed, "cancelled": len(rows) - passed, "reviewed_at": b.get("reviewed_at"),
            "deadline": b.get("deadline"), "late": b.get("late"),
            "bookable_seconds": b.get("bookable_seconds")})
    elif kind == "order_booked":
        ref = b.get("review_ref") if isinstance(b.get("review_ref"), dict) else {}
        origin = "manual" if b.get("source") == "manual" else _origin(b.get("plan"))
        out.update(stage="booking", origin=origin, booked={
            "executed": len(b.get("executed") or []), "source": b.get("source"),
            "review_event": ref.get("review_event"), "reviewed_at": ref.get("reviewed_at"),
            "order_ids": [x.get("order_id") for x in ref.get("fills") or []]})
    elif kind == "order_refused":
        out.update(stage="refusal", origin=b.get("origin"), refused={
            "code": b.get("code"), "review_event": b.get("review_event"),
            "unexecuted": b.get("unexecuted") or []})
    return out


def _decision_dict(e: PortfolioDecisionEvent) -> dict[str, Any]:
    b = _body_of(e)
    if b is None:
        b = {"unreadable": True}
    return {"id": e.id, "event_key": e.event_key, "day": e.day, "kind": e.kind, "recorded_at": e.recorded_at,
            "release_id": e.release_id, "plan_id": e.plan_id, "body": b, "summary": _decision_summary(e.kind, b)}


def list_decisions(db: Session, *, account_key: str = DEFAULT_ACCOUNT, limit: int = 50,
                   day: str | None = None) -> list[dict[str, Any]]:
    q = db.query(PortfolioDecisionEvent).filter(PortfolioDecisionEvent.account_key == account_key)
    if day:
        q = q.filter(PortfolioDecisionEvent.day == day)
    return [_decision_dict(e) for e in q.order_by(PortfolioDecisionEvent.id.desc()).limit(limit)]


def _find_decision(db: Session, account_key: str, key: str) -> PortfolioDecisionEvent | None:
    return (db.query(PortfolioDecisionEvent)
            .filter(PortfolioDecisionEvent.account_key == account_key, PortfolioDecisionEvent.event_key == key)
            .first())


SCHEDULED_PLAN = "scheduled_plan_v1"
_ORIGINAL_FIELDS = ("account_key", "release_id", "scores_release_id", "signal_asof", "account_version",
                    "issued_at", "review_deadline")


def _digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _clock(value: Any) -> datetime | None:
    try:
        return datetime.strptime(str(value), "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _review_window(day: str) -> tuple[datetime, datetime, timedelta]:
    from app.services.production.intraday_quotes import window
    from app.services.production.weekly_replay import QUOTE_MAX_AGE_MIN

    lo, hi = window(day, "review")
    return lo, hi, timedelta(minutes=QUOTE_MAX_AGE_MIN)


def _seal_original(plan_id: str, day: str, quote_sha: str, quote_store: str | None = None) -> dict[str, Any]:
    """Copy the plan just issued into the durable decision event."""
    plan = json.loads((_plan_dir() / f"{plan_id}.json").read_text(encoding="utf-8"))
    if _plan_id(plan) != plan_id:
        raise LedgerConflict("计划内容无效")
    _, cutoff, _ = _review_window(day)
    return {"protocol": SCHEDULED_PLAN, "plan_id": plan_id, "day": day, "quote_sha256": quote_sha,
            "strategy_cutoff": _stamp(cutoff), "effective_deadline": min(plan["review_deadline"], _stamp(cutoff)),
            "deadline_rule": "exclusive", "plan": plan, **({"quote_store": quote_store} if quote_store else {})}


def _planned_rows(decision: Any) -> list[tuple[str, dict[str, Any]]]:
    if not isinstance(decision, dict):
        raise TypeError("decision")
    rows = []
    for side, k in (("SELL", "sells"), ("BUY", "buys")):
        part = decision.get(k)
        if not isinstance(part, list) or not all(
                isinstance(o, dict) and isinstance(o.get("instrument"), str) for o in part):
            raise TypeError(k)
        rows += [(side, o) for o in part]
    return rows


def _open_original(base: PortfolioDecisionEvent, b: dict[str, Any], account_key: str, day: str
                   ) -> tuple[dict[str, Any] | None, str | None]:
    orig = b.get("original")
    if not isinstance(orig, dict):
        return None, "original_plan_missing"
    plan = orig.get("plan")
    if (orig.get("protocol") != SCHEDULED_PLAN or b.get("original_sha256") != _digest(orig)
            or not isinstance(plan, dict) or _plan_id(plan) != orig.get("plan_id")
            or not all(isinstance(plan.get(k), str) and plan[k] for k in _ORIGINAL_FIELDS)):
        return None, "original_plan_corrupt"
    issued, ttl = _clock(plan["issued_at"]), _clock(plan["review_deadline"])
    orders = plan.get("orders")
    if issued is None or ttl is None or not isinstance(orders, list) or not orders or not all(
            isinstance(o, dict) and isinstance(o.get("instrument"), str) and o.get("side") in ("BUY", "SELL")
            and type(o.get("shares")) is int and o["shares"] > 0 for o in orders):
        return None, "original_plan_corrupt"
    if len({(o["instrument"], o["side"]) for o in orders}) != len(orders):
        return None, "original_plan_corrupt"
    binding = b.get("binding") if isinstance(b.get("binding"), dict) else {}
    owner = b.get("provenance") if isinstance(b.get("provenance"), dict) else {}
    cutoff = _review_window(day)[1]
    links = [(orig["plan_id"], base.plan_id), (binding.get("plan_id"), base.plan_id),
             (plan["account_key"], account_key), (plan["release_id"], base.release_id),
             (plan["account_version"], b.get("account_version")),
             (plan["scores_release_id"], owner.get("scores_release_id")),
             (plan["signal_asof"], b["decision"].get("signal_asof")),
             (orig.get("day"), day), (base.day, day), (plan["issued_at"][:10], day),
             (orig.get("quote_sha256"), b.get("quote_sha256")), (orig.get("strategy_cutoff"), _stamp(cutoff)),
             (orig.get("effective_deadline"), _stamp(min(ttl, cutoff))), (orig.get("deadline_rule"), "exclusive"),
             *[(binding.get(k), plan[k]) for k in BINDING[1:]]]
    if "origin" in plan:
        links += [(_origin(plan), "scheduled"), (plan.get("scheduled_event"), base.event_key)]
    if any(x != y for x, y in links):
        return None, "original_plan_mismatch"
    if not orig.get("quote_sha256"):
        return None, "quote_version_missing"
    return orig, None


def _quote_problem(q: Any, side: str, day: str, now: datetime) -> str | None:
    from app.services.production.weekly_replay import _block_reason

    if not isinstance(q, dict) or q.get("suspended") or not (_finite(q.get("close")) or 0) > 0:
        return "suspended_or_no_quote"
    lo, hi, age = _review_window(day)
    at, got = _clock(q.get("ts")), _clock(q.get("received_at"))
    if at is None:
        return "quote_time_missing"
    if at.date().isoformat() != day:
        return "quote_other_session"
    if not hi - age <= at <= hi:
        return "quote_outside_window"
    if (at - now).total_seconds() > 5:
        return "quote_in_future"
    if got is None:
        return "received_time_missing"
    if not lo <= got <= hi:
        return "received_outside_window"
    if got > now:
        return "received_in_future"
    if _finite(q.get("change")) is None:
        return "change_missing"
    return _block_reason(q, side)


def _review_scheduled(base: PortfolioDecisionEvent, account_key: str, day: str, version: str | None,
                      quotes: dict[str, dict[str, Any]], quote_sha: str, now: datetime) -> dict[str, Any]:
    """Confirm or cancel the orders of the sealed original; never adds one."""
    b = _body_of(base)
    rows: list[tuple[str, dict[str, Any]]] = []
    blocked = moved = None
    orig = None
    if b is None:
        b, moved = {}, "original_plan_corrupt"
    else:
        binding = b.get("binding") if isinstance(b.get("binding"), dict) else {}
        blocked = binding.get("blocked") or (None if base.plan_id else "plan_unbound")
        moved = "plan_blocked:" + str(blocked) if blocked else None
        try:
            rows = _planned_rows(b.get("decision"))
        except TypeError:
            moved = moved or "original_plan_corrupt"
        if moved is None:
            orig, moved = _open_original(base, b, account_key, day)

    deadline, late = None, False
    if orig is not None:
        plan = orig["plan"]
        deadline = orig["effective_deadline"]
        late = now >= _clock(deadline)
        if late:
            moved = "review_expired"
        elif now < _clock(plan["issued_at"]):
            moved = "review_before_plan"
        elif not quote_sha:
            moved = "quote_version_missing"
        elif _release_id() != plan["release_id"]:
            moved = "release_changed"
        elif version != plan["account_version"]:
            moved = "account_changed"
        else:
            owner = signal_owner(plan["release_id"], plan["signal_asof"])
            if (owner.get("scores_status") not in _BOOKABLE_OWNERS or not owner.get("scores_release_id")
                    or owner["scores_release_id"] != plan["scores_release_id"]):
                moved = "owner_changed"

    allowed = {(o["instrument"], o["side"]): (n, o["shares"])
               for n, o in enumerate(orig["plan"]["orders"] if orig else [])}
    seen: dict[tuple[str, str], int] = {}
    for side, o in rows:
        seen[(o["instrument"], side)] = seen.get((o["instrument"], side), 0) + 1

    def verdict(k: tuple[str, str], o: dict[str, Any], q: Any) -> str | None:
        if moved:
            return moved
        if seen[k] > 1:
            return "duplicate_order"
        if not o.get("executable"):
            return "not_executable_at_plan"
        if k not in allowed:
            return "not_in_original_plan"
        if type(o.get("order_shares")) is not int or o["order_shares"] != allowed[k][1]:
            return "shares_mismatch"
        return _quote_problem(q, k[1], day, now)

    def row(k: tuple[str, str], shares: Any, price: Any, q: Any, why: str | None) -> dict[str, Any]:
        q = q if isinstance(q, dict) else {}
        return {"instrument": k[0], "side": k[1], "shares": shares,
                "order_id": f"{base.plan_id}:{allowed[k][0]}" if k in allowed else None,
                "plan_price": price, "review_price": _finite(q.get("close")), "review_time": q.get("ts"),
                "received_at": q.get("received_at"), "review": "cancelled" if why else "passed",
                "reason": why, "plan_reason": blocked}

    out = []
    for side, o in rows:
        k = (o["instrument"], side)
        q = quotes.get(k[0])
        out.append(row(k, o.get("order_shares"), o.get("price"), q, verdict(k, o, q)))
    out += [row(k, shares, None, quotes.get(k[0]), moved or "missing_from_review")
            for k, (_, shares) in allowed.items() if k not in seen]
    passed = sum(x["review"] == "passed" for x in out)
    status = "blocked" if moved else "passed" if out and passed == len(out) else "partial" if passed else "cancelled"
    return {"plan_event": base.event_key, "orders": out, "plan_blocked": blocked, "review_blocked": moved,
            "review_status": status, "reviewed_at": _stamp(now), "deadline": deadline,
            "deadline_rule": "exclusive", "late": late,
            "plan_quote_sha256": orig["quote_sha256"] if orig else None,
            "original_sha256": b.get("original_sha256") if orig else None}


SCHEDULED_REVIEW = "scheduled_review_v1"


def _review_digest(b: dict[str, Any]) -> str:
    return _digest({k: v for k, v in b.items() if k != "review_sha256"})


def record_scheduled_decision(db: Session, stage: str, day: str, quotes: dict[str, dict[str, Any]],
                              industry: dict[str, Any], quote_sha: str, *,
                              account_key: str = DEFAULT_ACCOUNT, quote_store: str | None = None) -> dict[str, Any]:
    """Keep the desk's decision for a rebalance day whether or not anything is traded.

    ``plan`` drafts from the sealed 14:45 quotes; ``review`` only confirms or cancels those orders.
    """
    key = f"scheduled:{day}:{stage}"
    db.rollback()
    cfg = get_config(db, account_key)
    if cfg is None:
        return {"ok": True, "skipped": True, "reason": "account_not_initialized"}
    if _find_decision(db, account_key, key) is not None:
        return {"ok": True, "duplicate": True, "event_key": key}
    version = account_version(db, cfg)
    held = _holdings(db, account_key)
    body: dict[str, Any] = {"quote_sha256": quote_sha, "account_version": version,
                            "cash": round(float(cfg.cash_balance), 2), "holdings": held}
    if stage == "review":
        base = _find_decision(db, account_key, f"scheduled:{day}:plan")
        if base is None:
            return {"ok": False, "reason": "scheduled_plan_missing"}
        release_id, plan_id = base.release_id, base.plan_id
        rev = _review_scheduled(base, account_key, day, version, quotes, quote_sha, _now())
        body.update(rev)
        rows = rev["orders"]
        passed = sum(x["review"] == "passed" for x in rows)
        left = int((_clock(rev["deadline"]) - _clock(rev["reviewed_at"])).total_seconds()) if passed else 0
        body.update(protocol=SCHEDULED_REVIEW, bookable_seconds=max(left, 0))
        body = json.loads(json.dumps(body, default=str))
        body["review_sha256"] = _review_digest(body)
        result = {"orders": len(rows), "cancelled": len(rows) - passed, "passed": passed,
                  "blocked": rev["plan_blocked"], "review_blocked": rev["review_blocked"],
                  "review_status": rev["review_status"], "reviewed_at": rev["reviewed_at"], "late": rev["late"],
                  "deadline": rev["deadline"], "bookable_seconds": body["bookable_seconds"],
                  "archive_only": not passed}
    else:
        release_id, asof, ranked = load_signal_snapshot()
        owner = signal_owner(release_id, asof)
        locked = _locked_shares(db, account_key, day) if held else {}
        positions = [{"instrument": p.instrument, "name": p.name, "shares": p.shares,
                      "locked_shares": locked.get(p.instrument, 0), "avg_cost": p.avg_cost,
                      "entry_date": p.entry_date} for p in _open_positions(db, account_key)]
        pool = plan_quote_pool(ranked, list(held), int(cfg.topk))
        now = _now()
        phase = market_phase(now)
        live = {i: {**quotes[i], "quote_time": quotes[i].get("ts")} for i in pool if i in quotes}
        pricing = {i: classify_quote(live.get(i), session=day, now=now, phase=phase) for i in pool}
        missing = [i for i in pool if not pricing[i]["price"]]
        refs = _load_reference_prices(missing, asof) if missing else {}
        regime = compute_regime_exposure(asof, use_market_regime=bool(cfg.use_market_regime),
                                         sample_instruments=[r["instrument"] for r in ranked[:REGIME_BREADTH_SAMPLE]])
        plan = build_rebalance_plan(
            ranked_rows=ranked, positions=positions, cash_balance=float(cfg.cash_balance),
            total_capital=float(cfg.total_capital), topk=int(cfg.topk), n_drop=int(cfg.n_drop),
            max_per_l2=int(cfg.max_per_l2), target_exposure=float(regime["target_exposure"]),
            use_inverse_vol=bool(cfg.use_inverse_vol), industry_map=industry, vol_map=load_vol_20d(pool, asof),
            quotes=live, fallback_prices={i: v["price"] for i, v in refs.items()}, live_check=True,
            signal_asof=asof, rebalance_weekday=int(cfg.rebalance_weekday), pricing=pricing,
            reference_times={i: v["time"] for i, v in refs.items()}, today=date.fromisoformat(day))
        plan["universe"] = {"size": len(ranked), "pool": _pool_name()}
        binding = issue_plan(plan, account_key=account_key, release_id=release_id, owner=owner, version=version,
                             scheduled_event=key)
        plan_id = binding.get("plan_id")
        body.update(provenance=owner, regime=regime, config=config_to_dict(cfg), binding=binding,
                    decision=decision_snapshot(plan))
        if plan_id:
            body["original"] = _seal_original(plan_id, day, quote_sha, quote_store)
            body["original_sha256"] = _digest(body["original"])
        result = {"orders": len(plan["sells"]) + len(plan["buys"]), "blocked": binding.get("blocked")}
    with _ledger_txn(db, account_key):
        if _find_decision(db, account_key, key) is not None:
            return {"ok": True, "duplicate": True, "event_key": key}
        if account_version(db, get_config(db, account_key)) != version:
            return {"ok": False, "reason": "account_changed_while_recording"}
        _decision(db, account_key, key, f"scheduled_{stage}", body, day=day, release_id=release_id,
                  plan_id=plan_id)
    return {"ok": True, "event_key": key, **result}


BINDING = ("plan_id", "release_id", "scores_release_id", "signal_asof", "review_deadline", "account_version")


def binding_of(plan: dict[str, Any]) -> dict[str, Any]:
    return {k: (plan.get("binding") or {}).get(k) for k in BINDING}


def _consumed_key(pid: str) -> str:
    return f"consumed:{pid}"


def _scheduled_event(db: Session, account_key: str, pid: str) -> PortfolioDecisionEvent | None:
    return (db.query(PortfolioDecisionEvent)
            .filter(PortfolioDecisionEvent.account_key == account_key, PortfolioDecisionEvent.plan_id == pid,
                    PortfolioDecisionEvent.kind == "scheduled_plan").first())


def _sealed_quotes(store: str, day: str, stage: str, sha: str) -> dict[str, Any]:
    from app.services.production.intraday_quotes import load_stage

    try:
        quotes, man = load_stage(Path(store), day, stage)
    except Exception as e:
        raise BookingRefused("quote_source_changed", "封存报价无法核验", origin="scheduled") from e
    if man.get("sha256") != sha:
        raise BookingRefused("quote_source_changed", "封存报价来源已变化", origin="scheduled")
    return quotes


def _check_window(orig: dict[str, Any], tdate: str, now: datetime, **facts: Any) -> None:
    facts = {"origin": "scheduled", "deadline": orig["effective_deadline"], **facts}
    if now >= _clock(orig["effective_deadline"]):
        raise BookingRefused("booking_expired", f"已过定时计划入账截止 {orig['effective_deadline']}", **facts)
    if tdate != orig["day"] or now.date().isoformat() != orig["day"]:
        raise BookingRefused("booking_other_session", "成交日与定时计划交易日不符", **facts)


def _check_context(db: Session, cfg: PortfolioConfig, plan: dict[str, Any], now: datetime, **facts: Any) -> None:
    facts = {"origin": "scheduled", **facts}
    if _release_id() != plan["release_id"]:
        raise BookingRefused("release_changed", "信号版本已更新", **facts)
    owner = signal_owner(plan["release_id"], plan["signal_asof"])
    if owner.get("scores_status") not in _BOOKABLE_OWNERS or owner.get("scores_release_id") != plan["scores_release_id"]:
        raise BookingRefused("owner_changed", "分数来源已变化", **facts)
    if account_version(db, cfg) != plan["account_version"]:
        raise BookingRefused("account_changed", "账户已变化", **facts)
    if market_phase(now) != "trading":
        raise BookingRefused("not_trading", "当前不在交易时段", **facts)


def _open_review(ev: PortfolioDecisionEvent, base: PortfolioDecisionEvent, b: dict[str, Any],
                 orig: dict[str, Any]) -> dict[str, Any]:
    facts = {"origin": "scheduled", "review_event": ev.event_key}

    def bad(code: str = "review_mismatch") -> BookingRefused:
        return BookingRefused(code, "复核记录损坏或与原计划不一致", **facts)

    r = _body_of(ev)
    if r is None:
        raise bad("review_corrupt")
    if r.get("protocol") != SCHEDULED_REVIEW:
        raise BookingRefused("review_unsealed", "旧复核记录无法核验，仅供查看", **facts)
    if r.get("review_sha256") != _review_digest(r):
        raise bad("review_corrupt")
    plan = orig["plan"]
    if (ev.kind != "scheduled_review" or ev.day != orig["day"] or ev.plan_id != orig["plan_id"]
            or ev.release_id != plan["release_id"] or r.get("plan_event") != base.event_key):
        raise bad()
    if r.get("review_blocked") or r.get("review_status") == "blocked":
        raise BookingRefused(f"review_blocked:{r.get('review_blocked') or 'unknown'}", "整份计划复核未通过", **facts)
    at, deadline = _clock(r.get("reviewed_at")), _clock(orig["effective_deadline"])
    if (r.get("original_sha256") != b["original_sha256"] or r.get("plan_quote_sha256") != orig["quote_sha256"]
            or not r.get("quote_sha256") or r.get("account_version") != plan["account_version"]
            or r.get("deadline") != orig["effective_deadline"] or r.get("deadline_rule") != "exclusive"
            or r.get("late") is not False or at is None or not _clock(plan["issued_at"]) <= at < deadline):
        raise bad()
    rows = r.get("orders")
    if not isinstance(rows, list) or not all(isinstance(o, dict) for o in rows):
        raise bad("review_corrupt")
    ids = {f"{orig['plan_id']}:{n}": o for n, o in enumerate(plan["orders"])}
    passed = [o for o in rows if o.get("review") == "passed"]
    status = "passed" if rows and len(passed) == len(rows) else "partial" if passed else "cancelled"
    if r.get("review_status") != status or {o["order_id"] for o in rows if o.get("order_id") is not None} != set(ids):
        raise bad()
    for o in passed:
        want = ids.get(o.get("order_id"))
        if (want is None or o.get("reason") is not None
                or any(o.get(k) != want[k] for k in ("instrument", "side", "shares"))
                or sum(x.get("order_id") == o["order_id"] for x in rows) != 1
                or _quote_problem({"close": o.get("review_price"), "ts": o.get("review_time"),
                                   "received_at": o.get("received_at"), "change": 0.0},
                                  o["side"], orig["day"], at)):
            raise bad()
    return r


def _refuse_rows(rows: list[dict[str, Any]], why: list[str | None], ids: list[str | None], code: str,
                 text: str, review_event: str) -> None:
    first = next((n for n, w in enumerate(why) if w), None)
    if first is None:
        return
    o = rows[first]
    raise BookingRefused(
        code, f"{o['instrument']} {o['side']} {o['shares']} 股{text}：{why[first]}，整批未入账",
        origin="scheduled", review_event=review_event,
        unexecuted=[{"order_id": i, "instrument": x["instrument"], "side": x["side"], "shares": x["shares"],
                     "reason": w or "batch_refused"} for x, w, i in zip(rows, why, ids)])


def _check_scheduled(db: Session, cfg: PortfolioConfig, rows: list[dict[str, Any]], given: dict[str, Any],
                     tdate: str, now: datetime, base: PortfolioDecisionEvent | None) -> dict[str, Any]:
    """Admit a scheduled batch only through the final review sealed for the same plan."""
    pid, key = str(given["plan_id"]), cfg.account_key
    facts = {"origin": "scheduled"}
    if base is None:
        raise BookingRefused("scheduled_plan_missing", "缺少定时计划的持久记录", **facts)
    if (db.query(PortfolioOrderRequest.id).filter(PortfolioOrderRequest.account_key == key,
                                                  PortfolioOrderRequest.plan_id == pid).first()
            or _find_decision(db, key, _consumed_key(pid)) is not None):
        raise BookingRefused("plan_already_booked", "该定时计划已入账", **facts)
    b = _body_of(base)
    orig, why = (None, "original_plan_corrupt") if b is None else (None, None)
    if b is not None:
        try:
            _planned_rows(b.get("decision"))
            orig, why = _open_original(base, b, key, base.day)
        except TypeError:
            why = "original_plan_corrupt"
    if orig is None:
        raise BookingRefused(why, "定时计划原件无法核验", **facts)
    plan = orig["plan"]
    if _origin(plan) != "scheduled":
        raise BookingRefused("plan_origin_unknown", "旧计划无法证明来源，仅供查看，请重新签发", **facts)
    wrong = [k for k in BINDING[1:] if given[k] != plan[k]]
    if wrong:
        raise BookingRefused("binding_mismatch", f"请求与计划不一致：{', '.join(wrong)}", **facts)
    ev = _find_decision(db, key, f"scheduled:{orig['day']}:review")
    if ev is None:
        raise BookingRefused("review_missing", "定时计划缺少有效复核", **facts)
    facts["review_event"] = ev.event_key
    _check_window(orig, tdate, now, review_event=ev.event_key)
    r = _open_review(ev, base, b, orig)
    if now < _clock(r["reviewed_at"]):
        raise BookingRefused("booking_before_review", "入账时间早于复核时间", **facts)
    _check_context(db, cfg, plan, now, review_event=ev.event_key)

    sealed = None
    if orig.get("quote_store"):
        try:
            _sealed_quotes(orig["quote_store"], orig["day"], "plan", orig["quote_sha256"])
            sealed = _sealed_quotes(orig["quote_store"], orig["day"], "review", r["quote_sha256"])
        except BookingRefused as e:
            e.facts.update(facts)
            raise

    allowed = {(o["instrument"], o["side"]): (f"{pid}:{n}", o["shares"]) for n, o in enumerate(plan["orders"])}
    verdicts: dict[str, list[dict[str, Any]]] = {}
    for o in r["orders"]:
        if o.get("order_id"):
            verdicts.setdefault(o["order_id"], []).append(o)
    count: dict[tuple[str, str], int] = {}
    for o in rows:
        k = (o["instrument"], o["side"])
        count[k] = count.get(k, 0) + 1
    ids, reasons = [], []
    for o in rows:
        k = (o["instrument"], o["side"])
        oid, shares = allowed.get(k, (None, None))
        vs = verdicts.get(oid, [])
        ids.append(oid)
        if count[k] > 1:
            w = "duplicate_order"
        elif oid is None:
            w = "not_in_original_plan"
        elif o.get("order_id") not in (None, oid):
            w = "order_id_mismatch"
        elif o["shares"] != shares:
            w = "shares_mismatch"
        elif not vs:
            w = "missing_from_review"
        elif len(vs) > 1 or vs[0].get("review") != "passed":
            w = str(vs[0].get("reason") or "review_cancelled")
        elif (now - _clock(vs[0]["review_time"])).total_seconds() > QUOTE_MAX_AGE_S:
            w = "review_quote_stale"
        elif sealed is not None and (
                _quote_problem(sealed.get(k[0]), k[1], orig["day"], _clock(r["reviewed_at"]))
                or _finite(sealed[k[0]].get("close")) != vs[0]["review_price"]
                or sealed[k[0]].get("ts") != vs[0]["review_time"]):
            w = "review_quote_mismatch"
        else:
            w = None
        reasons.append(w)
    _refuse_rows(rows, reasons, ids, "order_not_approved", "未获复核通过", ev.event_key)
    chosen = set(ids)
    left = [{"order_id": o.get("order_id"), "instrument": o.get("instrument"), "side": o.get("side"),
             "shares": o.get("shares"),
             "reason": "not_submitted" if o.get("review") == "passed" else o.get("reason")}
            for o in r["orders"] if o.get("order_id") not in chosen]
    return {"orig": orig, "order_ids": ids,
            "review_times": [_clock(verdicts[oid][0]["review_time"]) for oid in ids], "ref": {
        "plan_event": base.event_key, "review_event": ev.event_key, "review_id": ev.id,
        "review_sha256": r["review_sha256"], "original_sha256": r["original_sha256"],
        "quote_sha256": r["quote_sha256"], "reviewed_at": r["reviewed_at"], "deadline": r["deadline"],
        "not_booked": left}}


def _recheck_booking_time(gate: dict[str, Any], rows: list[dict[str, Any]], tdate: str, now: datetime) -> None:
    review = gate["ref"]["review_event"]
    _check_window(gate["orig"], tdate, now, review_event=review)
    reasons = ["review_quote_stale" if (now - ts).total_seconds() > QUOTE_MAX_AGE_S else None
               for ts in gate["review_times"]]
    _refuse_rows(rows, reasons, gate["order_ids"], "order_not_approved", "复核报价已过期", review)


def _check_plan(db: Session, cfg: PortfolioConfig, rows: list[dict[str, Any]], given: dict[str, Any],
                tdate: str, now: datetime) -> tuple[dict[str, Any], dict[str, Any] | None]:
    missing = [k for k in BINDING if not given.get(k)]
    if missing:
        raise ValueError(f"模拟成交缺少计划绑定字段：{', '.join(missing)}")
    pid = str(given["plan_id"])
    f = _plan_dir() / f"{pid}.json"
    if not pid.startswith("plan-") or Path(pid).name != pid:
        raise LedgerConflict("计划不存在或已失效，请重新复核")
    base = _scheduled_event(db, cfg.account_key, pid)
    if not f.is_file():
        if base is None:
            raise LedgerConflict("计划不存在或已失效，请重新复核")
        gate = _check_scheduled(db, cfg, rows, given, tdate, now, base)
        return gate["orig"]["plan"], gate
    try:
        plan = json.loads(f.read_text(encoding="utf-8"))
    except ValueError as e:
        raise LedgerConflict("计划内容无效") from e
    if not isinstance(plan, dict) or _plan_id(plan) != pid \
            or plan["account_key"] != cfg.account_key:
        raise LedgerConflict("计划内容无效")
    wrong = [k for k in BINDING[1:] if given[k] != plan[k]]
    if wrong:
        raise LedgerConflict(f"请求与计划不一致：{', '.join(wrong)}")
    origin = _origin(plan)
    if origin == "legacy_unknown":
        raise BookingRefused("plan_origin_unknown", "旧计划无法证明来源，仅供查看，请重新签发", origin=origin)
    if origin == "scheduled":
        if base is not None and base.event_key != plan["scheduled_event"]:
            raise BookingRefused("plan_origin_conflict", "计划来源与持久记录不一致", origin=origin)
        return plan, _check_scheduled(db, cfg, rows, given, tdate, now, base)
    if base is not None:
        raise BookingRefused("plan_origin_conflict", "计划来源与持久记录不一致", origin=origin)
    if _stamp(now) >= plan["review_deadline"] or tdate != plan["issued_at"][:10]:
        raise LedgerConflict("计划已过复核截止时间，请重新复核")
    if _release_id() != plan["release_id"]:
        raise LedgerConflict("信号版本已更新，请重新计算后再记录模拟成交")
    if signal_owner(plan["release_id"], plan["signal_asof"]).get("scores_release_id") != plan["scores_release_id"]:
        raise LedgerConflict("分数来源已变化，请重新复核")
    if account_version(db, cfg) != plan["account_version"]:
        raise LedgerConflict("账户已变化，请重新复核计划")
    allowed = {(o["instrument"], o["side"]): o["shares"] for o in plan["orders"]}
    seen = set()
    for o in rows:
        k = (o["instrument"], o["side"])
        if k in seen or allowed.get(k) != o["shares"]:
            raise ValueError(f"{o['instrument']} {o['side']} {o['shares']} 股与已复核计划不符")
        seen.add(k)
    return plan, None


def execute_rebalance_orders(db: Session, orders: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
    """Book one batch; a refused batch leaves a decision record and no ledger change."""
    try:
        return _execute_rebalance_orders(db, orders, **kw)
    except (ValueError, LedgerConflict) as e:
        _record_refusal(db, orders, kw, e)
        raise


def _record_refusal(db: Session, orders: list[dict[str, Any]], kw: dict[str, Any], err: Exception) -> None:
    account_key = kw.get("account_key") or DEFAULT_ACCOUNT
    try:
        with _ledger_txn(db, account_key):
            cfg = get_config(db, account_key)
            if cfg is None:
                return
            req = {k: v for k, v in kw.items() if k != "account_key" and v is not None}
            body = {"request": req, "orders": orders, "error": type(err).__name__, "reason": str(err),
                    "account_version": account_version(db, cfg), "cash": round(float(cfg.cash_balance), 2),
                    "holdings": _holdings(db, account_key)}
            if isinstance(err, BookingRefused):
                body.update(code=err.code, **err.facts)
            pid = str(kw.get("plan_id") or "")
            f = _plan_dir() / f"{pid}.json"
            if pid.startswith("plan-") and Path(pid).name == pid and f.is_file():
                plan = json.loads(f.read_text(encoding="utf-8"))
                if plan.get("account_key") == account_key:
                    body["plan"] = plan
            day = _now().date().isoformat()
            digest = hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()[:24]
            key = f"refused:{day}:{digest}"
            if _find_decision(db, account_key, key) is None:
                _decision(db, account_key, key, "order_refused", body, day=day,
                          release_id=str(kw.get("release_id") or "")[:128] or None, plan_id=pid[:64] or None)
    except Exception:
        import logging

        logging.getLogger(__name__).exception("could not record refused order batch")


def _execute_rebalance_orders(
    db: Session,
    orders: list[dict[str, Any]],
    *,
    trade_date: str | None = None,
    signal_asof: str | None = None,
    account_key: str = DEFAULT_ACCOUNT,
    source: str = "simulated",
    idempotency_key: str | None = None,
    release_id: str | None = None,
    plan_id: str | None = None,
    scores_release_id: str | None = None,
    review_deadline: str | None = None,
    account_version: str | None = None,
) -> dict[str, Any]:
    """Book one batch atomically under the shared cash and holding rules.

    Simulated fills must match a server-issued plan and take the system's live
    quote; manual fills keep the user's price and date and are rejected when
    they break a rule.
    """
    rows = [_normalize_order(o, source) for o in orders]
    if not rows:
        raise ValueError("没有订单")
    kinds = {o["source"] for o in rows}
    if len(kinds) > 1:
        raise ValueError("模拟成交与手工补录须分开提交")
    sim = kinds == {"simulated"}
    now = _now()
    if not sim and not trade_date:
        raise ValueError("手工补录须填写实际成交日期")
    day = _parse_stamp((trade_date or now.date().isoformat()).strip(), "%Y-%m-%d", "trade_date").date()
    if day > now.date():
        raise ValueError("trade_date 不能晚于今天")
    tdate = day.isoformat()
    asof = (signal_asof or ("" if sim else tdate)).strip()
    for o in rows:
        if o["filled_at"]:
            at = _parse_stamp(o["filled_at"], "%Y-%m-%d %H:%M:%S", "filled_at")
            if at > now or at.strftime("%Y-%m-%d") != tdate:
                raise ValueError(f"{o['instrument']} 成交时间须在 {tdate} 且不晚于当前")
    given = {"plan_id": plan_id, "release_id": release_id, "scores_release_id": scores_release_id,
             "signal_asof": signal_asof, "review_deadline": review_deadline, "account_version": account_version}
    ident: list[Any] = [tdate, asof, [{k: o[k] for k in ("instrument", "side", "shares", "price", "source",
                                                         "commission", "filled_at")} for o in rows], release_id]
    if sim:
        ident.append(given)
    if any(o.get("order_id") for o in rows):
        ident.append([o.get("order_id") for o in rows])
    fingerprint = hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()
    key = idempotency_key or (None if sim else f"manual:{fingerprint[:40]}")

    with _ledger_txn(db, account_key):
        cfg = get_config(db, account_key)
        if cfg is None:
            raise ValueError("账户尚未初始化，请先保存账户配置")
        if key:
            prior = (db.query(PortfolioTrade)
                     .filter(PortfolioTrade.account_key == account_key, PortfolioTrade.dedupe_key == key)
                     .order_by(PortfolioTrade.id).all())
            req = (db.query(PortfolioOrderRequest)
                   .filter(PortfolioOrderRequest.account_key == account_key, PortfolioOrderRequest.request_key == key)
                   .first())
            if prior or req:
                if not trade_date:
                    # A retry on a later day still names the batch booked under this key.
                    booked = prior[0].trade_date if prior else str(req.recorded_at)[:10]
                    fingerprint = hashlib.sha256(json.dumps([booked, *ident[1:]], sort_keys=True).encode()).hexdigest()
                if (req and req.request_hash != fingerprint) or any(t.request_hash != fingerprint for t in prior):
                    raise LedgerConflict("该去重键已用于另一批订单")
                again = {"ok": True, "duplicate": True, "dedupe_key": key, "executed_count": 0,
                         "executed": [_trade_dict(t) for t in prior], "skipped": [],
                         "cash_balance": round(float(cfg.cash_balance), 2), "total_equity": None,
                         "position_count": len(_open_positions(db, account_key))}
                done = _find_decision(db, account_key, _consumed_key(req.plan_id)) if req and req.plan_id else None
                ref = (_body_of(done) or {}).get("review_ref") if done is not None else None
                return {**again, "review_ref": ref} if ref else again
        plan = gate = None
        if sim:
            if not key:
                raise ValueError("模拟成交缺少请求键")
            now = _now()
            if not trade_date and now.date().isoformat() != tdate:
                raise LedgerConflict("交易日已切换，请重新提交")
            plan, gate = _check_plan(db, cfg, rows, given, tdate, now)
            release = release_id
        else:
            if plan_id or any(o.get("order_id") for o in rows):
                raise ValueError("手工补录不能携带计划绑定，请单独提交")
            release = _booked_release(release_id)
        _open_journal(db, cfg)
        db.add(PortfolioOrderRequest(account_key=account_key, request_key=key, request_hash=fingerprint,
                                     source=rows[0]["source"], plan_id=plan_id if sim else None,
                                     binding=json.dumps(given if sim else {"release_id": release_id}),
                                     recorded_at=_stamp(now)))
        out = _book(db, cfg, rows, tdate=tdate, asof=asof, key=key, fingerprint=fingerprint, now=now,
                    release=release, gate=gate)
        body = {"request_key": key, "source": rows[0]["source"], "plan": plan, "orders": rows,
                "executed": [t["id"] for t in out["executed"]], "skipped": out["skipped"],
                "clipped": out["clipped"], "cash": out["cash_balance"], "holdings": _holdings(db, account_key)}
        event = f"booked:{fingerprint[:40]}:{key}"[:160]
        if gate is not None:
            ids = {(o["instrument"], o["side"]): i for o, i in zip(rows, gate["order_ids"])}
            ref = {**gate["ref"],
                   "fills": [{"order_id": ids[(t["instrument"], t["side"])], "trade_id": t["id"],
                              "instrument": t["instrument"], "side": t["side"], "shares": t["shares"]}
                             for t in out["executed"]],
                   "not_booked": gate["ref"]["not_booked"] + [
                       {**x, "order_id": ids[(x["instrument"], x["side"])]} for x in out["skipped"]]}
            body["review_ref"] = out["review_ref"] = ref
            # One consumption per plan, enforced by the unique event key.
            event = _consumed_key(plan_id)
            _recheck_booking_time(gate, rows, tdate, _now())
        _decision(db, account_key, event, "order_booked", body, day=tdate, release_id=release,
                  plan_id=plan_id if sim else None)
        return out


def _booked_release(release_id: str | None) -> str | None:
    """Manual fills keep only the release the user named."""
    if not release_id:
        return None
    if release_id == _release_id():
        return release_id
    from app.services.production.publication import PublishError, open_release

    if Path(release_id).name != release_id or release_id.startswith("."):
        raise ValueError("无效的信号版本")
    try:
        return open_release(load_pipeline_config(), release_id).release_id
    except PublishError as e:
        raise ValueError(f"未知的信号版本：{release_id}") from e


def _book(db: Session, cfg: PortfolioConfig, rows: list[dict[str, Any]], *, tdate: str, asof: str,
          key: str | None, fingerprint: str, now: datetime, release: str | None,
          gate: dict[str, Any] | None = None) -> dict[str, Any]:
    account_key = cfg.account_key
    ind_map, _ = load_industry_map(auto_refresh=False)
    held = {p.instrument: p for p in _open_positions(db, account_key)}
    insts = list(dict.fromkeys([o["instrument"] for o in rows] + list(held)))
    quotes, pricing = executable_quotes(insts, fresh=True)
    extra: dict[str, Any] = {}
    if gate is not None:
        from app.services.production.weekly_replay import _block_reason

        # Fetching quotes takes time; judge the window and any new risk again.
        now = _now()
        review = gate["ref"]["review_event"]
        _recheck_booking_time(gate, rows, tdate, now)
        if _release_id() != release:
            raise BookingRefused("release_changed", "信号版本已更新", origin="scheduled", review_event=review)
        risks = []
        for o in rows:
            info, q = pricing[o["instrument"]], quotes.get(o["instrument"])
            risks.append((info["code"] or "not_executable") if not info["executable"] else
                         _block_reason(q, o["side"]) or ("change_missing" if side_block(q, o["side"]) else None))
        _refuse_rows(rows, risks, gate["order_ids"], "post_review_risk", "复核后出现新风险", review)
        extra = {"review_event": review, "order_ids": gate["order_ids"]}

    for o in rows:
        if o["source"] != "simulated":
            continue
        info = pricing[o["instrument"]]
        if not info["executable"]:
            raise ValueError(f"{o['instrument']} 无法模拟成交：{info['reason']}（{info['code']}）")
        if str(info["price_time"])[:10] != tdate:
            raise ValueError(f"{o['instrument']} 报价日期 {str(info['price_time'])[:10]} 与成交日 {tdate} 不符")
        why = side_block(quotes.get(o["instrument"]), o["side"])
        if why:
            raise ValueError(f"{o['instrument']} {why}")

    start = cash = round(float(cfg.cash_balance), 2)
    trades: list[PortfolioTrade] = []
    clipped: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    moved: dict[str, int] = {}
    stamp = _stamp(now)
    locked = _locked_shares(db, account_key, tdate)
    for o in sorted(rows, key=lambda x: 0 if x["side"] == "SELL" else 1):
        inst, side, sim = o["instrument"], o["side"], o["source"] == "simulated"
        pos = held.get(inst)
        price = float(pricing[inst]["price"]) if sim else o["price"]
        held_n = pos.shares if pos else 0
        free = sellable_shares(held_n, locked.get(inst, 0))
        if side == "SELL" and not sim and free < held_n and free < o["shares"] <= held_n:
            raise ValueError(f"{inst}: T+1 限制，{held_n - free} 股为当日买入，今日可卖 {free} 股")
        try:
            fill = settle(side, o["shares"], price, cash=cash, held=free, clip=sim, fee=o["commission"])
        except ValueError as e:
            raise ValueError(f"{inst}: {e}") from e
        if fill is None:
            if side == "BUY":
                reason = "现金不足一手（含佣金）"
            else:
                reason = "T+1 限制，当日买入不可卖" if held_n and not free else "无可卖持仓"
            skipped.append({"instrument": inst, "side": side, "reason": reason})
            continue
        if fill.clipped:
            clipped.append({"instrument": inst, "side": side, "requested": o["shares"], "filled": fill.shares})
        ind = get_industry(inst, ind_map)
        name = (o["name"] or (quotes.get(inst) or {}).get("name") or (ind_map.get(inst) or {}).get("name") or inst)[:64]
        if side == "SELL":
            pos.shares -= fill.shares
            pos.last_rebalance_date = tdate
            if pos.shares <= 0:
                db.delete(pos)
                del held[inst]
        elif pos is None:
            pos = PortfolioPosition(account_key=account_key, instrument=inst, name=name, shares=fill.shares,
                                    avg_cost=price, entry_date=tdate, last_rebalance_date=tdate,
                                    l1_industry=ind["l1"], l2_industry=ind["l2"], notes="")
            db.add(pos)
            held[inst] = pos
        else:
            total_cost = pos.shares * pos.avg_cost + fill.amount
            pos.shares += fill.shares
            pos.avg_cost = round(total_cost / pos.shares, 4)
            pos.last_rebalance_date = tdate
            pos.l1_industry, pos.l2_industry = ind["l1"], ind["l2"]
        moved[inst] = moved.get(inst, 0) + (fill.shares if side == "BUY" else -fill.shares)
        cash = fill.cash_after
        t = PortfolioTrade(
            account_key=account_key, trade_date=tdate, instrument=inst, name=name, side=side, shares=fill.shares,
            price=price, amount=fill.amount, commission=fill.fee, signal_asof=asof,
            reason=(o["reason"] or ("周频调仓卖出" if side == "SELL" else "周频调仓买入"))[:128],
            source=o["source"], price_source=pricing[inst]["price_source"] if sim else "user_input",
            price_time=pricing[inst]["price_time"] if sim else (o["filled_at"] or None),
            filled_at=stamp if sim else o["filled_at"], fee_source="user_input" if o["commission"] is not None else "estimated",
            dedupe_key=key, request_hash=fingerprint, release_id=release,
        )
        db.add(t)
        trades.append(t)
    if not trades:
        raise ValueError("没有可成交的订单：" + "；".join(f"{x['instrument']} {x['reason']}" for x in skipped))

    flow = sum((t.amount if t.side == "SELL" else -t.amount) - t.commission for t in trades)
    if abs(round(start + flow, 2) - cash) > 0.005 or cash < 0:
        raise RuntimeError("ledger cash does not reconcile")
    cfg.cash_balance = cash
    _journal(db, cfg, "trade", day=tdate, cash_delta=cash - start, shares=moved, request_key=key,
             source=rows[0]["source"], **extra)
    positions = list(held.values())
    marks = {i: float(pricing[i]["price"]) for i in held if (pricing.get(i) or {}).get("valuation")}
    unpriced = [i for i in held if i not in marks]
    equity = None if unpriced else round(cash + sum(p.shares * marks[p.instrument] for p in positions), 2)
    nav = {"ok": False, "reason": "awaiting_close", "instruments": unpriced,
           "message": "净值在收盘后按当日收盘价记录"}
    return {
        "ok": True, "duplicate": False, "dedupe_key": key, "executed_count": len(trades),
        "executed": [_trade_dict(t) for t in trades], "skipped": skipped, "clipped": clipped,
        "cash_balance": cash, "total_equity": equity, "position_count": len(positions),
        "nav_snapshot": nav, "account_version": account_version(db, cfg),
    }


def get_portfolio_dashboard(
    db: Session,
    *,
    live_check: bool = False,
    account_key: str = DEFAULT_ACCOUNT,
) -> dict[str, Any]:
    """Assemble full实战执行台 payload in one fast backend call."""
    cfg = get_config(db, account_key) or _default_config(account_key)
    preview = cfg.id is None
    version = account_version(db, cfg)
    release_id = _release_id()
    asof, ranked_rows = load_latest_signal_rankings()
    if _release_id() != release_id:
        release_id, asof, ranked_rows = load_signal_snapshot()
    ind_map, ind_meta = load_industry_map(auto_refresh=False)

    pos_rows = (
        db.query(PortfolioPosition)
        .filter(PortfolioPosition.account_key == account_key, PortfolioPosition.shares > 0)
        .all()
    )
    locked = _locked_shares(db, account_key, _now().date().isoformat()) if pos_rows else {}
    positions = [
        {
            "instrument": p.instrument,
            "name": p.name,
            "shares": p.shares,
            "locked_shares": locked.get(p.instrument, 0),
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

    quotes, pricing = executable_quotes(quote_pool, fresh=live_check)
    missing_price_insts = [i for i in quote_pool if not pricing[i]["price"]]
    refs = _load_reference_prices(missing_price_insts, asof) if missing_price_insts else {}
    fallback_prices = {i: v["price"] for i, v in refs.items()}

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
        pricing=pricing,
        reference_times={i: v["time"] for i, v in refs.items()},
        preview=preview,
        today=_now().date(),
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
    trade_history = [_trade_dict(t) for t in trades]

    snaps = (
        db.query(PortfolioNavSnapshot)
        .filter(PortfolioNavSnapshot.account_key == account_key)
        .order_by(PortfolioNavSnapshot.snap_date.desc())
        .limit(252)
        .all()
    )[::-1]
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
                    "benchmark_close": s.benchmark_close,
                }
            )

    shadow = _load_shadow_curves()

    plan["release_id"] = release_id
    owner = signal_owner(release_id, asof)
    plan["provenance"] = {**owner, "reference_only": owner.get("scores_status") != "official"}
    plan["universe"] = {"size": len(ranked_rows), "pool": _pool_name(), "label": pool_label(),
                        **((_SIGNAL_CACHE.get("scope") or {}) if _SIGNAL_CACHE.get("rows") is ranked_rows else {})}
    plan["market_phase"] = market_phase()
    plan["binding"] = issue_plan(plan, account_key=account_key, release_id=release_id, owner=owner, version=version)
    return {
        "release_id": release_id,
        "account_version": version,
        "cache": {"state": "live" if live_check else "computed",
                  "computed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "age_sec": 0.0, "error": None},
        "config": config_to_dict(cfg),
        "presets": presets_with_evidence(),
        "industry_meta": ind_meta,
        "regime": regime,
        "plan": plan,
        "trades": trade_history,
        "account_nav": account_nav,
        "shadow": shadow,
    }


def _pool_name() -> str | None:
    try:
        from app.services.production.universe import scopes

        return scopes(load_pipeline_config())["execution_pool"]
    except Exception:
        return None


def pool_label() -> str:
    name = _pool_name()
    return f"{str(name).upper()} 主板执行池" if name else "执行台主板候选池"


def dashboard_key(db: Session, account_key: str = DEFAULT_ACCOUNT) -> str:
    """Changes with the release, the account, its positions and ledger, and the day."""
    from app.services import board_cache as bc
    from app.services.industry_service import industry_cache_path
    from app.services.production.research_store import locate

    cfg = get_config(db, account_key)
    pos = sorted((p.instrument, p.shares, p.avg_cost, p.entry_date, p.name, p.notes, p.l1_industry, p.l2_industry)
                 for p in _open_positions(db, account_key))
    trade = (db.query(PortfolioTrade.id, PortfolioTrade.request_hash)
             .filter(PortfolioTrade.account_key == account_key).order_by(PortfolioTrade.id.desc()).first())
    snap = (db.query(PortfolioNavSnapshot.snap_date, PortfolioNavSnapshot.total_equity,
                     PortfolioNavSnapshot.position_count)
            .filter(PortfolioNavSnapshot.account_key == account_key)
            .order_by(PortfolioNavSnapshot.snap_date.desc()).first())
    conf = load_pipeline_config()
    from app.services.production.research_store import candidates_for

    reports = [bc.file_stamp(f) for f in candidates_for(conf, "state_dir", "last_weekly_replay.json")]
    shadow = locate(conf, "report_dir", "portfolio_topk_dropout")
    reports += [bc.file_stamp(shadow / n) for n in ("report_normal.pkl", "report_normal_1day.pkl")]
    return f"dashboard:v2:{account_key}:" + bc.fingerprint(
        str(db.get_bind().engine.url), bc.release_key(), config_to_dict(cfg) if cfg else None, pos,
        list(trade or ()), list(snap or ()), _now().date().isoformat(), latest_open_session(), market_phase(),
        account_version(db, cfg) if cfg else None,
        bc.file_stamp(industry_cache_path()), reports, _scope_stamp(conf))


def _prices_still_valid(view: dict[str, Any]) -> bool:
    """A cached order may only be shown while its quote would still classify as executable."""
    now = _now()
    session, phase = latest_open_session(now), market_phase(now)
    plan = view.get("plan") or {}
    deadline = (plan.get("binding") or {}).get("review_deadline")
    if deadline and _stamp(now) >= deadline:
        return False
    for o in (*plan.get("sells", []), *plan.get("buys", []), *plan.get("holds", [])):
        if o.get("executable") and o.get("price_source") == "sina_quote":
            quote = {"close": o.get("price"), "quote_time": o.get("price_time")}
            if not classify_quote(quote, session=session, now=now, phase=phase)["executable"]:
                return False
    return True


def _reference_only(view: dict[str, Any]) -> dict[str, Any]:
    """A stale view may be read but never offers a fill."""
    plan = dict(view.get("plan") or {})
    for k in ("sells", "buys", "holds"):
        plan[k] = [{**o, "executable": False, "price_code": "stale_cache", "price_note": "缓存已过期，仅供参考"}
                   for o in plan.get(k) or []]
    plan["binding"] = {**(plan.get("binding") or {}), "plan_id": None, "blocked": "stale_cache"}
    return {**view, "plan": plan}


def cached_dashboard(db: Session, *, live_check: bool = False, refresh: bool = False,
                     account_key: str = DEFAULT_ACCOUNT) -> dict[str, Any]:
    """Desk view through the board cache; the live check always fetches its own quotes."""
    from app.services import board_cache as bc

    if live_check:
        return get_portfolio_dashboard(db, live_check=True, account_key=account_key)
    key = dashboard_key(db, account_key)
    if not refresh:
        hit = bc.cache_get(key)
        stale = hit is None
        if stale:
            hit = bc.cache_get(key, allow_stale=True)
        if hit is not None and _prices_still_valid(hit):
            if stale:
                bind = db.get_bind()

                def rebuild() -> None:
                    with Session(bind=bind) as s:
                        cached_dashboard(s, refresh=True, account_key=account_key)

                bc.refresh_in_background(key, rebuild, "dashboard-swr")
            return {**(_reference_only(hit) if stale else hit), "cache": bc.cache_meta(key, hit=True, stale=stale)}
    out = get_portfolio_dashboard(db, live_check=False, account_key=account_key)
    db.expire_all()
    if dashboard_key(db, account_key) == key:
        bc.cache_set(key, out)
        out["cache"] = bc.cache_meta(key, hit=False)
    return out


def get_universe_rankings(
    db: Session,
    *,
    limit: int = 30,
    account_key: str = DEFAULT_ACCOUNT,
) -> dict[str, Any]:
    """Return latest main-board Top-N rankings enriched with industry, vol & live price."""
    limit = max(5, min(100, int(limit)))
    asof, ranked_rows = load_latest_signal_rankings()
    ind_map, ind_meta = load_industry_map(auto_refresh=False)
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


def balances_on(db: Session, cfg: PortfolioConfig, day: str) -> tuple[float, dict[str, int]] | str:
    """End-of-day cash and holdings replayed from the journal, or why that is impossible."""
    events = _events(db, cfg.account_key)
    if not events or events[0].kind != "opening":
        return "no_journal"
    if day < events[0].day:
        return "before_journal"
    cash, held = 0.0, {}
    total_cash, total_held = 0.0, {}
    for e in events:
        moved = json.loads(e.detail).get("shares") or {}
        total_cash += e.cash_delta
        for i, n in moved.items():
            total_held[i] = total_held.get(i, 0) + n
        if e.day <= day:
            cash += e.cash_delta
            for i, n in moved.items():
                held[i] = held.get(i, 0) + n
    total_held = {i: n for i, n in total_held.items() if n}
    if abs(total_cash - float(cfg.cash_balance)) > 0.01 or total_held != _holdings(db, cfg.account_key):
        return "journal_mismatch"
    held = {i: n for i, n in held.items() if n}
    if cash < -0.01 or any(n < 0 for n in held.values()):
        return "journal_inconsistent"
    return round(cash, 2), held


def _corporate_actions(since: dict[str, str], day: str) -> list[str] | None:
    """Holdings whose adjustment factor moved while held; None when that cannot be checked."""
    since = {i: d for i, d in since.items() if d < day}
    if not since:
        return []
    try:
        _ensure_qlib()
        from qlib.data import D

        df = D.features(sorted(since), ["$factor"], start_time=min(since.values()), end_time=day, freq="day")
    except Exception:
        return None
    if df is None or df.empty:
        return None
    out, seen = [], set()
    for inst, g in df.groupby(level=0):
        i = normalize_instrument(str(inst))
        f = g.droplevel(0)["$factor"].dropna()
        f = f[f.index >= pd.Timestamp(since.get(i, day))]
        if len(f):
            seen.add(i)
            if float(f.max() / f.min()) > 1.0005:
                out.append(i)
    return out if seen >= set(since) else None


def _held_since(events: list[PortfolioLedgerEvent], day: str) -> dict[str, str]:
    held: dict[str, int] = {}
    since: dict[str, str] = {}
    for e in sorted(events, key=lambda x: (x.day, x.id)):
        if e.day > day:
            continue
        detail = json.loads(e.detail)
        for i, n in (detail.get("shares") or {}).items():
            if held.get(i, 0) <= 0 < n:
                since[i] = e.day
            held[i] = held.get(i, 0) + n
        if e.kind == "corporate_action":
            since[detail["instrument"]] = e.day
    return {i: since[i] for i, n in held.items() if n > 0}


def record_corporate_action(db: Session, *, instrument: str, day: str, cash: float = 0.0, shares: int = 0,
                            note: str = "", account_key: str = DEFAULT_ACCOUNT) -> dict[str, Any]:
    """Book a verified dividend or share change against a holding."""
    inst = normalize_instrument(instrument)
    day = _parse_stamp(day, "%Y-%m-%d", "day").date().isoformat()
    if day > _now().date().isoformat() or not math.isfinite(cash):
        raise ValueError("除权除息日期或金额无效")
    with _ledger_txn(db, account_key):
        cfg = get_config(db, account_key)
        pos = next((p for p in _open_positions(db, account_key) if p.instrument == inst), None)
        if cfg is None or pos is None or pos.shares + shares <= 0:
            raise ValueError(f"{inst} 没有可调整的持仓")
        _open_journal(db, cfg)
        cfg.cash_balance = round(float(cfg.cash_balance) + cash, 2)
        if cfg.cash_balance < 0:
            raise ValueError("现金不足")
        pos.shares += int(shares)
        _journal(db, cfg, "corporate_action", day=day, cash_delta=cash, shares={inst: int(shares)},
                 instrument=inst, note=note)
        return {"ok": True, "cash_balance": cfg.cash_balance, "shares": pos.shares}


def reconcile_ledger(db: Session, account_key: str = DEFAULT_ACCOUNT) -> dict[str, Any]:
    """Opening cash + net deposits + sells - buys - fees must equal the stored cash."""
    cfg = get_config(db, account_key)
    events = _events(db, account_key)
    if cfg is None or not events:
        return {"ok": False, "reason": "no_journal"}
    opening = events[0].cash_delta
    flows = sum(e.cash_delta for e in events[1:] if e.kind == "cash_flow")
    actions = sum(e.cash_delta for e in events[1:] if e.kind == "corporate_action")
    keys = {json.loads(e.detail).get("request_key") for e in events if e.kind == "trade"}
    trades = [t for t in db.query(PortfolioTrade).filter(PortfolioTrade.account_key == account_key)
              if t.dedupe_key in keys]
    sells = sum(t.amount for t in trades if t.side == "SELL")
    buys = sum(t.amount for t in trades if t.side == "BUY")
    fees = sum(t.commission for t in trades)
    expected = round(opening + flows + actions + sells - buys - fees, 2)
    held: dict[str, int] = {}
    for e in events:
        for i, n in (json.loads(e.detail).get("shares") or {}).items():
            held[i] = held.get(i, 0) + n
    held = {i: n for i, n in held.items() if n}
    gap = round(float(cfg.cash_balance) - expected, 2)
    return {"ok": gap == 0 and held == _holdings(db, account_key), "opening_cash": opening, "net_deposits": flows,
            "corporate_actions": actions, "sells": round(sells, 2), "buys": round(buys, 2), "fees": round(fees, 2),
            "expected_cash": expected, "cash_balance": round(float(cfg.cash_balance), 2), "difference": gap,
            "positions_match": held == _holdings(db, account_key)}


def record_daily_nav_snapshot(
    db: Session,
    *,
    snap_date: str | None = None,
    account_key: str = DEFAULT_ACCOUNT,
) -> dict[str, Any]:
    """Value the account at the close of a completed session from that day's balances."""
    cfg = get_config(db, account_key)
    if cfg is None:
        return {"ok": False, "skipped": True, "reason": "account_not_initialized", "message": "账户尚未初始化"}
    now = _now()
    closed = last_closed_session(now)
    if closed is None:
        return {"ok": False, "reason": "calendar_unknown", "message": "交易日历未知，无法确定估值日"}
    sdate = _parse_stamp((snap_date or closed).strip(), "%Y-%m-%d", "snap_date").date().isoformat()
    if sdate > closed or sdate not in _session_days():
        return {"ok": False, "reason": "session_not_closed", "message": f"{sdate} 不是已收盘的交易日"}
    with _ledger_txn(db, account_key):
        cfg = get_config(db, account_key)
        if sdate == closed and not _events(db, account_key):
            later = (db.query(PortfolioTrade.id).filter(PortfolioTrade.account_key == account_key,
                                                        PortfolioTrade.trade_date > sdate).first())
            if later is None and not any((p.entry_date or "") > sdate for p in _open_positions(db, account_key)):
                _open_journal(db, cfg, sdate)
        state = balances_on(db, cfg, sdate)
        if isinstance(state, str):
            return {"ok": False, "reason": "unreconstructible", "detail": state,
                    "message": f"{sdate} 的账户余额无法重建（{state}）"}
        cash, held = state
        insts = sorted(held)
        moved = _corporate_actions(_held_since(_events(db, account_key), sdate), sdate)
        if moved is None or moved:
            return {"ok": False, "reason": "unreconstructible",
                    "detail": "corporate_actions_unknown" if moved is None else "corporate_action_unbooked",
                    "instruments": moved or [], "message": f"{sdate} 前的除权除息无法核对，未记录净值"}
        quotes, pricing = executable_quotes([*insts, "SH000300"])

        def close_of(i: str) -> float | None:
            info = pricing.get(i) or {}
            if info.get("valuation") == "close" and str(info.get("price_time"))[:10] == sdate:
                return float(info["price"])
            return None

        marks = {i: v for i in insts if (v := close_of(i))}
        need = [i for i in insts if i not in marks]
        refs = _load_reference_prices([*need, "SH000300"], sdate) if need or not close_of("SH000300") else {}
        stale: dict[str, str] = {}
        for i in need:
            r = refs.get(i)
            if r and r["time"] <= sdate:
                marks[i] = float(r["price"])
                if r["time"] < sdate:
                    stale[i] = r["time"]
        bench = close_of("SH000300")
        if bench is None and (refs.get("SH000300") or {}).get("time") == sdate:
            bench = float(refs["SH000300"]["price"])
        shadow = _load_shadow_curves()
        shadow_nav = next((c.get("strategy_nav") for c in reversed(shadow.get("curves") or [])
                           if c.get("date") == sdate), None)
        positions = [SimpleNamespace(instrument=i, shares=held[i]) for i in insts]
        res = _write_nav(db, account_key, sdate, cash, positions, marks, stale=stale,
                         source="close_valuation" if sdate == closed else "journal_replay",
                         benchmark_close=bench, shadow_nav=shadow_nav)
        if not res["ok"]:
            db.rollback()
            return res
        return {**res, "benchmark_close": bench, "benchmark_status": "ok" if bench else "unavailable"}
