"""Causal replay of the weekly rebalance desk.

Each rebalance day runs the desk's own ``build_rebalance_plan`` on the signal
that was available at 14:45, re-checks those orders at 14:50 and fills them
against one continuously rolled account.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from app.services.production.backtest_contract import BacktestBlocked, BacktestSignal
from app.services.order_rules import BUY_FEE_RATE, MIN_FEE, SELL_FEE_RATE, affordable_shares
from app.services.rebalance_service import (
    LIMIT_DOWN_THRESHOLD,
    LIMIT_UP_THRESHOLD,
    REGIME_BREADTH_SAMPLE,
    STRATEGY_PRESETS,
    _is_st_name,
    build_rebalance_plan,
    classify_regime_exposure,
    plan_quote_pool,
    rank_cross_section,
)

PLAN_TIME = "14:45:00"
REVIEW_TIME = "14:50:00"
PROTOCOL = "weekly_desk_replay_v3"
QUOTE_MAX_AGE_MIN = 15
COST_STRESS = (1.5, 2.0)

Quotes = dict[str, dict[str, Any]]


@dataclass
class Market:
    """Wide frames indexed by 'YYYY-MM-DD' session; prices as stored by qlib (adjusted)."""

    close: pd.DataFrame
    open: pd.DataFrame
    factor: pd.DataFrame
    bench: pd.Series

    def __post_init__(self):
        self.days = list(self.close.index)
        valid_f = self.factor.where(self.factor > 0)
        self.f = valid_f.ffill()
        self.raw_close = self.close / valid_f
        self.raw_open = self.open / valid_f
        self.last_close = self.close.ffill()


@dataclass
class Holding:
    shares: int
    factor: float
    avg_cost: float
    entry_date: str


@dataclass
class Account:
    cash: float
    holdings: dict[str, Holding] = field(default_factory=dict)
    flows: dict[str, float] = field(default_factory=dict)  # cash in minus cash out per instrument

    def positions(self) -> list[dict[str, Any]]:
        return [{"instrument": i, "shares": h.shares, "avg_cost": h.avg_cost, "entry_date": h.entry_date}
                for i, h in self.holdings.items()]

    def apply_corporate_actions(self, m: Market, day: str) -> list[dict[str, Any]]:
        done: list[dict[str, Any]] = []
        for i, h in list(self.holdings.items()):
            f = m.f.at[day, i]
            if np.isfinite(f) and f > 0 and abs(f / h.factor - 1) > 1e-4:
                value = h.shares / h.factor  # adjusted units
                cost = h.shares * h.avg_cost
                scaled = value * f
                h.shares = int(math.floor(scaled + 1e-6))
                residual = (scaled - h.shares) * float(m.last_close.at[day, i] / f)
                self.cash += max(0.0, residual)
                self.flows[i] = self.flows.get(i, 0.0) + max(0.0, residual)
                done.append({"date": day, "instrument": i, "factor_before": h.factor, "factor_after": float(f),
                             "shares_before": int(round(value * h.factor)), "shares_after": h.shares,
                             "cash": max(0.0, residual)})
                h.avg_cost = cost / h.shares if h.shares else h.avg_cost
                h.factor = float(f)
                if h.shares == 0:
                    del self.holdings[i]
        return done

    def mark(self, m: Market, day: str) -> float:
        v = 0.0
        for i, h in self.holdings.items():
            v += h.shares * float(m.last_close.at[day, i] / h.factor)
        return v


def _px(frame: pd.DataFrame, day: str, inst: str) -> float:
    try:
        v = float(frame.at[day, inst])
    except KeyError:
        return float("nan")
    return v if math.isfinite(v) and v > 0 else float("nan")


def proxy_quotes(m: Market, day: str, insts: list[str], *, field_name: str) -> Quotes:
    """Stand-in for a 14:45/14:50 quote built from one daily bar field."""
    k = m.days.index(day)
    if k == 0:
        raise BacktestBlocked("no_previous_session")
    prev = m.days[k - 1]
    adj = m.open if field_name == "open" else m.close
    raw = m.raw_open if field_name == "open" else m.raw_close
    out: Quotes = {}
    for i in insts:
        p = _px(raw, day, i)
        base = _px(m.last_close, prev, i)
        a = _px(adj, day, i)
        if not math.isfinite(p):
            out[i] = {"close": 0.0, "change": None}
        else:
            out[i] = {"close": p, "change": (a / base - 1) if math.isfinite(base) else None}
    return out


def _local(ts: Any) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_convert("Asia/Shanghai").tz_localize(None) if t.tzinfo is not None else t


def check_quote_time(quotes: Quotes, cutoff: str, stage: str | None = None) -> Quotes:
    """Timestamped quotes must be observed on the decision day, before and near the stage using them."""
    limit = pd.Timestamp(cutoff)
    for i, q in quotes.items():
        ts = q.get("ts")
        if ts is None:
            raise BacktestBlocked("quote_without_timestamp", {"instrument": i})
        try:
            at = _local(ts)
            got = _local(q["received_at"]) if q.get("received_at") else at
        except (TypeError, ValueError) as e:
            raise BacktestBlocked("quote_bad_timestamp", {"instrument": i, "ts": str(ts)}) from e
        if at > limit:
            raise BacktestBlocked("quote_after_cutoff", {"instrument": i, "ts": ts, "cutoff": cutoff})
        if at.normalize() != limit.normalize():
            raise BacktestBlocked("quote_from_other_session", {"instrument": i, "ts": ts, "cutoff": cutoff})
        # A halted stock keeps its last tick time; its receipt time proves when the halt was seen.
        halted = bool(q.get("suspended")) and bool(q.get("received_at"))
        if limit - (got if halted else at) > pd.Timedelta(minutes=QUOTE_MAX_AGE_MIN):
            raise BacktestBlocked("quote_stale", {"instrument": i, "ts": ts, "cutoff": cutoff})
        if got > limit:
            raise BacktestBlocked("quote_received_late", {"instrument": i, "received_at": q.get("received_at")})
        if stage and q.get("stage") not in (None, stage):
            raise BacktestBlocked("quote_wrong_stage", {"instrument": i, "stage": q.get("stage")})
        if q.get("session") not in (None, cutoff[:10]):
            raise BacktestBlocked("quote_from_other_session", {"instrument": i, "session": q.get("session")})
        if q.get("source") in ("close", "open", "daily_bar_proxy"):
            raise BacktestBlocked("quote_is_proxy", {"instrument": i})
    return quotes


def _quote_evidence(q: Quotes) -> dict[str, Any]:
    if not q:
        return {"n": 0}
    seen = [x for x in q.values() if x.get("ts")]
    return {"n": len(q), "timestamped": len(seen),
            "sources": sorted({str(x.get("source") or ("unnamed" if x.get("ts") else "daily_bar_proxy"))
                               for x in q.values()}),
            "latest_ts": max((str(x["ts"]) for x in seen), default=None),
            "latest_received_at": max((str(x["received_at"]) for x in seen if x.get("received_at")), default=None),
            "max_age_minutes": QUOTE_MAX_AGE_MIN, "timezone": "Asia/Shanghai"}


def signal_date_at(signal: BacktestSignal, dates: list[str], day: str, cutoff: str = PLAN_TIME) -> str | None:
    """Latest signal date that had been published by ``day cutoff``."""
    limit = f"{day} {cutoff}"
    for d in reversed(dates):
        if d >= day:
            continue
        if signal.strict:
            if signal.usable_at(d, limit) is None:
                return d
            continue
        src = signal.sources.get(d) or {}
        if src.get("problem") == "section_altered":
            continue
        ts = (src.get("available_at") if not src.get("problem") else None) or signal.published_at.get(d)
        if ts is not None and ts > limit:
            continue
        return d
    return None


def strict_signal(signal: BacktestSignal, prev: str, day: str) -> str | None:
    """Strict decisions use exactly the previous session's section."""
    return signal.usable_at(prev, f"{day} {PLAN_TIME}")


def _vol(m: Market, insts: list[str], asof: str) -> dict[str, float]:
    k = m.days.index(asof)
    win = m.close.iloc[max(0, k - 35):k + 1]
    out = {}
    for i in insts:
        s = win[i].dropna() if i in win else pd.Series(dtype=float)
        if len(s) >= 10:
            r = s.pct_change().dropna().iloc[-20:]
            if len(r) >= 8:
                v = float(r.std(ddof=1))
                if math.isfinite(v) and v > 0:
                    out[i] = v
    return out


def regime_at(m: Market, ranked: list[dict[str, Any]], asof: str, *, use_market_regime: bool) -> dict[str, Any]:
    b = m.bench.loc[:asof].dropna()
    c = ma20 = ma60 = None
    if len(b) >= 60:
        c, ma20, ma60 = float(b.iloc[-1]), float(b.iloc[-20:].mean()), float(b.iloc[-60:].mean())
    k = m.days.index(asof)
    sample = [r["instrument"] for r in ranked[:REGIME_BREADTH_SAMPLE] if r["instrument"] in m.close]
    win = m.close.loc[:, sample].iloc[max(0, k - 30):k + 1]
    above = valid = 0
    for i in sample:
        s = win[i].dropna()
        if len(s) >= 20:
            valid += 1
            above += float(s.iloc[-1]) > float(s.iloc[-20:].mean())
    return classify_regime_exposure(c, ma20, ma60, (above / valid) if valid else None,
                                    use_market_regime=use_market_regime)


def plan_decision(m: Market, acct: Account, scores: pd.Series, *, asof: str, day: str, quotes: Quotes,
                  exposure: float, industry: dict, params: dict[str, Any],
                  ranked: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    ranked = ranked if ranked is not None else rank_cross_section(scores)
    pool = plan_quote_pool(ranked, list(acct.holdings), params["topk"])
    fallback = {i: float(m.last_close.at[m.days[m.days.index(day) - 1], i] / h.factor)
                for i, h in acct.holdings.items()}
    return build_rebalance_plan(
        ranked_rows=ranked, positions=acct.positions(), cash_balance=acct.cash, total_capital=0.0,
        topk=params["topk"], n_drop=params["n_drop"], max_per_l2=params["max_per_l2"],
        target_exposure=exposure, use_inverse_vol=params.get("use_inverse_vol", True),
        industry_map=industry, vol_map=_vol(m, pool, asof),
        quotes={i: quotes[i] for i in pool if i in quotes}, fallback_prices=fallback,
        live_check=True, signal_asof=asof, today=date.fromisoformat(day),
        rebalance_weekday=params.get("rebalance_weekday", 4),
    )


def _block_reason(q: dict[str, Any] | None, side: str) -> str | None:
    if not q or q.get("suspended") or not (float(q.get("close") or 0) > 0):
        return "suspended_or_no_quote"
    if side == "BUY" and _is_st_name(q.get("name")):
        return "st_risk"
    chg = q.get("change")
    if chg is not None and math.isfinite(chg):
        if side == "BUY" and chg >= LIMIT_UP_THRESHOLD:
            return "limit_up"
        if side == "SELL" and chg <= LIMIT_DOWN_THRESHOLD:
            return "limit_down"
    return None


def review_plan(plan: dict[str, Any], quotes: Quotes) -> list[dict[str, Any]]:
    """Re-check the planned orders; review can cancel an order but never adds one."""
    rows = []
    for side, key in (("SELL", "sells"), ("BUY", "buys")):
        for o in plan[key]:
            why = _block_reason(quotes.get(o["instrument"]), side)
            rows.append({"instrument": o["instrument"], "side": side, "action": o["action"],
                         "rank": o.get("rank"), "planned_shares": int(o["order_shares"]),
                         "plan_price": o["price"], "plan_reason": o["reason"],
                         "review": "cancelled" if why else "passed", "review_reason": why,
                         "filled_shares": 0, "fill_price": None, "fee": 0.0, "fill_reason": None})
    return rows


def execute(acct: Account, orders: list[dict[str, Any]], quotes: Quotes, m: Market, day: str,
            fee_scale: float = 1.0) -> None:
    for o in orders:
        if o["review"] != "passed":
            continue
        i = o["instrument"]
        why = _block_reason(quotes.get(i), o["side"])
        if why:
            o["fill_reason"] = why
            continue
        px = float(quotes[i]["close"])
        shares = o["planned_shares"]
        if o["side"] == "SELL":
            h = acct.holdings.get(i)
            shares = min(shares, h.shares) if h else 0
            if shares <= 0:
                o["fill_reason"] = "nothing_held"
                continue
            if h.entry_date >= day:
                o["fill_reason"] = "t_plus_one_locked"
                continue
            amt = shares * px
            fee = max(MIN_FEE, amt * SELL_FEE_RATE) * fee_scale
            acct.cash += amt - fee
            acct.flows[i] = acct.flows.get(i, 0.0) + amt - fee
            h.shares -= shares
            if h.shares == 0:
                del acct.holdings[i]
        else:
            shares = shares // 100 * 100
            budget = acct.cash / fee_scale if fee_scale > 1 else acct.cash
            shares = affordable_shares(px, max(budget, 0.0), shares)
            if shares < 100:
                o["fill_reason"] = "insufficient_cash"
                continue
            if shares < o["planned_shares"]:
                o["fill_reason"] = "clipped_by_cash"
            amt = shares * px
            fee = max(MIN_FEE, amt * BUY_FEE_RATE) * fee_scale
            acct.cash -= amt + fee
            acct.flows[i] = acct.flows.get(i, 0.0) - amt - fee
            h = acct.holdings.get(i)
            if h:
                h.avg_cost = (h.avg_cost * h.shares + amt) / (h.shares + shares)
                h.shares += shares
            else:
                acct.holdings[i] = Holding(shares, float(m.f.at[day, i]), px, day)
        o.update(filled_shares=shares, fill_price=round(px, 4), fee=round(fee, 2), cash_after=round(acct.cash, 2),
                 cash_flow=(amt if o["side"] == "SELL" else -amt) - fee,
                 position_after=acct.holdings[i].shares if i in acct.holdings else 0)


def _stressed_return(nav: pd.Series, ledger: list[dict[str, Any]], k: float) -> float:
    """Total return had every fill cost ``k`` times its fee, holding the trades fixed."""
    fees = sum(o["fee"] for e in ledger for o in e["orders"])
    return float((nav.iloc[-1] - (k - 1) * fees) / nav.iloc[0] - 1)


def _week(d: str) -> tuple[int, int]:
    y, w, _ = date.fromisoformat(d).isocalendar()
    return y, w


def holiday_skips(days: list[str], weekday: int) -> list[str]:
    """Sessions that close a week in which the rebalance weekday did not trade."""
    weeks: dict[tuple[int, int], list[str]] = {}
    for d in days:
        weeks.setdefault(_week(d), []).append(d)
    return [w[-1] for w in list(weeks.values())[1:-1] if weekday not in {date.fromisoformat(d).weekday() for d in w}]


def complete_weeks(nav: pd.Series, calendar: list[str]) -> dict[str, Any]:
    """Weekly returns only between consecutive, fully observed week closes."""
    have = {str(pd.Timestamp(k).date()): float(v) for k, v in nav.items() if np.isfinite(v)}
    if not have:
        return {"returns": pd.Series(dtype=float), "excluded": [], "range": None}
    first, last = min(have), max(have)
    weeks: dict[tuple[int, int], list[str]] = {}
    for d in calendar:
        weeks.setdefault(_week(d), []).append(d)
    keys = sorted(weeks)
    out, excluded = {}, []
    prev_close = None
    for j, k in enumerate(keys):
        sess = weeks[k]
        if sess[-1] < first or sess[0] > last:
            continue
        close = sess[-1]
        if j == len(keys) - 1 and date.fromisoformat(close).weekday() < 4:
            excluded.append({"week_end": close, "reason": "week_end_unknown"})
            continue
        if close > last:
            excluded.append({"week_end": close, "reason": "week_unfinished"})
            continue
        if prev_close is None:
            excluded.append({"week_end": close, "reason": "no_prior_close"})
        elif missing := [d for d in sess if d not in have]:
            excluded.append({"week_end": close, "reason": f"nav_missing:{','.join(missing[:3])}"})
        else:
            out[pd.Timestamp(close)] = have[close] / have[prev_close] - 1
        prev_close = close if close in have else None
    r = pd.Series(out, dtype=float)
    return {"returns": r, "excluded": excluded,
            "range": [str(r.index[0].date()), str(r.index[-1].date())] if len(r) else None}


def weekly_returns(nav: pd.Series, calendar: list[str] | None = None) -> pd.Series:
    cal = calendar or [str(pd.Timestamp(k).date()) for k in nav.index]
    return complete_weeks(nav, cal)["returns"]


def span_metrics(nav: pd.Series, weeks: pd.Index, calendar: list[str]) -> dict[str, Any]:
    """Unrounded cumulative return and drawdown over exactly the paired weeks' span."""
    if not len(weeks):
        return {"start": None, "end": None, "cumulative": None, "max_drawdown": None}
    ends = [str(w.date()) for w in weeks]
    k0 = next(i for i, d in enumerate(calendar) if _week(d) == _week(ends[0]))
    start, end = calendar[k0 - 1], ends[-1]
    seg = nav.loc[pd.Timestamp(start):pd.Timestamp(end)]
    tail = nav.loc[pd.Timestamp(end):]
    head = nav.loc[:pd.Timestamp(start)]
    return {"start": start, "end": end, "head_return": float(head.iloc[-1] / head.iloc[0] - 1),
            "tail_return": float(tail.iloc[-1] / tail.iloc[0] - 1), "tail_end": str(tail.index[-1].date()), "sessions": int(len(seg)), "cumulative": float(seg.iloc[-1] / seg.iloc[0] - 1),
            "max_drawdown": float((seg / seg.cummax() - 1).min()),
            "volatility": float(seg.pct_change(fill_method=None).dropna().std() * math.sqrt(252)) if len(seg) > 2
            else None}


def block_interval(diff: pd.Series, *, block: int = 4, draws: int = 2000, seed: int = 0) -> dict[str, Any]:
    """95% interval of the mean weekly difference from resampled runs of consecutive weeks."""
    x = diff.to_numpy(dtype=float)
    out = {"method": "moving_block_bootstrap", "block_weeks": block, "draws": draws, "seed": seed,
           "n_weeks": int(len(x)), "low": None,
           "high": None}
    if len(x) < 2 * block:
        return {**out, "status": "insufficient_weeks"}
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(len(x) / block)
    starts = rng.integers(0, len(x) - block + 1, size=(draws, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :len(x)]
    lo, hi = np.percentile(x[idx].mean(axis=1), [2.5, 97.5])
    return {**out, "status": "ok", "low": round(float(lo), 5), "high": round(float(hi), 5)}


def paired_weeks(base: dict[str, Any], other: dict[str, Any], regimes: list[dict[str, Any]]) -> dict[str, Any]:
    """Week-by-week net return difference, grouped by the regime held going into each week."""
    cal = base.get("calendar") or [str(d.date()) for d in base["nav"].index]
    wa, wb = complete_weeks(base["nav"], cal), complete_weeks(other["nav"], cal)
    a, b = wa["returns"], wb["returns"]
    common = a.index.intersection(b.index)
    diff = b.loc[common] - a.loc[common]
    marks = [(pd.Timestamp(e["date"]), e["regime"]) for e in regimes]
    worst = {k: (None if not len(common) else {"week_end": str(v.loc[common].idxmin().date()),
                                                "return": float(v.loc[common].min())})
             for k, v in (("base", a), ("other", b))}
    rows = []
    for end, d in diff.items():
        prior = [r for t, r in marks if t <= end - pd.Timedelta(days=5)]
        regime = prior[-1] if prior else "cash"
        rows.append({"week_end": str(end.date()), "base": float(a[end]), "other": float(b[end]),
                     "diff": float(d), "regime": regime})
    groups: dict[str, list[float]] = {}
    years: dict[str, list[float]] = {}
    for r in rows:
        groups.setdefault(r["regime"], []).append(r["diff"])
        years.setdefault(r["week_end"][:4], []).append(r["diff"])
    sa, sb = span_metrics(base["nav"], common, cal), span_metrics(other["nav"], common, cal)
    gap = []
    if len(common) > 1:
        inside = [d for d in cal if sa["start"] < d <= sa["end"]]
        expected = {_week(d) for d in inside}
        gap = sorted(f"{y}-W{w:02d}" for y, w in expected - {_week(str(c.date())) for c in common})
    out = {"weeks": rows, "interval_95": block_interval(diff), "excluded": wa["excluded"],
           "unmatched": sorted({str(x.date()) for x in a.index.symmetric_difference(b.index)}),
           "gaps": gap, "span_base": sa, "span_other": sb, "worst_week": worst,
           "by_regime": {k: {"n_weeks": len(v), "mean_diff": round(float(np.mean(v)), 5)} for k, v in groups.items()},
           "by_year": {k: {"n_weeks": len(v), "mean_diff": round(float(np.mean(v)), 5)} for k, v in years.items()},
           "cost_stress_gain": {f"x{k:g}": round(_stressed_return(other["nav"], other["ledger"], k)
                                                 - _stressed_return(base["nav"], base["ledger"], k), 4)
                                for k in COST_STRESS}}
    if len(diff):
        best = diff.idxmax()
        rest = diff.drop(best)
        ca = float((1 + a.loc[rest.index]).prod() - 1) if len(rest) else None
        cb = float((1 + b.loc[rest.index]).prod() - 1) if len(rest) else None
        out["sensitivity"] = {
            "best_week": str(best.date()), "mean_diff": float(diff.mean()),
            "mean_diff_without_best": float(rest.mean()) if len(rest) else None,
            "cumulative_without_best": {"base": ca, "other": cb},
            "sign_flips": bool(len(rest) and np.sign(rest.mean()) != np.sign(diff.mean())),
            "winning_weeks": int((diff > 0).sum()),
            "intervals": {str(n): block_interval(diff, block=n) for n in (2, 4, 8)},
        }
    return out


QuoteSource = Callable[[str, str, list[str]], Quotes]


def replay(signal: BacktestSignal, m: Market, *, industry: dict, params: dict[str, Any], cash: float,
           exposure_path: dict[str, float] | float | None = None, quotes: QuoteSource | None = None,
           start: str | None = None, initial: dict[str, Holding] | None = None, end: str | None = None,
           calendar: list[str] | None = None, decisions: dict[str, str] | None = None,
           fee_scale: float = 1.0, industry_at: Callable[[str], dict] | None = None) -> dict[str, Any]:
    from app.services.industry_service import get_industry

    score = signal.pred["score"].unstack("instrument")
    score.index = [str(pd.Timestamp(d).date()) for d in score.index]
    dates = sorted(d for d in score.index if d in set(m.days))
    if not dates:
        raise BacktestBlocked("empty_signal")
    start = start or dates[0]
    days = [d for d in m.days if start <= d]
    end_signal = end or dates[-1]
    k_end = min(len(m.days) - 1, m.days.index(end_signal) + (0 if end else 1))
    days = [d for d in days if d <= m.days[k_end]]
    acct = Account(cash, copy.deepcopy(initial or {}))
    cal = calendar or m.days
    for i, h in acct.holdings.items():
        acct.flows[i] = -h.shares * h.avg_cost
    wd = params.get("rebalance_weekday", 4)

    def stage_quotes(day: str, stage: str, insts: list[str]) -> Quotes:
        if quotes is None:
            return proxy_quotes(m, day, insts, field_name="open" if stage == "plan" else "close")
        cutoff = f"{day} {PLAN_TIME if stage == 'plan' else REVIEW_TIME}"
        got = check_quote_time(quotes(day, stage, insts), cutoff, stage)
        absent = [i for i in insts if i not in got and math.isfinite(_px(m.close, day, i))]
        if absent:
            raise BacktestBlocked("quote_missing", {"date": day, "stage": stage, "instruments": absent[:10]})
        return {**{i: {"close": 0.0, "change": None, "suspended": True, "source": "suspended"} for i in insts},
                **got}

    nav: dict[str, float] = {}
    ledger: list[dict[str, Any]] = []
    exposures: list[float] = []
    max_l2: list[float] = []
    corr: list[float] = []
    skipped_decisions: list[dict[str, Any]] = []
    stale_marks: dict[str, int] = {}
    worst_stale: dict[str, int] = {}
    exposure_daily: list[float] = []
    actions: list[dict[str, Any]] = []
    for day in days:
        actions += acct.apply_corporate_actions(m, day)
        asof = None
        if date.fromisoformat(day).weekday() == wd:
            if decisions is not None:
                asof = decisions.get(day)
            else:
                asof = signal_date_at(signal, dates, day)
                prev = m.days[m.days.index(day) - 1] if m.days.index(day) else None
                if asof and prev and asof != prev:
                    skipped_decisions.append({"date": day, "used": asof, "expected": prev, "reason": "stale_signal"})
        if asof:
            s = score.loc[asof].dropna()
            ranked = rank_cross_section(s)
            pool = plan_quote_pool(ranked, list(acct.holdings), params["topk"])
            if exposure_path is None:
                reg = regime_at(m, ranked, asof, use_market_regime=True)
                exposure, regime = float(reg["target_exposure"]), reg["regime"]
            else:
                exposure = exposure_path if isinstance(exposure_path, float) else exposure_path.get(day)
                if exposure is None:
                    raise BacktestBlocked("frozen_exposure_missing", {"date": day})
                regime = "frozen"
            pq = stage_quotes(day, "plan", pool)
            if industry_at is not None:
                industry = industry_at(day)
            plan = plan_decision(m, acct, s, asof=asof, day=day, quotes=pq,
                                 exposure=exposure, industry=industry, params=params, ranked=ranked)
            involved = sorted({o["instrument"] for o in plan["sells"] + plan["buys"]})
            rq = stage_quotes(day, "review", involved) if involved else {}
            orders = review_plan(plan, rq)
            cash_before, held_before = acct.cash, {i: h.shares for i, h in acct.holdings.items()}
            execute(acct, orders, rq, m, day, fee_scale)
            if acct.cash < -1e-6:
                raise BacktestBlocked("negative_cash", {"date": day})
            mv = acct.mark(m, day)
            eq = acct.cash + mv
            l2: dict[str, float] = {}
            for i, h in acct.holdings.items():
                name = get_industry(i, industry)["l2"]
                l2[name] = l2.get(name, 0.0) + h.shares * float(m.last_close.at[day, i] / h.factor) / eq
            held = list(acct.holdings)
            k = m.days.index(day)
            c = None
            if len(held) > 1:
                r = m.close.loc[:, held].iloc[max(0, k - 20):k + 1].pct_change(fill_method=None).corr().to_numpy()
                upper = r[np.triu_indices_from(r, 1)]
                upper = upper[np.isfinite(upper)]
                c = round(float(upper.mean()), 4) if len(upper) else None
                if c is not None:
                    corr.append(c)
            top_l2 = max(l2.items(), key=lambda kv: kv[1]) if l2 else (None, 0.0)
            max_l2.append(top_l2[1])
            exposures.append(mv / eq if eq else 0.0)
            ledger.append({
                "date": day, "signal_asof": asof, "source": signal.sources.get(asof),
                "corporate_actions": actions,
                "cash_before": round(cash_before, 2), "holdings_before": held_before,
                "quote_evidence": {"plan": _quote_evidence(pq), "review": _quote_evidence(rq)}, "plan_at": f"{day} {PLAN_TIME}", "review_at": f"{day} {REVIEW_TIME}",
                "regime": regime, "target_exposure": exposure, "top_ranked": [r["instrument"] for r in ranked[:5]],
                "orders": orders, "locked": [{"instrument": h["instrument"], "reason": h["note"]}
                                             for h in plan["holds"] if h["limit_status"] != "OK"],
                "skipped": [{"instrument": x["instrument"], "rank": x["rank"], "tag": x["tag"], "reason": x["reason"]}
                            for x in plan["skipped_candidates"]],
                "holdings": {i: h.shares for i, h in acct.holdings.items()},
                "cash": round(acct.cash, 2), "equity": round(eq, 2),
                "top_l2": {"l2": top_l2[0], "weight": round(top_l2[1], 4)}, "holding_corr_20d": c,
                "quote_coverage": round(sum(float((pq.get(i) or {}).get("close") or 0) > 0 for i in pool) / len(pool),
                                        4) if pool else None,
            })
            actions = []
        value = acct.mark(m, day)
        if not math.isfinite(value):
            raise BacktestBlocked("unvaluable_holding", {"date": day})
        nav[day] = acct.cash + value
        exposure_daily.append(value / nav[day] if nav[day] else 0.0)
        for i in acct.holdings:
            stale_marks[i] = 0 if math.isfinite(_px(m.close, day, i)) else stale_marks.get(i, 0) + 1
            worst_stale[i] = max(worst_stale.get(i, 0), stale_marks[i])
    if not ledger:
        raise BacktestBlocked("no_rebalance_day_in_window")

    series = pd.Series(nav)
    series.index = pd.to_datetime(series.index)
    bench = m.bench.reindex(days)
    cw = complete_weeks(series, cal)
    weekly = cw["returns"]
    rets = series.pct_change(fill_method=None).dropna()
    years = max(len(rets), 1) / 252
    last = days[-1]
    contrib = dict(acct.flows)
    for i, h in acct.holdings.items():
        contrib[i] = contrib.get(i, 0.0) + h.shares * float(m.last_close.at[last, i] / h.factor)
    ranked_c = sorted(contrib.items(), key=lambda kv: kv[1])
    base_eq = float(series.iloc[0])
    by_l2: dict[str, float] = {}
    for i, v in contrib.items():
        name = get_industry(i, industry)["l2"]
        by_l2[name] = by_l2.get(name, 0.0) + v
    fills = [o for e in ledger for o in e["orders"]]
    total = float(series.iloc[-1] / base_eq - 1)
    bench_ret = float(bench.iloc[-1] / bench.iloc[0] - 1) if bench.notna().all() else None
    turn = [sum(o["filled_shares"] * (o["fill_price"] or 0.0) for o in e["orders"]) / 2 / e["equity"]
            for e in ledger if e["equity"] > 0]
    n_filled = sum(o["filled_shares"] > 0 for o in fills)
    covs = [e["quote_coverage"] for e in ledger if e["quote_coverage"] is not None]
    return {
        "start": days[0], "end": last, "n_rebalances": len(ledger),
        "final_equity": round(float(series.iloc[-1]), 2),
        "total_return": round(total, 4),
        "annualized_return": round(float((series.iloc[-1] / base_eq) ** (1 / years) - 1), 4),
        "benchmark_return": round(bench_ret, 4) if bench_ret is not None else None,
        "net_excess_return": round(total - bench_ret, 4) if bench_ret is not None else None,
        "max_drawdown": round(float((series / series.cummax() - 1).min()), 4),
        "total_fees": round(sum(o["fee"] for o in fills), 2),
        "turnover": {"method": "one_sided_traded_value_over_equity",
                     "avg_per_rebalance": round(float(np.mean(turn)), 4) if turn else None,
                     "annualized": round(float(sum(turn)) / years, 4) if turn else None},
        "cost_stress": {"method": "same_fills_extra_fees", **{
            f"x{k:g}": round(_stressed_return(series, ledger, k), 4) for k in COST_STRESS}},
        "unfilled_rate": round(1 - n_filled / len(fills), 4) if fills else None,
        "quote_coverage": {"avg": round(float(np.mean(covs)), 4), "min": min(covs)} if covs else None,
        "n_orders": len(fills), "n_filled": n_filled,
        "n_review_cancelled": sum(o["review"] == "cancelled" for o in fills),
        "avg_exposure": round(float(np.mean(exposures)), 4),
        "worst_week": {"week_end": str(weekly.idxmin().date()), "return": round(float(weekly.min()), 4)}
        if len(weekly) else None,
        "max_single_l2_weight": round(max(max_l2), 4),
        "avg_holding_corr_20d": round(float(np.mean(corr)), 4) if corr else None,
        "pnl_contribution": {
            "best": [{"instrument": i, "pnl": round(v, 2)} for i, v in reversed(ranked_c[-5:])],
            "worst": [{"instrument": i, "pnl": round(v, 2)} for i, v in ranked_c[:5]],
            "by_l2": {k: round(v, 2) for k, v in sorted(by_l2.items(), key=lambda kv: kv[1])}},
        "exposure_path": {e["date"]: e["target_exposure"] for e in ledger},
        "calendar": cal, "n_weeks": int(len(weekly)), "excluded_weeks": cw["excluded"],
        "paired_window": span_metrics(series, weekly.index, cal),
        "quotes": "timestamped" if quotes is not None else "daily_bar_proxy",
        "holiday_skips": holiday_skips(days, wd),
        "unrebalanced_weeks": sum(not any(o["filled_shares"] for o in e["orders"]) for e in ledger),
        "avg_target_exposure": float(np.mean([e["target_exposure"] for e in ledger])),
        "avg_daily_exposure": float(np.mean(exposure_daily)),
        "volatility": float(rets.std() * math.sqrt(252)) if len(rets) > 1 else None,
        "stale_signal_decisions": skipped_decisions,
        "stale_valuation": {i: n for i, n in worst_stale.items() if n},
        "open_stale": {i: n for i, n in stale_marks.items() if n and i in acct.holdings},
        "fee_scale": fee_scale,
        "ledger": ledger,
        "closing_corporate_actions": actions,
        "nav": series,
    }


def compare_exposure_modes(signal: BacktestSignal, m: Market, *, industry: dict, params: dict[str, Any],
                           cash: float, frozen: float = 0.95, quotes: QuoteSource | None = None,
                           calendar: list[str] | None = None) -> dict[str, Any]:
    kw = dict(industry=industry, params=params, cash=cash, quotes=quotes, calendar=calendar)
    return {"dynamic": replay(signal, m, **kw), "frozen": replay(signal, m, exposure_path=float(frozen), **kw)}


def decision_table(base: BacktestSignal, other: BacktestSignal, m: Market, start: str, end: str,
                   weekday: int) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Each scheduled decision is judged on the full calendar before anything is paired."""
    ok, rows = {}, []
    have = [{str(pd.Timestamp(d).date()) for d in x.pred.index.get_level_values("datetime").unique()}
            for x in (base, other)]
    for k, day in enumerate(m.days[1:], 1):
        if not start < day <= end or date.fromisoformat(day).weekday() != weekday:
            continue
        prev = m.days[k - 1]
        wa, wb = (strict_signal(x, prev, day) or (None if prev in h else "section_missing")
                  for x, h in zip((base, other), have))
        if wa is None and wb is None:
            ok[day] = prev
        rows.append({"date": day, "signal_asof": prev, "cutoff": f"{day} {PLAN_TIME}", "paired": day in ok,
                     "base": wa or "usable", "other": wb or "usable"})
    return ok, rows


def compare_signals(base: BacktestSignal, other: BacktestSignal, m: Market, *, industry: dict,
                    params: dict[str, Any], cash: float, window: tuple[str, str] | None = None,
                    calendar: list[str] | None = None, quotes: QuoteSource | None = None,
                    stress: bool = False, prior: BacktestSignal | None = None,
                    industry_at: Callable[[str], dict] | None = None) -> dict[str, Any]:
    """Separate ranking quality (shared exposure path) from the joint effect of dynamic exposure."""
    def days(s):
        return {str(pd.Timestamp(d).date()) for d in s.pred.index.get_level_values("datetime").unique()}

    # With a frozen window every section is kept; decisions are judged one by one.
    common = sorted(days(base) | days(other) if window is not None else days(base) & days(other))
    if not common:
        raise BacktestBlocked("no_common_signal_dates")

    def clip(s):
        dt = s.pred.index.get_level_values("datetime")
        return s.clip(s.pred[dt.isin(pd.to_datetime(common))])

    a, b = clip(base), clip(other)
    kw: dict[str, Any] = dict(industry=industry, params=params, cash=cash, calendar=calendar, quotes=quotes,
                              industry_at=industry_at)
    table: list[dict[str, Any]] = []
    if window is not None:
        last = min(len(m.days) - 1, int(np.searchsorted(m.days, window[1], side="right")))
        stop = m.days[last]
        decisions, table = decision_table(a, b, m, window[0], stop, params.get("rebalance_weekday", 4))
        if not decisions:
            raise BacktestBlocked("no_paired_decisions", {"decisions": table[:20]})
        kw.update(start=window[0], end=stop, decisions=decisions)
    dyn_a = replay(a, m, **kw)
    dyn_b = replay(b, m, **kw)
    path = dyn_a["exposure_path"]
    fix_a = replay(a, m, exposure_path=path, **kw)
    fix_b = replay(b, m, exposure_path=path, **kw)
    regimes = dyn_a["ledger"]
    out = {"signal_window": [common[0], common[-1]], "decisions": table,
           "frozen_exposure": {"base": fix_a, "other": fix_b, "paired": paired_weeks(fix_a, fix_b, regimes)},
           "dynamic_exposure": {"base": dyn_a, "other": dyn_b, "paired": paired_weeks(dyn_a, dyn_b, regimes)}}
    risk = base_risk_path(base, m, days_before=common[0], industry=industry, params=params, cash=cash, prior=prior)
    if risk is not None:
        scale, info = risk
        one = replay(a, m, exposure_path=scale, **kw)
        two = replay(b, m, exposure_path=scale, **kw)
        out["risk_matched"] = {**info, "base_volatility": one["volatility"], "other_volatility": two["volatility"],
                               "paired": paired_weeks(one, two, regimes)}
    else:
        out["risk_matched"] = {"status": "unavailable", "reason": "insufficient_history_before_window"}
    if stress:
        for mode, extra in (("frozen_exposure", {"exposure_path": path}), ("dynamic_exposure", {})):
            row = {}
            for k in COST_STRESS:
                x, y = (replay(sg, m, fee_scale=k, **kw, **extra)["nav"] for sg in (a, b))
                row[f"x{k:g}"] = float((y.iloc[-1] / y.iloc[0]) - (x.iloc[-1] / x.iloc[0]))
            out[mode]["resimulated_cost_stress"] = row
    return out


def base_risk_path(base: BacktestSignal, m: Market, *, days_before: str, industry: dict, params: dict[str, Any],
                   cash: float, target_vol: float = 0.15, prior: BacktestSignal | None = None
                   ) -> tuple[float, dict[str, Any]] | None:
    """One exposure level sized on history strictly before the compared window."""
    if prior is None:
        return None
    dt = prior.pred.index.get_level_values("datetime")
    hist = prior.clip(prior.pred[dt < pd.Timestamp(days_before)])
    sessions = sorted({str(pd.Timestamp(d).date()) for d in hist.pred.index.get_level_values("datetime").unique()
                       if str(pd.Timestamp(d).date()) in m.days})
    if len(sessions) < 60:
        return None
    stop = m.days[max(0, int(np.searchsorted(m.days, days_before)) - 1)]
    hist = hist.clip(hist.pred[hist.pred.index.get_level_values("datetime") <= pd.Timestamp(sessions[-2])])
    try:
        r = replay(hist, m, industry=industry, params=params, cash=cash, exposure_path=0.95, end=stop)
    except BacktestBlocked:
        return None
    if not r["volatility"]:
        return None
    level = float(min(0.95, 0.95 * target_vol / r["volatility"]))
    return level, {"status": "ok", "exposure": level, "target_volatility": target_vol,
                   "estimated_on": [r["start"], r["end"]], "estimated_volatility": r["volatility"]}


def evidence_identity(cfg: dict[str, Any], params: dict[str, Any], cash: float) -> dict[str, Any]:
    from app.services.production.universe import ExecutionScope

    body = {"protocol": PROTOCOL, "params": params, "initial_cash": cash,
            "fees": {"buy": BUY_FEE_RATE, "sell": SELL_FEE_RATE, "min": MIN_FEE},
            "execution": "daily_bar_proxy", "scope_id": ExecutionScope.from_cfg(cfg).scope_id,
            "benchmark": (cfg.get("market") or {}).get("benchmark")}
    return {**body, "digest": hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]}


def configured(cfg: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], float, float]:
    conf = ((cfg.get("capabilities", {}).get("portfolio") or {}).get("weekly_replay")) or {}
    preset = STRATEGY_PRESETS[conf.get("preset", "top10")]
    params = {k: conf.get(k, preset[k]) for k in ("topk", "n_drop", "max_per_l2", "rebalance_weekday")}
    params["use_inverse_vol"] = bool(conf.get("use_inverse_vol", True))
    return preset, params, float(conf.get("cash", 300_000)), float(conf.get("frozen_exposure", 0.95))


def window_inputs(cfg: dict[str, Any], codes: list[str], start: str, end: str, signal: pd.DataFrame,
                  signal_end: str) -> dict[str, str] | None:
    """Digests of exactly the quotes and scores a replay consumed."""
    from app.services.production.data_audit import read_calendar, read_field_window

    root = Path(cfg["paths"]["provider_uri"])
    cal = read_calendar(root)
    if start not in cal or end not in cal:
        return None
    lo, hi = cal.index(start), cal.index(end)
    q = hashlib.sha256("|".join(cal[lo:hi + 1]).encode())
    for c in [*codes, cfg["market"]["benchmark"]]:
        q.update(c.encode())
        for f in ("close", "open", "factor"):
            q.update(read_field_window(root, c, f, lo, hi).astype("<f4").tobytes())
    dt = signal.index.get_level_values("datetime")
    sc = signal.loc[dt <= pd.Timestamp(signal_end), "score"].astype("float64").sort_index()
    g = hashlib.sha256(pd.util.hash_pandas_object(sc, index=True).to_numpy().tobytes())
    return {"quotes": q.hexdigest()[:20], "signal": g.hexdigest()[:20]}


_INPUT_MEMO: dict[tuple, Any] = {}


def report_problem(cfg: dict[str, Any], rep: dict[str, Any]) -> str | None:
    """Why a stored weekly replay cannot describe the live configuration; None when it can."""
    from app.services.production import ops_state
    from app.services.production.publication import (OFFICIAL, current_release_id, data_version, open_current,
                                                     release_bundle)

    if rep.get("protocol") != PROTOCOL:
        return f"protocol:{rep.get('protocol')}"
    if not rep.get("ok") or rep.get("artifact") != "weekly_replay":
        return f"status:{rep.get('status')}"
    if not rep.get("run_id") or rep.get("research_run_id", rep["run_id"]) != rep["run_id"]:
        return "run_id"
    _, params, cash, fixed = configured(cfg)
    want = evidence_identity(cfg, params, cash)
    got = rep.get("identity") or {}
    if got.get("scope_id") != want["scope_id"]:
        return "scope"
    if got.get("digest") != want["digest"] or rep.get("params") != params or rep.get("fixed_target") != fixed:
        return "params"
    if (rep.get("execution_model") or {}).get("kind") != want["execution"]:
        return "execution_model"
    runs = rep.get("runs") or {}
    if not {"dynamic", "frozen"} <= set(runs) or not all(runs[k].get("start") and runs[k].get("end") for k in runs):
        return "window"
    d = Path(rep.get("report_dir") or "/nonexistent")
    summary = ops_state.read(d / "summary.json")
    if not isinstance(summary, dict) or summary.get("run_id") != rep["run_id"]:
        return "summary_mismatch"
    files = rep.get("files") or {}
    for mode in ("dynamic", "frozen"):
        for f in (f"nav_{mode}.csv", f"ledger_{mode}.json"):
            if not (d / f).is_file() or hashlib.sha256((d / f).read_bytes()).hexdigest() != files.get(f):
                return f"detail_missing:{f}"
    inp = rep.get("inputs") or {}
    rid, ver = current_release_id(cfg), data_version(cfg)
    src = (rep.get("signal") or {}).get("release_id")
    if not src or not rid or not rep.get("data_version") or not ver:
        return "source_unknown"
    if src == rid and rep["data_version"] == ver:
        return None
    rel = open_current(cfg)
    if release_bundle(rel.meta) != inp.get("bundle"):
        return f"release:{src}"
    key = (rid, ver, rep["run_id"])
    if key not in _INPUT_MEMO:
        sig = rel.load(OFFICIAL)
        sig = (sig.to_frame("score") if isinstance(sig, pd.Series) else sig).reorder_levels(
            ["datetime", "instrument"])[["score"]].sort_index()
        _INPUT_MEMO.clear()
        _INPUT_MEMO[key] = window_inputs(cfg, inp.get("codes") or [], inp.get("start"), inp.get("end"), sig,
                                         inp.get("signal_end"))
    now = _INPUT_MEMO[key]
    if not now or now["signal"] != inp.get("signal"):
        return f"release:{src}"
    if now["quotes"] != inp.get("quotes"):
        return f"data_version:{rep['data_version']}"
    return None


def file_quotes(root: Path, used: dict[str, str] | None = None) -> QuoteSource:
    """Sealed intraday quotes recorded as ``<day>/<stage>.json``, keyed by instrument."""
    from app.services.production import intraday_quotes as iq

    seen: dict[tuple[str, str], Quotes] = {}

    def load(day: str, stage: str, insts: list[str]) -> Quotes:
        body = seen.get((day, stage))
        if body is None:
            body, man = iq.load_stage(root, day, stage)
            seen[(day, stage)] = body
            if used is not None:
                used[f"{day}/{stage}"] = man["sha256"]
        lo = iq.window(day, stage)[0]
        out = {i: body[i] for i in insts if i in body}
        for i, q in out.items():
            lacking = [k for k in ("source", "received_at", "stage", "session") if not q.get(k)]
            if lacking:
                raise BacktestBlocked("quote_provenance_missing", {"instrument": i, "fields": lacking})
            try:
                got = _local(q["received_at"])
            except (TypeError, ValueError) as e:
                raise BacktestBlocked("quote_bad_timestamp", {"instrument": i, "ts": str(q["received_at"])}) from e
            if got < lo:
                raise BacktestBlocked("quote_before_window", {"instrument": i, "stage": stage,
                                                              "received_at": q["received_at"]})
            if not q.get("suspended") and q.get("change") is None:
                raise BacktestBlocked("quote_without_change", {"instrument": i})
        return out
    return load


def load_market(codes: list[str], start: str, end: str, bench: str) -> Market:
    from qlib.data import D

    q = D.features(codes, ["$close", "$open", "$factor"], start_time=start, end_time=end, freq="day")
    cal = [str(pd.Timestamp(d).date()) for d in D.calendar(start_time=start, end_time=end)]

    def wide(col):
        w = q[col].unstack("instrument")
        w.index = [str(pd.Timestamp(d).date()) for d in w.index]
        return w.reindex(index=cal, columns=codes).astype(float)

    b = D.features([bench], ["$close"], start_time=start, end_time=end, freq="day")["$close"]
    b.index = [str(pd.Timestamp(d).date()) for d in b.index.get_level_values("datetime")]
    return Market(wide("$close"), wide("$open"), wide("$factor"), b.reindex(cal).astype(float))


def _industry_snapshot(cfg: dict[str, Any]) -> tuple[dict, dict]:
    from app.services.industry_service import _normalize_loaded_payload

    p = Path(cfg["paths"]["state_dir"]) / "industry_map.json"
    if not p.is_file():
        raise BacktestBlocked("industry_map_missing", {"path": str(p)})
    items, meta = _normalize_loaded_payload(json.loads(p.read_text(encoding="utf-8")))
    if not items:
        raise BacktestBlocked("industry_map_empty", {"path": str(p)})
    # Today's names would leak later ST status into past decisions.
    return {k: {kk: vv for kk, vv in v.items() if kk != "name"} for k, v in items.items()}, meta


def run_weekly_replay(cfg: dict[str, Any] | None = None, *, pred: pd.DataFrame | None = None,
                      name: str = "weekly_replay") -> dict[str, Any]:
    from datetime import datetime

    from app.services.production.backtest_contract import load_backtest_signal
    from app.services.production.common import dump_json, ensure_qlib, report_subdir, state_path
    from app.services.production.config import load_pipeline_config
    import os

    from app.services.production.publication import data_version
    from app.services.production.time_contract import exchange_calendar, provider_calendar
    from app.services.production.universe import ExecutionScope, filter_pred_tradeable

    cfg = cfg or load_pipeline_config()
    ensure_qlib(cfg)
    preset, params, cash, fixed = configured(cfg)
    signal = load_backtest_signal(cfg, pred)
    raw_signal = signal.pred
    scope = ExecutionScope.from_cfg(cfg)
    scoped = scope.verified and not scope.unknown_on(str(signal.pred.index.get_level_values("datetime").max().date()))
    signal.pred = scope.restrict(signal.pred) if scoped else filter_pred_tradeable(signal.pred, cfg)
    out_dir = report_subdir(cfg, name)
    cal = provider_calendar(cfg["paths"]["provider_uri"])
    dts = signal.pred.index.get_level_values("datetime")
    s0, s1 = str(pd.Timestamp(dts.min()).date()), str(pd.Timestamp(dts.max()).date())
    result: dict[str, Any] = {
        "ok": False, "protocol": PROTOCOL, "preset": preset["id"], "params": params, "initial_cash": cash,
        "signal": signal.provenance(s0, s1, cal), "report_dir": str(out_dir),
        "run_id": (cfg.get("research_run") or {}).get("run_id") or os.environ.get("QLIB_JOB_RUN_ID")
        or datetime.now().strftime("%Y%m%dT%H%M%S"),
        "artifact": "weekly_replay",
        "identity": evidence_identity(cfg, params, cash), "data_version": data_version(cfg),
        "scope": scope.describe(), "evidence_mode": "research_proxy", "fixed_target": fixed,
        "execution_model": {
            "kind": "daily_bar_proxy",
            "plan": "14:45 intent priced at the rebalance day's open",
            "review_and_fill": "14:50 review and fill use the rebalance day's close",
            "fees": {"buy": BUY_FEE_RATE, "sell": SELL_FEE_RATE, "min": MIN_FEE},
            "limitations": ["no timestamped historical intraday quotes", "no point-in-time ST status; ST filter off",
                            "industry from the current snapshot", "dividends reinvested through $factor",
                            "holidays on the rebalance weekday skip that week", "not sufficient alone for promotion"],
        },
    }
    try:
        if scope.verified and not scoped:
            raise BacktestBlocked("membership_expired", scope.describe())
        industry, meta = _industry_snapshot(cfg)
        result["industry_snapshot"] = {k: meta.get(k) for k in ("source", "updated_at", "count")}
        i0 = max(0, int(np.searchsorted(cal, s0)) - 90)
        i1 = min(len(cal) - 1, int(np.searchsorted(cal, s1)) + 1)
        codes = sorted({str(x) for x in signal.pred.index.get_level_values("instrument")})
        m = load_market(codes, cal[i0], cal[i1], cfg["market"]["benchmark"])
        if signal.release_id:
            from app.services.production.publication import open_release, release_bundle

            result["inputs"] = {"codes": codes, "start": cal[i0], "end": cal[i1], "signal_end": s1,
                                "bundle": release_bundle(open_release(cfg, signal.release_id).meta),
                                **(window_inputs(cfg, codes, cal[i0], cal[i1], raw_signal, s1) or {})}
        ahead = [d for d in exchange_calendar(cfg)[0] if d > cal[-1]]
        runs = compare_exposure_modes(signal, m, industry=industry, params=params, cash=cash,
                                      frozen=result["fixed_target"], calendar=[*cal, *ahead])
        result["dynamic_minus_frozen"] = paired_weeks(runs["frozen"], runs["dynamic"], runs["dynamic"]["ledger"])
        files = {}
        for mode, r in runs.items():
            r["calendar_range"] = [r["calendar"][0], r.pop("calendar")[-1]]
            r.pop("nav").to_csv(out_dir / f"nav_{mode}.csv")
            dump_json(out_dir / f"ledger_{mode}.json", r.pop("ledger"))
            for f in (f"nav_{mode}.csv", f"ledger_{mode}.json"):
                files[f] = hashlib.sha256((out_dir / f).read_bytes()).hexdigest()
        result["files"] = files
        result.update({"ok": True, "status": "ok", "runs": runs})
    except BacktestBlocked as e:
        result.update({"status": "blocked", "blocked_reason": e.reason, "blocked_detail": e.detail})
    result["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    dump_json(out_dir / "summary.json", result)
    dump_json(state_path(cfg, f"last_{name}.json"), result)
    return result
