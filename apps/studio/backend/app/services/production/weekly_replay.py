"""Causal replay of the weekly rebalance desk.

Each rebalance day runs the desk's own ``build_rebalance_plan`` on the signal
that was available at 14:45, re-checks those orders at 14:50 and fills them
against one continuously rolled account.
"""

from __future__ import annotations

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
    build_rebalance_plan,
    classify_regime_exposure,
    plan_quote_pool,
    rank_cross_section,
)

PLAN_TIME = "14:45:00"
REVIEW_TIME = "14:50:00"
PROTOCOL = "weekly_desk_replay_v2"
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

    def apply_corporate_actions(self, m: Market, day: str) -> None:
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
                h.avg_cost = cost / h.shares if h.shares else h.avg_cost
                h.factor = float(f)
                if h.shares == 0:
                    del self.holdings[i]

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


def check_quote_time(quotes: Quotes, cutoff: str) -> Quotes:
    """Timestamped quotes must be observed no later than the stage that uses them."""
    for i, q in quotes.items():
        ts = q.get("ts")
        if ts is None:
            raise BacktestBlocked("quote_without_timestamp", {"instrument": i})
        if str(ts) > cutoff:
            raise BacktestBlocked("quote_after_cutoff", {"instrument": i, "ts": ts, "cutoff": cutoff})
    return quotes


def signal_date_at(signal: BacktestSignal, dates: list[str], day: str, cutoff: str = PLAN_TIME) -> str | None:
    """Latest signal date that had been published by ``day cutoff``."""
    limit = f"{day} {cutoff}"
    for d in reversed(dates):
        if d >= day:
            continue
        ts = signal.published_at.get(d)
        if ts is not None and ts > limit:
            continue
        return d
    return None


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
    if not q or not (float(q.get("close") or 0) > 0):
        return "suspended_or_no_quote"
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


def execute(acct: Account, orders: list[dict[str, Any]], quotes: Quotes, m: Market, day: str) -> None:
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
            amt = shares * px
            fee = max(MIN_FEE, amt * SELL_FEE_RATE)
            acct.cash += amt - fee
            acct.flows[i] = acct.flows.get(i, 0.0) + amt - fee
            h.shares -= shares
            if h.shares == 0:
                del acct.holdings[i]
        else:
            shares = affordable_shares(px, acct.cash, shares)
            if shares < 100:
                o["fill_reason"] = "insufficient_cash"
                continue
            if shares < o["planned_shares"]:
                o["fill_reason"] = "clipped_by_cash"
            amt = shares * px
            fee = max(MIN_FEE, amt * BUY_FEE_RATE)
            acct.cash -= amt + fee
            acct.flows[i] = acct.flows.get(i, 0.0) - amt - fee
            h = acct.holdings.get(i)
            if h:
                h.avg_cost = (h.avg_cost * h.shares + amt) / (h.shares + shares)
                h.shares += shares
            else:
                acct.holdings[i] = Holding(shares, float(m.f.at[day, i]), px, day)
        o.update(filled_shares=shares, fill_price=round(px, 4), fee=round(fee, 2))


def _stressed_return(nav: pd.Series, ledger: list[dict[str, Any]], k: float) -> float:
    """Total return had every fill cost ``k`` times its fee, holding the trades fixed."""
    fees = sum(o["fee"] for e in ledger for o in e["orders"])
    return float((nav.iloc[-1] - (k - 1) * fees) / nav.iloc[0] - 1)


def weekly_returns(nav: pd.Series) -> pd.Series:
    return nav.resample("W-FRI").last().dropna().pct_change().dropna()


def block_interval(diff: pd.Series, *, block: int = 4, draws: int = 2000, seed: int = 0) -> dict[str, Any]:
    """95% interval of the mean weekly difference from resampled runs of consecutive weeks."""
    x = diff.to_numpy(dtype=float)
    out = {"method": "moving_block_bootstrap", "block_weeks": block, "n_weeks": int(len(x)), "low": None,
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
    a, b = weekly_returns(base["nav"]), weekly_returns(other["nav"])
    diff = (b - a).dropna()
    marks = [(pd.Timestamp(e["date"]), e["regime"]) for e in regimes]
    rows = []
    for end, d in diff.items():
        prior = [r for t, r in marks if t <= end - pd.Timedelta(days=7)]
        regime = prior[-1] if prior else "cash"
        rows.append({"week_end": str(end.date()), "base": round(float(a[end]), 5), "other": round(float(b[end]), 5),
                     "diff": round(float(d), 5), "regime": regime})
    groups: dict[str, list[float]] = {}
    for r in rows:
        groups.setdefault(r["regime"], []).append(r["diff"])
    return {"weeks": rows, "interval_95": block_interval(diff),
            "by_regime": {k: {"n_weeks": len(v), "mean_diff": round(float(np.mean(v)), 5)} for k, v in groups.items()},
            "cost_stress_gain": {f"x{k:g}": round(_stressed_return(other["nav"], other["ledger"], k)
                                                  - _stressed_return(base["nav"], base["ledger"], k), 4)
                                 for k in COST_STRESS}}


QuoteSource = Callable[[str, str, list[str]], Quotes]


def replay(signal: BacktestSignal, m: Market, *, industry: dict, params: dict[str, Any], cash: float,
           exposure_path: dict[str, float] | float | None = None, quotes: QuoteSource | None = None,
           start: str | None = None, initial: dict[str, Holding] | None = None) -> dict[str, Any]:
    from app.services.industry_service import get_industry

    score = signal.pred["score"].unstack("instrument")
    score.index = [str(pd.Timestamp(d).date()) for d in score.index]
    dates = sorted(d for d in score.index if d in set(m.days))
    if not dates:
        raise BacktestBlocked("empty_signal")
    start = start or dates[0]
    days = [d for d in m.days if start <= d]
    end_signal = dates[-1]
    k_end = min(len(m.days) - 1, m.days.index(end_signal) + 1)
    days = [d for d in days if d <= m.days[k_end]]
    acct = Account(cash, dict(initial or {}))
    for i, h in acct.holdings.items():
        acct.flows[i] = -h.shares * h.avg_cost
    wd = params.get("rebalance_weekday", 4)

    def stage_quotes(day: str, stage: str, insts: list[str]) -> Quotes:
        if quotes is None:
            return proxy_quotes(m, day, insts, field_name="open" if stage == "plan" else "close")
        cutoff = f"{day} {PLAN_TIME if stage == 'plan' else REVIEW_TIME}"
        return check_quote_time(quotes(day, stage, insts), cutoff)

    nav: dict[str, float] = {}
    ledger: list[dict[str, Any]] = []
    exposures: list[float] = []
    max_l2: list[float] = []
    corr: list[float] = []
    for day in days:
        acct.apply_corporate_actions(m, day)
        asof = signal_date_at(signal, dates, day) if date.fromisoformat(day).weekday() == wd else None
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
            plan = plan_decision(m, acct, s, asof=asof, day=day, quotes=pq,
                                 exposure=exposure, industry=industry, params=params, ranked=ranked)
            involved = sorted({o["instrument"] for o in plan["sells"] + plan["buys"]})
            rq = stage_quotes(day, "review", involved) if involved else {}
            orders = review_plan(plan, rq)
            execute(acct, orders, rq, m, day)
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
                "date": day, "signal_asof": asof, "plan_at": f"{day} {PLAN_TIME}", "review_at": f"{day} {REVIEW_TIME}",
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
        nav[day] = acct.cash + acct.mark(m, day)
    if not ledger:
        raise BacktestBlocked("no_rebalance_day_in_window")

    series = pd.Series(nav)
    series.index = pd.to_datetime(series.index)
    bench = m.bench.reindex(days)
    weekly = series.resample("W-FRI").last().dropna().pct_change().dropna()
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
        "ledger": ledger,
        "nav": series,
    }


def compare_exposure_modes(signal: BacktestSignal, m: Market, *, industry: dict, params: dict[str, Any],
                           cash: float, frozen: float = 0.95, quotes: QuoteSource | None = None) -> dict[str, Any]:
    kw = dict(industry=industry, params=params, cash=cash, quotes=quotes)
    return {"dynamic": replay(signal, m, **kw), "frozen": replay(signal, m, exposure_path=float(frozen), **kw)}


def compare_signals(base: BacktestSignal, other: BacktestSignal, m: Market, *, industry: dict,
                    params: dict[str, Any], cash: float) -> dict[str, Any]:
    """Separate ranking quality (shared exposure path) from the joint effect of dynamic exposure."""
    def days(s):
        return {str(pd.Timestamp(d).date()) for d in s.pred.index.get_level_values("datetime").unique()}

    common = sorted(days(base) & days(other))
    if not common:
        raise BacktestBlocked("no_common_signal_dates")

    def clip(s):
        dt = s.pred.index.get_level_values("datetime")
        return BacktestSignal(s.pred[dt.isin(pd.to_datetime(common))], s.release_id, s.published_at)

    a, b = clip(base), clip(other)
    kw = dict(industry=industry, params=params, cash=cash)
    dyn_a = replay(a, m, **kw)
    dyn_b = replay(b, m, **kw)
    path = dyn_a["exposure_path"]
    fix_a = replay(a, m, exposure_path=path, **kw)
    fix_b = replay(b, m, exposure_path=path, **kw)
    regimes = dyn_a["ledger"]
    return {"signal_window": [common[0], common[-1]],
            "frozen_exposure": {"base": fix_a, "other": fix_b, "paired": paired_weeks(fix_a, fix_b, regimes)},
            "dynamic_exposure": {"base": dyn_a, "other": dyn_b, "paired": paired_weeks(dyn_a, dyn_b, regimes)}}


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
    from app.services.production.time_contract import provider_calendar
    from app.services.production.universe import filter_pred_tradeable

    cfg = cfg or load_pipeline_config()
    ensure_qlib(cfg)
    conf = ((cfg.get("capabilities", {}).get("portfolio") or {}).get("weekly_replay")) or {}
    preset = STRATEGY_PRESETS[conf.get("preset", "top10")]
    params = {k: conf.get(k, preset[k]) for k in ("topk", "n_drop", "max_per_l2", "rebalance_weekday")}
    params["use_inverse_vol"] = bool(conf.get("use_inverse_vol", True))
    cash = float(conf.get("cash", 300_000))
    signal = load_backtest_signal(cfg, pred)
    signal.pred = filter_pred_tradeable(signal.pred, cfg)
    out_dir = report_subdir(cfg, name)
    cal = provider_calendar(cfg["paths"]["provider_uri"])
    dts = signal.pred.index.get_level_values("datetime")
    s0, s1 = str(pd.Timestamp(dts.min()).date()), str(pd.Timestamp(dts.max()).date())
    result: dict[str, Any] = {
        "ok": False, "protocol": PROTOCOL, "preset": preset["id"], "params": params, "initial_cash": cash,
        "signal": signal.provenance(s0, s1, cal), "report_dir": str(out_dir),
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
        industry, meta = _industry_snapshot(cfg)
        result["industry_snapshot"] = {k: meta.get(k) for k in ("source", "updated_at", "count")}
        i0 = max(0, int(np.searchsorted(cal, s0)) - 90)
        i1 = min(len(cal) - 1, int(np.searchsorted(cal, s1)) + 1)
        codes = sorted({str(x) for x in signal.pred.index.get_level_values("instrument")})
        m = load_market(codes, cal[i0], cal[i1], cfg["market"]["benchmark"])
        runs = compare_exposure_modes(signal, m, industry=industry, params=params, cash=cash,
                                      frozen=float(conf.get("frozen_exposure", 0.95)))
        result["dynamic_minus_frozen"] = paired_weeks(runs["frozen"], runs["dynamic"], runs["dynamic"]["ledger"])
        for mode, r in runs.items():
            r.pop("nav").to_csv(out_dir / f"nav_{mode}.csv")
            dump_json(out_dir / f"ledger_{mode}.json", r.pop("ledger"))
        result.update({"ok": True, "status": "ok", "runs": runs})
    except BacktestBlocked as e:
        result.update({"status": "blocked", "blocked_reason": e.reason, "blocked_detail": e.detail})
    result["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    dump_json(out_dir / "summary.json", result)
    dump_json(state_path(cfg, f"last_{name}.json"), result)
    return result
