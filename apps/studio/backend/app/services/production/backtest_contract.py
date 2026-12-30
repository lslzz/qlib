"""Point-in-time backtest inputs and execution disclosure on top of qlib's engine.

qlib's Exchange/Account/SimulatorExecutor stay unchanged; this module only
decides which rows a strategy may see and extends the official strategy hooks.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qlib.backtest.decision import OrderDir
from qlib.contrib.strategy.cost_control import SoftTopkStrategy
from qlib.contrib.strategy.order_generator import OrderGenWInteract
from qlib.contrib.strategy.signal_strategy import EnhancedIndexingStrategy

from app.services.production.time_contract import provider_calendar
from app.services.production.universe import filter_pred_tradeable, is_tradeable

PROTOCOL = "point_in_time_v2"
DECISION_TIME = "14:45:00"
STALE_UNRESOLVED_SESSIONS = 20


class BacktestBlocked(RuntimeError):
    """The strategy cannot be evaluated honestly on these inputs."""

    def __init__(self, reason: str, detail: dict[str, Any] | None = None):
        super().__init__(reason)
        self.reason = reason
        self.detail = detail or {}


def _day(x: Any) -> str:
    return str(pd.Timestamp(x).date())


@dataclass
class BacktestSignal:
    pred: pd.DataFrame
    release_id: str | None
    published_at: dict[str, str] = field(default_factory=dict)  # forward-recorded dates only
    sources: dict[str, dict[str, Any]] = field(default_factory=dict)  # owner and usability per date
    strict: bool = False

    def clip(self, pred: pd.DataFrame) -> "BacktestSignal":
        return BacktestSignal(pred, self.release_id, self.published_at, self.sources, self.strict)

    def usable_at(self, d: str, cutoff: str) -> str | None:
        """Why ``d``'s section cannot drive a decision at ``cutoff``; None when it can."""
        src = self.sources.get(d)
        if src is None:
            return "no_provenance"
        if src.get("problem"):
            return src["problem"]
        at = src.get("available_at")
        if not at:
            return "timestamp_missing"
        return "late" if at > cutoff else None

    def drop_late(self, calendar: list[str]) -> list[str]:
        """Remove forward sections that became usable only after their first decision cutoff."""
        nxt = dict(zip(calendar[:-1], calendar[1:]))
        late = [d for d, src in self.sources.items() if d in nxt and src.get("available_at")
                and src["available_at"] > f"{nxt[d]} {DECISION_TIME}"]
        if late:
            dt = self.pred.index.get_level_values("datetime")
            self.pred = self.pred[~dt.isin(pd.DatetimeIndex(late))]
        return sorted(late)

    def provenance(self, start: str, end: str, calendar: list[str]) -> dict[str, Any]:
        days = sorted({_day(d) for d in self.pred.index.get_level_values("datetime").unique()})
        days = [d for d in days if start <= d <= end]
        nxt = dict(zip(calendar[:-1], calendar[1:]))
        forward, late = 0, 0
        for d in days:
            ts = self.published_at.get(d)
            if ts is None:
                continue
            trade_day = nxt.get(d)
            at = (self.sources.get(d) or {}).get("available_at") or ts
            if trade_day is not None and at > f"{trade_day} {DECISION_TIME}":
                late += 1
            else:
                forward += 1
        replay = len(days) - forward - late
        if days and forward == len(days):
            kind = "forward_ledger"
        elif forward:
            kind = "mixed_forward_and_replay"
        else:
            kind = "research_replay"
        return {"kind": kind, "release_id": self.release_id, "n_dates": len(days), "forward_dates": forward,
                "replay_dates": replay, "published_after_trade_dates": late}


def load_backtest_signal(cfg: dict[str, Any], pred: pd.DataFrame | pd.Series | None = None) -> BacktestSignal:
    """Pin one release (or an explicit research frame) for the whole backtest."""
    from app.services.production.publication import OFFICIAL, official_days, open_current

    published: dict[str, str] = {}
    sources: dict[str, dict[str, Any]] = {}
    rid = None
    if pred is None:
        rel = open_current(cfg)
        if rel is not None:
            rid = rel.release_id
            pred = rel.load(OFFICIAL)
            ledger = rel.ledger()
            # Owners with more than one day are genesis or backfill; inspect the last day per owner.
            lasts = {o: d for d, o in sorted(ledger.items())}
            checked = official_days(cfg, rel, sorted(lasts.values()), official=pred)
            for d, o in ledger.items():
                row = dict(checked[lasts[o]])
                if d != lasts[o]:
                    row.update(session=d, digest=None, problem=row.get("problem") or "backfilled")
                row.pop("weights", None)
                row["available_at"] = max(row.get("published_at") or "", row.get("effective_from") or "") or None
                sources[d] = row
                if not row.get("problem"):
                    published[d] = row["available_at"]
        else:
            path = Path(cfg["paths"]["signal_dir"]) / "pred_latest.pkl"
            if not path.exists():
                raise FileNotFoundError(f"missing production signal: {path}")
            with path.open("rb") as f:
                pred = pickle.load(f)
    if isinstance(pred, pd.Series):
        pred = pred.to_frame(name="score")
    if not isinstance(pred.index, pd.MultiIndex) or set(pred.index.names) != {"datetime", "instrument"}:
        raise BacktestBlocked("signal_needs_datetime_instrument_index")
    pred = pred.reorder_levels(["datetime", "instrument"])[["score"]].sort_index()
    if pred.index.duplicated().any():
        raise BacktestBlocked("signal_has_duplicate_keys")
    return BacktestSignal(pred, rid, published, sources)


def tradable_calendar(cfg: dict[str, Any]) -> tuple[list[str], str]:
    """Provider sessions and the last day qlib can execute (it needs one later calendar entry)."""
    from qlib.data import D

    cal = provider_calendar(cfg["paths"]["provider_uri"])
    future = [_day(d) for d in D.calendar(future=True)]
    last = cal[-1] if future and future[-1] > cal[-1] else cal[-2]
    return cal, last


def exec_window(cfg: dict[str, Any], pred: pd.DataFrame, *, days: int) -> dict[str, Any]:
    """days<=0 spans the whole signal; the end never passes the executable calendar."""
    cal, last_exec = tradable_calendar(cfg)
    dates = sorted({_day(d) for d in pred.index.get_level_values("datetime").unique()})
    if not dates:
        raise BacktestBlocked("empty_signal")
    if dates[-1] > cal[-1]:
        raise BacktestBlocked("signal_after_calendar_end", {"signal_end": dates[-1], "calendar_end": cal[-1]})
    req_start = dates[0] if days <= 0 else dates[max(0, len(dates) - days)]
    req_end = dates[-1]
    end = min(req_end, last_exec)
    sessions = [d for d in cal if req_start <= d <= end]
    if len(sessions) < 2:
        raise BacktestBlocked("window_too_short", {"start": req_start, "end": end})
    i0 = cal.index(sessions[0])
    if i0 == 0:
        raise BacktestBlocked("window_starts_at_first_calendar_day")
    return {"requested": [req_start, req_end], "start": sessions[0], "end": sessions[-1],
            "prev": cal[i0 - 1], "sessions": sessions, "calendar": cal,
            "end_clamped": sessions[-1] != req_end}


def load_quotes(codes: list[str], start: str, end: str, fields: tuple[str, ...] = ("$close",)) -> pd.DataFrame:
    from qlib.data import D

    q = D.features(codes, list(fields), start_time=start, end_time=end, freq="day")
    return q.reorder_levels(["datetime", "instrument"]).sort_index()


def point_in_time_pred(cfg: dict[str, Any], pred: pd.DataFrame, window: dict[str, Any],
                       close: pd.Series) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Keep rows that were eligible on their own signal date; later suspensions do not matter."""
    dt = pred.index.get_level_values("datetime")
    lo, hi = pd.Timestamp(window["prev"]), pd.Timestamp(window["end"])
    span = pred[(dt >= lo) & (dt <= hi)]
    from app.services.production.universe import ExecutionScope

    scope = ExecutionScope.from_cfg(cfg)
    if scope.verified and scope.unknown_on(window["end"]):
        raise BacktestBlocked("membership_expired", scope.describe())
    known = scope.verified
    uni = scope.restrict(span) if known else filter_pred_tradeable(span, cfg)
    score = pd.to_numeric(uni["score"], errors="coerce")
    finite = np.isfinite(score.to_numpy(dtype=float))
    px = close.reindex(uni.index).to_numpy(dtype=float)
    priced = np.isfinite(px) & (px > 0)
    out = uni.loc[finite & priced, ["score"]].astype(float)
    if out.empty:
        raise BacktestBlocked("no_eligible_signal_rows")
    return out, {"scope_id": scope.scope_id, "membership": "verified" if known else "observed_cross_section",
                 "rows_in_window": int(len(span)), "rows_outside_universe": int(len(span) - len(uni)),
                 "rows_nonfinite_score": int((~finite).sum()),
                 "rows_unpriced_on_signal_date": int((finite & ~priced).sum()),
                 "rows_used": int(len(out)),
                 "n_instruments": int(out.index.get_level_values("instrument").nunique())}


def build_exchange(codes: list[str], window: dict[str, Any], kwargs: dict[str, Any]):
    from qlib.backtest import get_exchange

    return get_exchange(start_time=window["prev"], end_time=window["end"], codes=sorted(set(codes)), **kwargs)


def exchange_disclosure(ex: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    lots = (not ex.trade_w_adj_price) and ex.trade_unit is not None
    missing_change = int(ex.quote_df["$change"].isna()[ex.quote_df["$close"].notna()].sum()) \
        if "$change" in ex.quote_df else None
    return {
        **kwargs,
        "cost_model": "open_cost/close_cost with min_cost per order; deducted once by the account",
        "impact_cost": float(ex.impact_cost),
        "capacity_limit": "none" if ex.volume_threshold is None else str(ex.volume_threshold),
        "trade_unit": ex.trade_unit,
        "lot_rounding": lots,
        "price_basis": "raw via $factor" if lots else "adjusted price (missing $factor disables lot rounding)",
        "limit_rule": "uniform symmetric threshold; no point-in-time ST or board-specific limits",
        "quoted_rows_without_change": missing_change,
        "insufficient_cash": "qlib Exchange clips the order amount",
        "decision_lag": "orders on day T use the signal of T-1 and fill at T close",
    }


def excess_series(report: pd.DataFrame) -> dict[str, pd.Series]:
    """report['return'] excludes cost, so net = return - cost exactly once."""
    gross = report["return"] - report["bench"]
    return {"gross": gross, "cost": report["cost"], "net": gross - report["cost"]}


def valuation_audit(report: pd.DataFrame, positions: dict, close: pd.Series) -> dict[str, Any]:
    if report is None or report.empty:
        raise BacktestBlocked("empty_report")
    for col in ("account", "return", "cost"):
        if not np.isfinite(report[col].to_numpy(dtype=float)).all():
            raise BacktestBlocked(f"nonfinite_{col}")
    if (report["cash"] < -1e-6).any():
        raise BacktestBlocked("negative_cash", {"min_cash": float(report["cash"].min())})
    days = sorted(positions or {})
    streaks: dict[str, int] = {}
    stale_events = 0
    max_stale_weight = 0.0
    stale_names: set[str] = set()
    for d in days:
        pos = positions[d]
        held = pos.get_stock_list()
        nxt: dict[str, int] = {}
        weight = 0.0
        for c in held:
            px = close.get((pd.Timestamp(d), c), np.nan)
            if pd.isna(px):
                nxt[c] = streaks.get(c, 0) + 1
                stale_events += 1
                stale_names.add(c)
                weight += float(pos.position[c].get("weight") or 0.0)
            if not np.isfinite(pos.get_stock_price(c)):
                raise BacktestBlocked("nonfinite_position_price", {"instrument": c, "date": _day(d)})
        streaks = nxt
        max_stale_weight = max(max_stale_weight, weight)
    last = positions[days[-1]] if days else None
    open_stale = [{"instrument": c, "stale_sessions": n,
                   "weight": round(float(last.position[c].get("weight") or 0.0), 6)}
                  for c, n in sorted(streaks.items(), key=lambda kv: -kv[1])]
    unresolved = [s for s in open_stale if s["stale_sessions"] >= STALE_UNRESOLVED_SESSIONS]
    return {
        "status": "incomplete" if unresolved else ("stale_holdings" if open_stale else "complete"),
        "assumption": "suspended holdings keep their last valid close; no liquidation is simulated",
        "stale_holding_days": stale_events,
        "n_stale_instruments": len(stale_names),
        "max_stale_weight": round(max_stale_weight, 6),
        "open_stale": open_stale,
        "unresolved_after_sessions": STALE_UNRESOLVED_SESSIONS,
    }


class _LastPriceView:
    """Exchange view that values suspended holdings at their last recorded price."""

    def __init__(self, exchange: Any, current: Any):
        self._ex = exchange
        self._cur = current

    def __getattr__(self, name: str) -> Any:
        return getattr(self._ex, name)

    def calculate_amount_position_value(self, amount_dict, start_time, end_time, only_tradable=False,
                                        direction=OrderDir.SELL):
        if only_tradable:
            return self._ex.calculate_amount_position_value(amount_dict, start_time, end_time, True, direction)
        value = 0.0
        for code, amount in amount_dict.items():
            if self._ex.check_stock_suspended(code, start_time, end_time):
                price = self._cur.get_stock_price(code)
            else:
                price = self._ex.get_deal_price(code, start_time, end_time, direction=direction)
            if price is None or not np.isfinite(price):
                raise BacktestBlocked("unpriced_holding", {"instrument": code, "date": _day(start_time)})
            value += price * amount
        return value


class CausalOrderGen(OrderGenWInteract):
    def generate_order_list_from_target_weight_position(self, current, trade_exchange, target_weight_position,
                                                        *args, **kwargs):
        if target_weight_position:
            bad = [k for k, v in target_weight_position.items() if not np.isfinite(v)]
            if bad:
                raise BacktestBlocked("nonfinite_target_weight", {"instruments": bad[:10]})
        return super().generate_order_list_from_target_weight_position(
            current, _LastPriceView(trade_exchange, current), target_weight_position, *args, **kwargs)


class CausalSoftTopk(SoftTopkStrategy):
    def __init__(self, **kwargs):
        kwargs.setdefault("order_generator_cls_or_obj", CausalOrderGen)
        super().__init__(**kwargs)


RISK_FILES = ("factor_exp.pkl", "factor_cov.pkl", "specific_risk.pkl")


def risk_day_problem(day_root: Path) -> str | None:
    for name in RISK_FILES:
        if not (day_root / name).is_file():
            return f"missing:{name}"
    try:
        f, c, s = (pd.read_pickle(day_root / n) for n in RISK_FILES)
    except Exception as e:
        return f"unreadable:{type(e).__name__}"
    if not isinstance(f, pd.DataFrame) or f.empty or f.index.has_duplicates:
        return "bad_factor_exp"
    if tuple(c.shape) != (f.shape[1], f.shape[1]):
        return "factor_cov_shape"
    if not f.index.equals(s.index):
        return "specific_risk_index_mismatch"
    for name, obj in zip(RISK_FILES, (f, c, s)):
        if not np.isfinite(np.asarray(obj, dtype=float)).all():
            return f"nonfinite:{name}"
    return None


def required_risk_days(window: dict[str, Any]) -> list[str]:
    """Each decision on T reads the risk model of T-1."""
    cal = window["calendar"]
    i0, i1 = cal.index(window["start"]), cal.index(window["end"])
    return cal[i0 - 1:i1]


def check_risk_coverage(root: Path, window: dict[str, Any], scope: Any = None) -> tuple[dict[str, Any], set[str]]:
    need = required_risk_days(window)
    problems: dict[str, str] = {}
    universe: set[str] = set()
    for d in need:
        dr = root / pd.Timestamp(d).strftime("%Y%m%d")
        p = risk_day_problem(dr)
        if p is None and scope is not None and scope.verified:
            members = scope.members(d, tradeable_only=False)
            have = {str(x) for x in pd.read_pickle(dr / "factor_exp.pkl").index}
            if not members:
                p = "membership_empty"
            elif members - have:
                p = f"members_uncovered:{len(members - have)}"
        if p:
            problems[d] = p
        else:
            universe |= {str(x) for x in pd.read_pickle(dr / "factor_exp.pkl").index}
    info = {"required": len(need), "covered": len(need) - len(problems),
            "first_required": need[0], "last_required": need[-1]}
    if problems:
        info["n_missing"] = len(problems)
        info["missing"] = dict(list(problems.items())[:20])
        raise BacktestBlocked("risk_data_incomplete", info)
    return info, universe


def check_benchmark_weights(cfg: dict[str, Any], market: str, window: dict[str, Any], *,
                            tolerance: float = 0.01) -> dict[str, Any]:
    """Optimizer benchmark weights for every decision's previous session."""
    from app.services.production.universe import ExecutionScope

    scope = ExecutionScope.from_cfg(cfg, pool=market, tradeable_only=False)
    need = required_risk_days(window)
    field_name = f"{market}_weight"
    feats = Path(cfg["paths"]["provider_uri"]) / "features"
    if not scope.verified:
        raise BacktestBlocked("benchmark_membership_unknown", {"market": market, "reason": scope.reason})
    files = {f.parent.name.upper() for f in feats.glob(f"*/{field_name}.day.bin")}
    if not files:
        raise BacktestBlocked("benchmark_weights_missing", {"field": field_name, "required_days": len(need)})
    codes = sorted(set().union(*(scope.members(d) for d in need)))
    w = load_quotes(codes, need[0], need[-1], (f"${field_name}",))[f"${field_name}"]
    wide = w.unstack("instrument").reindex(index=pd.DatetimeIndex(need), columns=codes)
    problems: dict[str, str] = {}
    excluded: list[float] = []
    for d, row in zip(need, wide.to_numpy(dtype=float)):
        members = scope.members(d)
        inside = np.array([c in members for c in codes])
        v = row[inside]
        if not len(v) or not np.isfinite(v).all():
            problems[d] = f"weights_missing:{int((~np.isfinite(v)).sum()) if len(v) else 0}/{len(v)}"
        elif (v < 0).any():
            problems[d] = "negative_weight"
        elif np.nan_to_num(row[~inside]).sum() > 1e-9:
            problems[d] = "weight_outside_members"
        elif abs(v.sum() - 1.0) > tolerance:
            problems[d] = f"weight_sum:{v.sum():.4f}"
        else:
            excluded.append(float(sum(x for c, x in zip(np.array(codes)[inside], v) if not is_tradeable(c, cfg))))
    info = {"field": field_name, "unit": "fraction", "tolerance": tolerance, "required": len(need),
            "covered": len(need) - len(problems), "membership_digest": scope.membership_digest,
            "files": len(files), "availability": "previous_session_close"}
    if problems:
        raise BacktestBlocked("benchmark_weights_invalid", {**info, "n_bad": len(problems),
                                                            "bad": dict(list(problems.items())[:20])})
    src = (cfg.get("market") or {}).get("benchmark_weight_source") or {}
    if not (src.get("name") and src.get("unit") == "fraction"):
        raise BacktestBlocked("benchmark_weight_source_unknown", {**info, "source": src})
    return {**info, "source": src, "excluded_weight_max": max(excluded, default=0.0), "renormalized": False}


class CausalEnhancedIndexing(EnhancedIndexingStrategy):
    """Refuse missing risk days and keep names outside the tradeable universe at zero."""

    def __init__(self, *, universe_cfg: dict[str, Any], **kwargs):
        super().__init__(**kwargs)
        self._universe_cfg = universe_cfg

    def get_risk_data(self, date):
        out = super().get_risk_data(date)
        if out is None:
            raise BacktestBlocked("risk_data_incomplete", {"date": _day(date)})
        f, c, s, universe, blacklist = out
        excluded = [u for u in universe if not is_tradeable(u, self._universe_cfg)]
        return f, c, s, universe, set(blacklist) | set(excluded)
