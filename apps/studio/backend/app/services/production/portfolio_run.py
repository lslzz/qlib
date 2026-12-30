"""Capability #3: SoftTopk + EnhancedIndexing + StructuredCovEstimator riskdata."""

from __future__ import annotations

import os
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from app.services.production.common import (
    dump_json,
    ensure_qlib,
    report_subdir,
    state_path,
)
from app.services.production.config import load_pipeline_config

_BACKTEST_PROTOCOL = "point_in_time_v2"


def _caps(cfg: dict[str, Any]) -> dict[str, Any]:
    return cfg.get("capabilities", {}).get("portfolio") or {}


def riskdata_root(cfg: dict[str, Any]) -> Path:
    root = Path(_caps(cfg).get("riskdata_root") or (Path(cfg["paths"]["state_dir"]) / "riskdata"))
    root.mkdir(parents=True, exist_ok=True)
    return root


def _atomic_pickle(obj: Any, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with tmp.open("wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def prepare_riskdata(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Prepare StructuredCovEstimator risk files covering the backtest window."""
    cfg = cfg or load_pipeline_config()
    ensure_qlib(cfg)
    from qlib.data import D
    from qlib.model.riskmodel import StructuredCovEstimator

    from app.services.production.backtest_contract import risk_day_problem

    caps = _caps(cfg)
    T = int(caps.get("risk_lookback") or 60)
    prepare_days = int(caps.get("risk_prepare_days") or 40)
    # Decision on the first backtest day reads the previous session's risk model.
    need_days = max(prepare_days, int(caps.get("backtest_days") or 60) + 1)
    market = cfg["market"]["instruments"]
    root = riskdata_root(cfg)

    cal = D.calendar(start_time="2018-01-01", end_time="2099-01-01")
    if len(cal) < T + need_days:
        raise RuntimeError(f"calendar too short for riskdata T={T} days={need_days}")
    end_ts = pd.Timestamp(cal[-1])
    start_ts = pd.Timestamp(cal[max(0, len(cal) - need_days - T)])

    universe = (
        D.features(D.instruments(market), ["$close"], start_time=start_ts, end_time=end_ts)
        .swaplevel()
        .sort_index()
    )
    price_all = (
        D.features(D.instruments("all"), ["$close"], start_time=start_ts, end_time=end_ts)
        .squeeze()
        .unstack(level="instrument")
    )
    from app.services.production import ops_state
    from app.services.production.publication import data_version

    version = data_version(cfg)
    same = (ops_state.read(root / "identity.json") or {}) == {"data_version": version, "market": market, "T": T}
    riskmodel = StructuredCovEstimator()
    written: list[str] = []
    reused = 0
    n = len(price_all)
    for i in range(n - need_days, n):
        if i < T - 1:
            continue
        date = price_all.index[i]
        ref_date = price_all.index[i - T + 1]
        day_root = root / date.strftime("%Y%m%d")
        if same and i < n - prepare_days and risk_day_problem(day_root) is None:
            reused += 1
            continue
        try:
            codes = universe.loc[date].index
        except KeyError:
            continue
        price = price_all.loc[ref_date:date, codes]
        ret = price.pct_change(fill_method=None)
        ret.clip(ret.quantile(0.025), ret.quantile(0.975), axis=1, inplace=True)
        F, cov_b, var_u = riskmodel.predict(ret, is_price=False, return_decomposed_components=True)
        day_root.mkdir(parents=True, exist_ok=True)
        _atomic_pickle(pd.DataFrame(F, index=codes), day_root / "factor_exp.pkl")
        _atomic_pickle(pd.DataFrame(cov_b), day_root / "factor_cov.pkl")
        _atomic_pickle(pd.Series(np.sqrt(var_u), index=codes), day_root / "specific_risk.pkl")
        written.append(date.strftime("%Y-%m-%d"))
    ops_state.write(root / "identity.json", {"data_version": version, "market": market, "T": T})

    out = {
        "ok": True,
        "riskdata_root": str(root),
        "data_version": version,
        "T": T,
        "prepare_days": prepare_days,
        "coverage_days": need_days,
        "n_days": len(written),
        "reused_days": reused,
        "first": written[0] if written else None,
        "last": written[-1] if written else None,
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    dump_json(state_path(cfg, "last_riskdata.json"), out)
    return out


def latest_holdings(
    positions: Any,
    cfg: dict[str, Any],
    *,
    topn: int = 15,
    resolve_names: bool = True,
) -> dict[str, Any]:
    """Extract latest SoftTopk/EI holdings for the decision desk (main-board only)."""
    from app.services.production.universe import is_tradeable

    if not isinstance(positions, dict) or not positions:
        return {"asof": None, "holdings": []}
    last = sorted(positions.keys())[-1]
    pos = positions[last]
    raw = getattr(pos, "position", None)
    if raw is None and isinstance(pos, dict):
        raw = pos.get("position") or pos
    if not isinstance(raw, dict):
        return {"asof": str(pd.Timestamp(last).date()), "holdings": []}
    rows: list[dict[str, Any]] = []
    for inst, info in raw.items():
        if inst in {"cash", "now_account_value"} or not isinstance(info, dict):
            continue
        if not is_tradeable(str(inst), cfg):
            continue
        rows.append(
            {
                "instrument": str(inst),
                "weight": None if info.get("weight") is None else float(info.get("weight")),
                "amount": None if info.get("amount") is None else float(info.get("amount")),
                "price": None if info.get("price") is None else float(info.get("price")),
                "count_day": info.get("count_day"),
            }
        )
    rows.sort(key=lambda r: float(r.get("weight") or 0.0), reverse=True)
    if resolve_names:
        try:
            from app.services.leader_service import _fetch_stock_name

            for row in rows[:topn]:
                row["name"] = _fetch_stock_name(row["instrument"], fallback=row["instrument"])
        except Exception:
            for row in rows[:topn]:
                row.setdefault("name", row["instrument"])
    else:
        for row in rows[:topn]:
            row.setdefault("name", row["instrument"])
    return {
        "kind": "research_backtest",
        "asof": str(pd.Timestamp(last).date()),
        "n_holdings": len(rows),
        "holdings": rows[:topn],
    }


def _analysis_to_dict(analysis: Any) -> dict[str, Any]:
    if analysis is None:
        return {}
    if isinstance(analysis, pd.DataFrame):
        return analysis.to_dict()
    if isinstance(analysis, dict):
        return {k: _analysis_to_dict(v) for k, v in analysis.items()}
    return {"value": str(analysis)}


def _exchange_kwargs_official() -> dict[str, Any]:
    """Match examples/benchmarks LightGBM Alpha158 backtest costs."""
    return {
        "limit_threshold": 0.095,
        "deal_price": "close",
        "open_cost": 0.0005,
        "close_cost": 0.0015,
        "min_cost": 5,
    }


def _version(cfg: dict[str, Any]) -> str | None:
    from app.services.production.publication import data_version

    try:
        return data_version(cfg)
    except Exception:
        return None


def _run_strategy(cfg: dict[str, Any], *, name: str, strategy: str, days: int,
                  build: Callable[..., dict[str, Any]]) -> dict[str, Any]:
    """Shared point-in-time runner; a strategy that cannot run honestly is recorded as blocked."""
    from qlib.backtest import backtest as qlib_backtest
    from qlib.contrib.evaluate import risk_analysis

    from app.services.production import backtest_contract as bc

    ensure_qlib(cfg)
    caps = _caps(cfg)
    out_dir = report_subdir(cfg, f"portfolio_{name}")
    signal = bc.load_backtest_signal(cfg)
    result: dict[str, Any] = {"ok": False, "strategy": strategy, "backtest_protocol": bc.PROTOCOL,
                              "report_dir": str(out_dir), "data_version": _version(cfg),
                              "run_id": (cfg.get("research_run") or {}).get("run_id")}
    try:
        win = bc.exec_window(cfg, signal.pred, days=days)
        start, end = win["start"], win["end"]
        result.update({"start": start, "end": end, "requested_window": win["requested"],
                       "end_clamped": win["end_clamped"],
                       "signal": signal.provenance(win["prev"], end, win["calendar"])})
        all_codes = sorted({str(x) for x in signal.pred.index.get_level_values("instrument")})
        close = bc.load_quotes(all_codes, win["prev"], end)["$close"]
        pred, coverage = bc.point_in_time_pred(cfg, signal.pred, win, close)
        if result["data_version"] is None:
            raise bc.BacktestBlocked("data_version_unknown")
        result["late_signal_dates"] = signal.drop_late(win["calendar"])
        if result["late_signal_dates"]:
            dt = pred.index.get_level_values("datetime")
            pred = pred[~dt.isin(pd.DatetimeIndex(result["late_signal_dates"]))]
            if pred.empty:
                raise bc.BacktestBlocked("no_eligible_signal_rows", {"late": result["late_signal_dates"][:20]})
        result["signal_coverage"] = coverage
        spec = build(pred=pred["score"], window=win)
        result.update(spec.get("info") or {})
        codes = sorted(set(pred.index.get_level_values("instrument")) | set(spec.get("codes") or ()))
        if set(codes) - set(all_codes):
            close = bc.load_quotes(codes, win["prev"], end)["$close"]
        kw = _exchange_kwargs_official()
        ex = bc.build_exchange(codes, win, kw)
        result["execution"] = bc.exchange_disclosure(ex, kw)
        metrics, _ = qlib_backtest(
            executor={"class": "SimulatorExecutor", "module_path": "qlib.backtest.executor",
                      "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True}},
            strategy=spec["strategy"],
            start_time=start,
            end_time=end,
            account=float(caps.get("account") or 100_000_000),
            benchmark=cfg["market"]["benchmark"],
            exchange_kwargs={"exchange": ex},
        )
        report, positions = metrics.get("1day", (None, None))
        valuation = bc.valuation_audit(report, positions, close)
    except Exception as e:
        for stale in ("report_normal.pkl", "positions.pkl"):
            (out_dir / stale).unlink(missing_ok=True)
        result.update({"status": "blocked",
                       "blocked_reason": e.reason if isinstance(e, bc.BacktestBlocked) else f"{type(e).__name__}:{e}",
                       "blocked_detail": getattr(e, "detail", {}),
                       "analysis": {}, "holdings": {"asof": None, "holdings": []},
                       "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
        dump_json(out_dir / "summary.json", result)
        dump_json(state_path(cfg, f"last_{name}.json"), result)
        return result
    ex_s = bc.excess_series(report)
    analysis = {"excess_return_without_cost": risk_analysis(ex_s["gross"]),
                "excess_return_with_cost": risk_analysis(ex_s["net"])}
    _atomic_pickle(report, out_dir / "report_normal.pkl")
    _atomic_pickle(positions, out_dir / "positions.pkl")
    result.update({
        "ok": True,
        "status": "ok" if valuation["status"] != "incomplete" else "incomplete_valuation",
        "valuation": valuation,
        "total_cost": float(report["total_cost"].iloc[-1]),
        "analysis": _analysis_to_dict(analysis),
        "holdings": latest_holdings(positions, cfg),
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })
    dump_json(out_dir / "summary.json", result)
    dump_json(state_path(cfg, f"last_{name}.json"), result)
    return result


def _bt_days(cfg: dict[str, Any]) -> int:
    return int(_caps(cfg).get("backtest_days") or 60)


def run_topk_dropout(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Official-protocol TopkDropoutStrategy on the live champion signal.

    Defaults mirror examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158.yaml:
    topk=50, n_drop=5, same exchange costs. Window uses full signal span unless
    capabilities.portfolio.topk_dropout_days is set.
    """
    cfg = cfg or load_pipeline_config()
    caps = _caps(cfg)
    topk = int(caps.get("topk_dropout") or caps.get("official_topk") or 50)
    n_drop = int(caps.get("n_drop") or 5)

    def build(pred, window):
        return {"strategy": {"class": "TopkDropoutStrategy", "module_path": "qlib.contrib.strategy",
                             "kwargs": {"signal": pred, "topk": topk, "n_drop": n_drop}},
                "info": {"protocol": "official_benchmark_like", "topk": topk, "n_drop": n_drop}}

    days = caps.get("topk_dropout_days")
    return _run_strategy(cfg, name="topk_dropout", strategy="TopkDropoutStrategy",
                         days=0 if days is None else int(days), build=build)


def run_soft_topk(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Backtest SoftTopkStrategy on production signal."""
    cfg = cfg or load_pipeline_config()
    caps = _caps(cfg)
    topk = int(caps.get("soft_topk") or 30)

    def build(pred, window):
        return {"strategy": {"class": "CausalSoftTopk", "module_path": "app.services.production.backtest_contract",
                             "kwargs": {"signal": pred, "topk": topk,
                                        "risk_degree": float(caps.get("risk_degree") or 0.95),
                                        "trade_impact_limit": caps.get("trade_impact_limit", 0.05)}},
                "info": {"topk": topk}}

    return _run_strategy(cfg, name="soft_topk", strategy="SoftTopkStrategy", days=_bt_days(cfg), build=build)


def run_enhanced_indexing(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Backtest EnhancedIndexingStrategy; requires a risk model for every decision day."""
    cfg = cfg or load_pipeline_config()
    root = riskdata_root(cfg)
    if not any(root.glob("*/factor_exp.pkl")):
        prepare_riskdata(cfg)
    market = cfg["market"]["instruments"]

    def build(pred, window):
        from app.services.production import backtest_contract as bc

        import json

        from app.services.production.publication import data_version
        from app.services.production.universe import ExecutionScope

        coverage, universe = bc.check_risk_coverage(root, window, ExecutionScope.from_cfg(cfg, pool=market,
                                                                                           tradeable_only=False))
        weights = bc.check_benchmark_weights(cfg, market, window)
        ident = root / "identity.json"
        bound = json.loads(ident.read_text(encoding="utf-8")) if ident.is_file() else {}
        if bound.get("data_version") != data_version(cfg) or bound.get("market") != market:
            raise bc.BacktestBlocked("risk_data_identity_mismatch", {"bound": bound, "market": market})
        uni_cfg = {"market": {"exclude_prefixes": cfg.get("market", {}).get("exclude_prefixes") or []}}
        return {"strategy": {"class": "CausalEnhancedIndexing",
                             "module_path": "app.services.production.backtest_contract",
                             "kwargs": {"signal": pred, "riskmodel_root": str(root), "market": market,
                                        "universe_cfg": uni_cfg,
                                        "optimizer_kwargs": dict(_caps(cfg).get("enhanced_indexing_optimizer") or {})}},
                "codes": universe,
                "info": {"riskdata_root": str(root), "risk_coverage": coverage, "benchmark_weights": weights}}

    return _run_strategy(cfg, name="enhanced_indexing", strategy="EnhancedIndexingStrategy",
                         days=_bt_days(cfg), build=build)


def run_portfolio(cfg: dict[str, Any] | None = None, *, mode: str = "all") -> dict[str, Any]:
    cfg = cfg or load_pipeline_config()
    mode = (mode or "all").lower()
    if mode in {"weekly", "weekly_replay"}:
        from app.services.production.weekly_replay import run_weekly_replay

        return {"weekly_replay": run_weekly_replay(cfg)}
    out: dict[str, Any] = {"started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

    def part(name: str, fn: Any) -> None:
        if mode != "all":
            out[name] = fn(cfg)
            return
        try:
            out[name] = fn(cfg)
        except Exception as e:
            out[name] = {"ok": False, "status": "failed", "error": f"{type(e).__name__}: {e}"}

    if mode in {"riskdata", "all"}:
        part("riskdata", prepare_riskdata)
    if mode in {"topk_dropout", "topk", "official", "all"}:
        part("topk_dropout", run_topk_dropout)
    if mode in {"soft_topk", "all"}:
        part("soft_topk", run_soft_topk)
    if mode in {"enhanced", "enhanced_indexing", "all"}:
        part("enhanced_indexing", run_enhanced_indexing)
    if mode == "all":
        from app.services.production.research import weekly_plan

        plan = weekly_plan(cfg)
        if plan == "inline":
            from app.services.production.weekly_replay import run_weekly_replay

            part("weekly_replay", run_weekly_replay)
        else:
            out["weekly_replay"] = {"ok": True, "skipped": True, "status": {
                "off": "not_scheduled", "standalone": "standalone", "conflict": "config_conflict"}[plan]}
    out["blocked"] = [k for k, v in out.items() if isinstance(v, dict) and v.get("status") == "blocked"]
    from app.services.production.research import components, partial_parts

    out["failed"] = partial_parts({"components": components(out)})
    out["status"] = "degraded" if out["failed"] else "ok"
    out["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    dump_json(state_path(cfg, "last_portfolio.json"), out)
    return out


def refresh_portfolio_if_stale(cfg: dict[str, Any] | None = None, *, max_age_days: int = 2) -> dict[str, Any]:
    """Daily check that queues any needed portfolio refresh on the research lane."""
    cfg = cfg or load_pipeline_config()
    import json

    from app.services.production import research
    from app.services.production.publication import read_current_meta
    from app.services.production.research_store import locate

    path = locate(cfg, "state_dir", "last_portfolio.json")
    signal_asof = read_current_meta(cfg).get("asof")
    try:
        last = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        finished = str(last.get("finished_at") or "")[:10]
        age = (pd.Timestamp(datetime.now().date()) - pd.Timestamp(finished)).days if finished else None
    except Exception:
        last, age = {}, None
    if age is None or age > max_age_days:
        return research.enqueue(cfg, "portfolio", "portfolio_missing" if age is None else f"stale:{age}>{max_age_days}")

    last_topk = last.get("topk_dropout") or {}
    last_end = str(last_topk.get("end") or "")[:10]
    outdated = last_topk.get("backtest_protocol") != _BACKTEST_PROTOCOL
    # Fast TopkDropout-only refresh when the signal advanced or the protocol changed.
    if outdated or (signal_asof and (not last_end or str(signal_asof) > last_end)):
        why = "outdated_protocol" if outdated else f"signal_advanced:{signal_asof}"
        return research.enqueue(cfg, "portfolio_topk", why)
    return {
        "ok": True,
        "skipped": True,
        "reason": f"fresh:{age}<={max_age_days}",
        "end": last_end or None,
        "finished_at": last.get("finished_at"),
    }
