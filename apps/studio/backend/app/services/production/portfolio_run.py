"""Capability #3: SoftTopk + EnhancedIndexing + StructuredCovEstimator riskdata."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.services.production.common import (
    dump_json,
    ensure_qlib,
    load_signal_pred,
    report_subdir,
    state_path,
)
from app.services.production.config import load_pipeline_config
from app.services.production.universe import filter_pred_tradeable


def _pred_for_backtest(cfg: dict[str, Any], start: str, end: str) -> pd.DataFrame:
    """Tradeable signal only; drop names with any NaN/$None close in the window.

    SoftTopk order valuation crashes when a held name has deal_price None
    (qlib Exchange.calculate_amount_position_value with only_tradable=False).
    """
    pred = filter_pred_tradeable(load_signal_pred(cfg), cfg)
    if not isinstance(pred.index, pd.MultiIndex) or "instrument" not in (pred.index.names or []):
        return pred
    from qlib.data import D

    instruments = sorted({str(x) for x in pred.index.get_level_values("instrument")})
    if not instruments:
        return pred
    close = D.features(instruments, ["$close"], start_time=start, end_time=end)
    if close is None or close.empty:
        return pred
    bad = close["$close"].isna().groupby(level="instrument").any()
    bad_inst = {str(i) for i, flag in bad.items() if bool(flag)}
    if not bad_inst:
        return pred
    keep = [inst not in bad_inst for inst in pred.index.get_level_values("instrument")]
    out = pred.loc[keep]
    return out


def riskdata_root(cfg: dict[str, Any]) -> Path:
    caps = cfg.get("capabilities", {}).get("portfolio") or {}
    root = Path(caps.get("riskdata_root") or (Path(cfg["paths"]["state_dir"]) / "riskdata"))
    root.mkdir(parents=True, exist_ok=True)
    return root


def prepare_riskdata(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Prepare StructuredCovEstimator risk files for recent window (production-speed)."""
    cfg = cfg or load_pipeline_config()
    ensure_qlib(cfg)
    from qlib.data import D
    from qlib.model.riskmodel import StructuredCovEstimator

    caps = cfg.get("capabilities", {}).get("portfolio") or {}
    T = int(caps.get("risk_lookback") or 60)
    prepare_days = int(caps.get("risk_prepare_days") or 40)
    market = cfg["market"]["instruments"]
    root = riskdata_root(cfg)

    cal = D.calendar(start_time="2018-01-01", end_time="2099-01-01")
    if len(cal) < T + prepare_days:
        raise RuntimeError(f"calendar too short for riskdata T={T} days={prepare_days}")
    end_ts = pd.Timestamp(cal[-1])
    # need T-1 history before first prepare date
    start_idx = max(0, len(cal) - prepare_days - T)
    start_ts = pd.Timestamp(cal[start_idx])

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
    riskmodel = StructuredCovEstimator()
    written: list[str] = []
    # only materialize the last `prepare_days` dates
    for i in range(len(price_all) - prepare_days, len(price_all)):
        if i < T - 1:
            continue
        date = price_all.index[i]
        ref_date = price_all.index[i - T + 1]
        try:
            codes = universe.loc[date].index
        except KeyError:
            continue
        price = price_all.loc[ref_date:date, codes]
        ret = price.pct_change(fill_method=None)
        ret.clip(ret.quantile(0.025), ret.quantile(0.975), axis=1, inplace=True)
        F, cov_b, var_u = riskmodel.predict(ret, is_price=False, return_decomposed_components=True)
        day_root = root / date.strftime("%Y%m%d")
        day_root.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(F, index=codes).to_pickle(day_root / "factor_exp.pkl")
        pd.DataFrame(cov_b).to_pickle(day_root / "factor_cov.pkl")
        pd.Series(np.sqrt(var_u), index=codes).to_pickle(day_root / "specific_risk.pkl")
        written.append(date.strftime("%Y-%m-%d"))

    out = {
        "ok": True,
        "riskdata_root": str(root),
        "T": T,
        "prepare_days": prepare_days,
        "n_days": len(written),
        "first": written[0] if written else None,
        "last": written[-1] if written else None,
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    dump_json(state_path(cfg, "last_riskdata.json"), out)
    return out


def _backtest_window(cfg: dict[str, Any], pred: pd.DataFrame) -> tuple[str, str]:
    caps = cfg.get("capabilities", {}).get("portfolio") or {}
    days = int(caps.get("backtest_days") or 60)
    if isinstance(pred.index, pd.MultiIndex) and "datetime" in (pred.index.names or []):
        dates = pred.index.get_level_values("datetime")
        end = str(pd.Timestamp(dates.max()).date())
        uniq = sorted(pd.Timestamp(x).normalize() for x in dates.unique())
        start_ts = uniq[max(0, len(uniq) - days)]
        start = str(start_ts.date())
        return start, end
    cal_end = datetime.now().strftime("%Y-%m-%d")
    return "2025-01-01", cal_end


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


def _window_days(cfg: dict[str, Any], pred: pd.DataFrame, *, days: int | None) -> tuple[str, str]:
    """days<=0 → full signal span; else last N unique dates."""
    if days is None:
        return _backtest_window(cfg, pred)
    if isinstance(pred.index, pd.MultiIndex) and "datetime" in (pred.index.names or []):
        dates = pred.index.get_level_values("datetime")
        end = str(pd.Timestamp(dates.max()).date())
        uniq = sorted(pd.Timestamp(x).normalize() for x in dates.unique())
        if int(days) <= 0:
            start = str(uniq[0].date())
        else:
            start = str(uniq[max(0, len(uniq) - int(days))].date())
        return start, end
    return _backtest_window(cfg, pred)


def run_topk_dropout(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Official-protocol TopkDropoutStrategy on the live champion signal.

    Defaults mirror examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158.yaml:
    topk=50, n_drop=5, same exchange costs. Window uses full signal span unless
    capabilities.portfolio.topk_dropout_days is set.
    """
    cfg = cfg or load_pipeline_config()
    ensure_qlib(cfg)
    from qlib.backtest import backtest as qlib_backtest
    from qlib.contrib.evaluate import risk_analysis

    caps = cfg.get("capabilities", {}).get("portfolio") or {}
    raw = load_signal_pred(cfg)
    days = caps.get("topk_dropout_days")
    days_i = 0 if days is None else int(days)
    start, end = _window_days(cfg, raw, days=days_i)
    pred = _pred_for_backtest(cfg, start, end)
    topk = int(caps.get("topk_dropout") or caps.get("official_topk") or 50)
    n_drop = int(caps.get("n_drop") or 5)
    strategy_config = {
        "class": "TopkDropoutStrategy",
        "module_path": "qlib.contrib.strategy",
        "kwargs": {
            "signal": pred["score"],
            "topk": topk,
            "n_drop": n_drop,
        },
    }
    executor_config = {
        "class": "SimulatorExecutor",
        "module_path": "qlib.backtest.executor",
        "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True},
    }
    portfolio_metric_dict, _indicator = qlib_backtest(
        executor=executor_config,
        strategy=strategy_config,
        start_time=start,
        end_time=end,
        account=float(caps.get("account") or 100_000_000),
        benchmark=cfg["market"]["benchmark"],
        exchange_kwargs=_exchange_kwargs_official(),
    )
    report_normal, positions = portfolio_metric_dict.get("1day", (None, None))
    analysis: dict[str, Any] = {}
    if report_normal is not None and "return" in report_normal.columns:
        analysis["excess_return_without_cost"] = risk_analysis(
            report_normal["return"] - report_normal["bench"]
        )
        if "cost" in report_normal.columns:
            analysis["excess_return_with_cost"] = risk_analysis(
                report_normal["return"] - report_normal["bench"] - report_normal["cost"]
            )
    out_dir = report_subdir(cfg, "portfolio_topk_dropout")
    if report_normal is not None:
        report_normal.to_pickle(out_dir / "report_normal.pkl")
    if positions is not None:
        import pickle

        with (out_dir / "positions.pkl").open("wb") as f:
            pickle.dump(positions, f)
    result = {
        "ok": True,
        "strategy": "TopkDropoutStrategy",
        "protocol": "official_benchmark_like",
        "topk": topk,
        "n_drop": n_drop,
        "start": start,
        "end": end,
        "analysis": _analysis_to_dict(analysis),
        "holdings": latest_holdings(positions, cfg),
        "report_dir": str(out_dir),
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    dump_json(out_dir / "summary.json", result)
    dump_json(state_path(cfg, "last_topk_dropout.json"), result)
    return result


def run_soft_topk(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Backtest SoftTopkStrategy on production signal."""
    cfg = cfg or load_pipeline_config()
    ensure_qlib(cfg)
    from qlib.backtest import backtest as qlib_backtest
    from qlib.contrib.evaluate import risk_analysis

    caps = cfg.get("capabilities", {}).get("portfolio") or {}
    raw = load_signal_pred(cfg)
    start, end = _backtest_window(cfg, raw)
    pred = _pred_for_backtest(cfg, start, end)
    topk = int(caps.get("soft_topk") or 30)
    risk_degree = float(caps.get("risk_degree") or 0.95)
    strategy_config = {
        "class": "SoftTopkStrategy",
        "module_path": "qlib.contrib.strategy",
        "kwargs": {
            "signal": pred["score"],
            "topk": topk,
            "risk_degree": risk_degree,
            "trade_impact_limit": caps.get("trade_impact_limit", 0.05),
        },
    }
    executor_config = {
        "class": "SimulatorExecutor",
        "module_path": "qlib.backtest.executor",
        "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True},
    }
    portfolio_metric_dict, indicator_dict = qlib_backtest(
        executor=executor_config,
        strategy=strategy_config,
        start_time=start,
        end_time=end,
        account=float(caps.get("account") or 100_000_000),
        benchmark=cfg["market"]["benchmark"],
        exchange_kwargs=_exchange_kwargs_official(),
    )
    report_normal, positions = portfolio_metric_dict.get("1day", (None, None))
    analysis = {}
    if report_normal is not None and "return" in report_normal.columns:
        analysis["excess_return_without_cost"] = risk_analysis(
            report_normal["return"] - report_normal["bench"]
        )
        if "cost" in report_normal.columns:
            analysis["excess_return_with_cost"] = risk_analysis(
                report_normal["return"] - report_normal["bench"] - report_normal["cost"]
            )
    out_dir = report_subdir(cfg, "portfolio_soft_topk")
    if report_normal is not None:
        report_normal.to_pickle(out_dir / "report_normal.pkl")
    if positions is not None:
        with (out_dir / "positions.pkl").open("wb") as f:
            import pickle

            pickle.dump(positions, f)
    result = {
        "ok": True,
        "strategy": "SoftTopkStrategy",
        "topk": topk,
        "start": start,
        "end": end,
        "analysis": _analysis_to_dict(analysis),
        "holdings": latest_holdings(positions, cfg),
        "report_dir": str(out_dir),
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    dump_json(out_dir / "summary.json", result)
    dump_json(state_path(cfg, "last_soft_topk.json"), result)
    return result


def run_enhanced_indexing(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Backtest EnhancedIndexingStrategy; prepares riskdata if missing."""
    cfg = cfg or load_pipeline_config()
    ensure_qlib(cfg)
    from qlib.backtest import backtest as qlib_backtest
    from qlib.contrib.evaluate import risk_analysis

    root = riskdata_root(cfg)
    if not any(root.glob("*/factor_exp.pkl")):
        prepare_riskdata(cfg)

    caps = cfg.get("capabilities", {}).get("portfolio") or {}
    raw = load_signal_pred(cfg)
    start, end = _backtest_window(cfg, raw)
    pred = _pred_for_backtest(cfg, start, end)
    # align window to available riskdata dates
    risk_days = sorted(p.name for p in root.iterdir() if p.is_dir())
    if risk_days:
        rd_start = f"{risk_days[0][:4]}-{risk_days[0][4:6]}-{risk_days[0][6:]}"
        rd_end = f"{risk_days[-1][:4]}-{risk_days[-1][4:6]}-{risk_days[-1][6:]}"
        start = max(start, rd_start)
        end = min(end, rd_end)

    strategy_config = {
        "class": "EnhancedIndexingStrategy",
        "module_path": "qlib.contrib.strategy",
        "kwargs": {
            "signal": pred["score"],
            "riskmodel_root": str(root),
            "market": cfg["market"]["instruments"],
        },
    }
    executor_config = {
        "class": "SimulatorExecutor",
        "module_path": "qlib.backtest.executor",
        "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True},
    }
    portfolio_metric_dict, _indicator = qlib_backtest(
        executor=executor_config,
        strategy=strategy_config,
        start_time=start,
        end_time=end,
        account=float(caps.get("account") or 100_000_000),
        benchmark=cfg["market"]["benchmark"],
        exchange_kwargs=_exchange_kwargs_official(),
    )
    report_normal, positions = portfolio_metric_dict.get("1day", (None, None))
    analysis = {}
    if report_normal is not None and "return" in report_normal.columns:
        analysis["excess_return_without_cost"] = risk_analysis(
            report_normal["return"] - report_normal["bench"]
        )
        if "cost" in report_normal.columns:
            analysis["excess_return_with_cost"] = risk_analysis(
                report_normal["return"] - report_normal["bench"] - report_normal["cost"]
            )
    out_dir = report_subdir(cfg, "portfolio_enhanced_indexing")
    if report_normal is not None:
        report_normal.to_pickle(out_dir / "report_normal.pkl")
    if positions is not None:
        import pickle

        with (out_dir / "positions.pkl").open("wb") as f:
            pickle.dump(positions, f)
    result = {
        "ok": True,
        "strategy": "EnhancedIndexingStrategy",
        "riskdata_root": str(root),
        "start": start,
        "end": end,
        "analysis": _analysis_to_dict(analysis),
        "holdings": latest_holdings(positions, cfg),
        "report_dir": str(out_dir),
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    dump_json(out_dir / "summary.json", result)
    dump_json(state_path(cfg, "last_enhanced_indexing.json"), result)
    return result


def run_portfolio(cfg: dict[str, Any] | None = None, *, mode: str = "all") -> dict[str, Any]:
    cfg = cfg or load_pipeline_config()
    mode = (mode or "all").lower()
    out: dict[str, Any] = {"started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    if mode in {"riskdata", "all"}:
        out["riskdata"] = prepare_riskdata(cfg)
    if mode in {"topk_dropout", "topk", "official", "all"}:
        out["topk_dropout"] = run_topk_dropout(cfg)
    if mode in {"soft_topk", "all"}:
        out["soft_topk"] = run_soft_topk(cfg)
    if mode in {"enhanced", "enhanced_indexing", "all"}:
        out["enhanced_indexing"] = run_enhanced_indexing(cfg)
    out["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    dump_json(state_path(cfg, "last_portfolio.json"), out)
    return out


def refresh_portfolio_if_stale(cfg: dict[str, Any] | None = None, *, max_age_days: int = 2) -> dict[str, Any]:
    cfg = cfg or load_pipeline_config()
    path = state_path(cfg, "last_portfolio.json")
    signal_asof = None
    try:
        import json
        from app.services.production.publication import current_signal_paths

        mp = current_signal_paths(cfg)["meta"]
        if mp.exists():
            signal_asof = (json.loads(mp.read_text(encoding="utf-8")) or {}).get("asof")
    except Exception:
        signal_asof = None

    if path.exists():
        try:
            import json

            last = json.loads(path.read_text(encoding="utf-8"))
            finished = str(last.get("finished_at") or "")[:10]
            last_topk = last.get("topk_dropout") or {}
            last_end = str(last_topk.get("end") or "")[:10]
            if finished:
                age = (pd.Timestamp(datetime.now().date()) - pd.Timestamp(finished)).days
                if age <= max_age_days:
                    # If live champion signal advanced past last TopkDropout end date,
                    # do a fast TopkDropout-only refresh (~8s) to keep holdings & curves current.
                    if signal_asof and (not last_end or str(signal_asof) > last_end):
                        topk_res = run_topk_dropout(cfg)
                        last["topk_dropout"] = topk_res
                        last["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        dump_json(path, last)
                        return {
                            "ok": True,
                            "mode": "topk_dropout_incremental",
                            "prev_end": last_end or None,
                            "end": topk_res.get("end"),
                            "finished_at": last["finished_at"],
                        }
                    return {
                        "ok": True,
                        "skipped": True,
                        "reason": f"fresh:{age}<={max_age_days}",
                        "end": last_end or None,
                        "finished_at": last.get("finished_at"),
                    }
        except Exception:
            pass
    return run_portfolio(cfg, mode="all")
