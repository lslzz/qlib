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


def _analysis_to_dict(analysis: Any) -> dict[str, Any]:
    if analysis is None:
        return {}
    if isinstance(analysis, pd.DataFrame):
        return analysis.to_dict()
    if isinstance(analysis, dict):
        return {k: _analysis_to_dict(v) for k, v in analysis.items()}
    return {"value": str(analysis)}


def run_soft_topk(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Backtest SoftTopkStrategy on production signal."""
    cfg = cfg or load_pipeline_config()
    ensure_qlib(cfg)
    from qlib.backtest import backtest as qlib_backtest
    from qlib.contrib.evaluate import risk_analysis

    caps = cfg.get("capabilities", {}).get("portfolio") or {}
    pred = load_signal_pred(cfg)
    start, end = _backtest_window(cfg, pred)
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
    exchange_kwargs = {
        "limit_threshold": 0.095,
        "deal_price": "close",
        "open_cost": 0.0005,
        "close_cost": 0.0015,
        "min_cost": 5,
    }
    portfolio_metric_dict, indicator_dict = qlib_backtest(
        executor=executor_config,
        strategy=strategy_config,
        start_time=start,
        end_time=end,
        account=float(caps.get("account") or 100_000_000),
        benchmark=cfg["market"]["benchmark"],
        exchange_kwargs=exchange_kwargs,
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
    pred = load_signal_pred(cfg)
    start, end = _backtest_window(cfg, pred)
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
    exchange_kwargs = {
        "limit_threshold": 0.095,
        "deal_price": "close",
        "open_cost": 0.0005,
        "close_cost": 0.0015,
        "min_cost": 5,
    }
    portfolio_metric_dict, _indicator = qlib_backtest(
        executor=executor_config,
        strategy=strategy_config,
        start_time=start,
        end_time=end,
        account=float(caps.get("account") or 100_000_000),
        benchmark=cfg["market"]["benchmark"],
        exchange_kwargs=exchange_kwargs,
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
    if mode in {"soft_topk", "all"}:
        out["soft_topk"] = run_soft_topk(cfg)
    if mode in {"enhanced", "enhanced_indexing", "all"}:
        out["enhanced_indexing"] = run_enhanced_indexing(cfg)
    out["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    dump_json(state_path(cfg, "last_portfolio.json"), out)
    return out
