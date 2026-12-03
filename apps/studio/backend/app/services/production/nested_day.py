"""Capability #9: Nested decision execution.

- If cn_data_1min is present: full day→30min→5min nest (official nested workflow).
- Otherwise: day-level NestedExecutor — outer TopkDropout (portfolio decision)
  + inner SoftTopkStrategy (impact-limited execution) on day SimulatorExecutor.
  This still uses NestedExecutor/PortAnaRecord paths without fabricating HF data.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from app.services.production.common import dump_json, ensure_qlib, load_signal_pred, report_subdir, state_path
from app.services.production.config import load_pipeline_config


def _hf_provider() -> Path | None:
    candidates = [
        Path.home() / ".qlib" / "qlib_data" / "cn_data_1min",
        Path("/data/ai/qlib/qlib_data/cn_data_1min"),
    ]
    for p in candidates:
        if p.exists() and any(p.iterdir()):
            return p
    return None


def _window(cfg: dict[str, Any], pred: pd.DataFrame) -> tuple[str, str]:
    caps = cfg.get("capabilities", {}).get("nested") or {}
    days = int(caps.get("backtest_days") or 40)
    if isinstance(pred.index, pd.MultiIndex) and "datetime" in (pred.index.names or []):
        dates = sorted({pd.Timestamp(x).normalize() for x in pred.index.get_level_values("datetime")})
        end = str(dates[-1].date())
        start = str(dates[max(0, len(dates) - days)].date())
        return start, end
    return "2025-10-01", datetime.now().strftime("%Y-%m-%d")


def _analysis_to_dict(analysis: Any) -> Any:
    if isinstance(analysis, pd.DataFrame):
        return analysis.to_dict()
    if isinstance(analysis, dict):
        return {k: _analysis_to_dict(v) for k, v in analysis.items()}
    return analysis


def run_nested_day(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Day nested decision: TopkDropout → SoftTopk execution via NestedExecutor."""
    cfg = cfg or load_pipeline_config()
    ensure_qlib(cfg)
    from qlib.backtest import backtest as qlib_backtest
    from qlib.contrib.evaluate import risk_analysis

    caps = cfg.get("capabilities", {}).get("nested") or {}
    pred = load_signal_pred(cfg)
    start, end = _window(cfg, pred)
    topk = int(caps.get("topk") or 30)
    n_drop = int(caps.get("n_drop") or 5)
    soft_topk = int(caps.get("soft_topk") or topk)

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
        "class": "NestedExecutor",
        "module_path": "qlib.backtest.executor",
        "kwargs": {
            "time_per_step": "day",
            "generate_portfolio_metrics": True,
            "track_data": True,
            "skip_empty_decision": False,
            "inner_strategy": {
                "class": "SoftTopkStrategy",
                "module_path": "qlib.contrib.strategy",
                "kwargs": {
                    "signal": pred["score"],
                    "topk": soft_topk,
                    "risk_degree": float(caps.get("risk_degree") or 0.95),
                    "trade_impact_limit": caps.get("trade_impact_limit", 0.05),
                },
            },
            "inner_executor": {
                "class": "SimulatorExecutor",
                "module_path": "qlib.backtest.executor",
                "kwargs": {
                    "time_per_step": "day",
                    "generate_portfolio_metrics": True,
                },
            },
        },
    }
    exchange_kwargs = {
        "freq": "day",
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

    out_dir = report_subdir(cfg, "nested_day")
    if report_normal is not None:
        report_normal.to_pickle(out_dir / "report_normal.pkl")
    if positions is not None:
        import pickle

        with (out_dir / "positions.pkl").open("wb") as f:
            pickle.dump(positions, f)

    result = {
        "ok": True,
        "mode": "nested_day_softtopk",
        "hf_available": _hf_provider() is not None,
        "start": start,
        "end": end,
        "topk": topk,
        "soft_topk": soft_topk,
        "analysis": _analysis_to_dict(analysis),
        "indicators": {
            k: (
                _analysis_to_dict(v[0])
                if isinstance(v, (list, tuple)) and v and isinstance(v[0], pd.DataFrame)
                else str(type(v))
            )
            for k, v in (indicator_dict or {}).items()
        },
        "report_dir": str(out_dir),
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "note": "Full day→30min→5min nest activates when cn_data_1min is present via run_nested_hf().",
    }
    dump_json(out_dir / "summary.json", result)
    dump_json(state_path(cfg, "last_nested.json"), result)
    return result


def run_nested_hf(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Official-style nested HF backtest when 1min data exists."""
    cfg = cfg or load_pipeline_config()
    hf = _hf_provider()
    if hf is None:
        return {
            "ok": False,
            "reason": "cn_data_1min_missing",
            "fallback": "use nested_day",
            "hint": "Place 1min qlib data at ~/.qlib/qlib_data/cn_data_1min then re-run.",
        }

    day_uri = cfg["paths"]["provider_uri"]
    import qlib
    from qlib.constant import REG_CN
    from qlib.backtest import backtest as qlib_backtest
    from qlib.contrib.evaluate import risk_analysis

    qlib.init(provider_uri={"day": day_uri, "1min": str(hf)}, region=REG_CN)
    pred = load_signal_pred(cfg)
    start, end = _window(cfg, pred)
    caps = cfg.get("capabilities", {}).get("nested") or {}
    topk = int(caps.get("topk") or 30)

    strategy_config = {
        "class": "TopkDropoutStrategy",
        "module_path": "qlib.contrib.strategy",
        "kwargs": {"signal": pred["score"], "topk": topk, "n_drop": int(caps.get("n_drop") or 5)},
    }
    executor_config = {
        "class": "NestedExecutor",
        "module_path": "qlib.backtest.executor",
        "kwargs": {
            "time_per_step": "day",
            "generate_portfolio_metrics": True,
            "track_data": True,
            "inner_strategy": {
                "class": "SBBStrategyEMA",
                "module_path": "qlib.contrib.strategy.rule_strategy",
                "kwargs": {"instruments": cfg["market"]["instruments"], "freq": "1min"},
            },
            "inner_executor": {
                "class": "NestedExecutor",
                "module_path": "qlib.backtest.executor",
                "kwargs": {
                    "time_per_step": "30min",
                    "generate_portfolio_metrics": True,
                    "inner_strategy": {
                        "class": "TWAPStrategy",
                        "module_path": "qlib.contrib.strategy.rule_strategy",
                    },
                    "inner_executor": {
                        "class": "SimulatorExecutor",
                        "module_path": "qlib.backtest.executor",
                        "kwargs": {
                            "time_per_step": "5min",
                            "generate_portfolio_metrics": True,
                        },
                    },
                },
            },
        },
    }
    portfolio_metric_dict, indicator_dict = qlib_backtest(
        executor=executor_config,
        strategy=strategy_config,
        start_time=start,
        end_time=end,
        account=float(caps.get("account") or 100_000_000),
        benchmark=cfg["market"]["benchmark"],
        exchange_kwargs={
            "freq": "1min",
            "limit_threshold": 0.095,
            "deal_price": "close",
            "open_cost": 0.0005,
            "close_cost": 0.0015,
            "min_cost": 5,
        },
    )
    out_dir = report_subdir(cfg, "nested_hf")
    analysis = {}
    for freq, pair in (portfolio_metric_dict or {}).items():
        report_normal, positions = pair
        if report_normal is not None:
            report_normal.to_pickle(out_dir / f"report_normal_{freq}.pkl")
            if "return" in report_normal.columns:
                analysis[freq] = {
                    "excess_return_without_cost": _analysis_to_dict(
                        risk_analysis(report_normal["return"] - report_normal["bench"])
                    )
                }
    result = {
        "ok": True,
        "mode": "nested_hf",
        "hf_provider": str(hf),
        "start": start,
        "end": end,
        "analysis": analysis,
        "indicators": {k: str(type(v)) for k, v in (indicator_dict or {}).items()},
        "report_dir": str(out_dir),
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    dump_json(out_dir / "summary.json", result)
    dump_json(state_path(cfg, "last_nested_hf.json"), result)
    return result


def run_nested(cfg: dict[str, Any] | None = None, *, mode: str = "auto") -> dict[str, Any]:
    cfg = cfg or load_pipeline_config()
    mode = (mode or "auto").lower()
    if mode == "hf":
        return run_nested_hf(cfg)
    if mode == "day":
        return run_nested_day(cfg)
    # auto: prefer HF when available
    if _hf_provider() is not None:
        return run_nested_hf(cfg)
    return run_nested_day(cfg)
