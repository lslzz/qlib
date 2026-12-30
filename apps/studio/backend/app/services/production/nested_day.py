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


def _hf_provider(cfg: dict[str, Any] | None = None) -> Path | None:
    caps = ((cfg or {}).get("capabilities") or {}).get("nested") or {}
    configured = caps.get("provider_1min")
    candidates = []
    if configured:
        candidates.append(Path(str(configured)))
    root = ((cfg or {}).get("paths") or {}).get("qlib_root")
    if root:
        candidates.extend(Path(root) / "qlib_data" / n for n in ("cn_data_1min_latest", "cn_data_1min"))
        candidates.append(Path(root) / ".qlib" / "qlib_data" / "cn_data_1min")
    found: list[tuple[str, Path]] = []
    for p in candidates:
        if p.exists() and any(p.iterdir()) and (p / "calendars").exists():
            bounds = _1min_calendar_bounds(p)
            end = bounds[1] if bounds else ""
            found.append((end, p))
    if not found:
        return None
    # Prefer the pack whose 1min calendar reaches the latest date.
    found.sort(key=lambda x: x[0], reverse=True)
    return found[0][1]


def _window(cfg: dict[str, Any], pred: pd.DataFrame) -> tuple[str, str]:
    caps = cfg.get("capabilities", {}).get("nested") or {}
    days = int(caps.get("backtest_days") or 40)
    if isinstance(pred.index, pd.MultiIndex) and "datetime" in (pred.index.names or []):
        dates = sorted({pd.Timestamp(x).normalize() for x in pred.index.get_level_values("datetime")})
        end = str(dates[-1].date())
        start = str(dates[max(0, len(dates) - days)].date())
        return start, end
    return "2025-10-01", datetime.now().strftime("%Y-%m-%d")


def _1min_calendar_bounds(hf: Path) -> tuple[str, str] | None:
    cal = hf / "calendars" / "1min.txt"
    if not cal.exists():
        # some packs use day.txt under 1min provider
        cal = hf / "calendars" / "day.txt"
    if not cal.exists():
        return None
    lines = [ln.strip() for ln in cal.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return None
    start = str(pd.Timestamp(lines[0].split()[0]).date())
    end = str(pd.Timestamp(lines[-1].split()[0]).date())
    return start, end


def _intersect_window(start: str, end: str, bounds: tuple[str, str], *, days: int) -> tuple[str, str] | None:
    lo = max(pd.Timestamp(start), pd.Timestamp(bounds[0]))
    hi = min(pd.Timestamp(end), pd.Timestamp(bounds[1]))
    if lo > hi:
        # no overlap with requested window — use last `days` of 1min coverage
        hi = pd.Timestamp(bounds[1])
        lo = hi - pd.Timedelta(days=max(days * 2, 60))
        lo = max(lo, pd.Timestamp(bounds[0]))
    if lo > hi:
        return None
    # trim to ~days trading span by moving start forward if still long
    if (hi - lo).days > days * 2:
        lo = hi - pd.Timedelta(days=days * 2)
        lo = max(lo, pd.Timestamp(bounds[0]))
    return str(lo.date()), str(hi.date())


def _signal_for_hf_window(cfg: dict[str, Any], start: str, end: str) -> pd.DataFrame:
    """Build / slice scores covering [start, end] for nested HF backtest."""
    try:
        pred = load_signal_pred(cfg)
        if isinstance(pred.index, pd.MultiIndex) and "datetime" in (pred.index.names or []):
            idx_dates = pred.index.get_level_values("datetime")
            mask = (pd.Timestamp(start) <= pd.to_datetime(idx_dates)) & (
                pd.to_datetime(idx_dates) <= pd.Timestamp(end)
            )
            sliced = pred.loc[mask]
            if len(sliced) >= 100:
                return sliced
    except FileNotFoundError:
        pass

    # Official 1min pack is ~2020-2021; production signals are recent — train a
    # dedicated LGB on day data with segments that actually cover the HF window.
    from qlib.contrib.data.handler import Alpha158
    from qlib.contrib.model.gbdt import LGBModel
    from qlib.data.dataset import DatasetH

    import qlib
    from qlib.constant import REG_CN

    from app.services.production.datasets import predict_to_frame

    # Day-only init for historical signal fit; caller must re-init day+1min afterward.
    qlib.init(provider_uri=cfg["paths"]["provider_uri"], region=REG_CN)
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    train_end = start_ts - pd.Timedelta(days=5)
    valid_end = train_end
    valid_start = valid_end - pd.Timedelta(days=120)
    train_start = valid_start - pd.Timedelta(days=365 * 3)
    # Keep chronological order
    if train_start >= valid_start:
        train_start = valid_start - pd.Timedelta(days=365)
    from app.services.production.time_contract import label_future_offsets, provider_calendar, strict_segments

    label_expr = cfg["label"]["expression"]
    label_name = cfg["label"].get("name") or "LABEL0"
    market = cfg["market"]["instruments"]
    segs = strict_segments(
        provider_calendar(cfg["paths"]["provider_uri"]),
        {
            "train": (str(train_start.date()), str((valid_start - pd.Timedelta(days=1)).date())),
            "valid": (str(valid_start.date()), str(valid_end.date())),
            "test": (str(start_ts.date()), str(end_ts.date())),
        },
        max_future=label_future_offsets(label_expr)[1],
    )["effective"]
    handler = Alpha158(
        instruments=market,
        start_time=segs["train"][0],
        end_time=str(end_ts.date()),
        fit_start_time=segs["train"][0],
        fit_end_time=segs["train"][1],
        label=([label_expr], [label_name]),
    )
    dataset = DatasetH(handler=handler, segments={k: tuple(v) for k, v in segs.items()})
    model = LGBModel(
        loss="mse",
        learning_rate=0.05,
        max_depth=6,
        num_leaves=64,
        num_threads=4,
        lambda_l1=50,
        lambda_l2=50,
        colsample_bytree=0.8,
        subsample=0.8,
    )
    model.fit(dataset)
    out = predict_to_frame(model, dataset)
    if out is None or out.empty:
        raise RuntimeError(f"HF signal empty for window {start}..{end}")
    return out


def _analysis_to_dict(analysis: Any) -> Any:
    if isinstance(analysis, pd.DataFrame):
        # Timestamp columns/index break json.dumps keys
        out = analysis.copy()
        out.index = out.index.map(lambda x: str(x))
        out.columns = [str(c) for c in out.columns]
        return out.to_dict()
    if isinstance(analysis, pd.Series):
        return {str(k): (None if pd.isna(v) else v) for k, v in analysis.items()}
    if isinstance(analysis, dict):
        return {str(k): _analysis_to_dict(v) for k, v in analysis.items()}
    if isinstance(analysis, (list, tuple)):
        return [_analysis_to_dict(x) for x in analysis]
    if hasattr(analysis, "item") and callable(analysis.item):
        try:
            return analysis.item()
        except Exception:
            return str(analysis)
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
        "hf_available": _hf_provider(cfg) is not None,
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
    hf = _hf_provider(cfg)
    if hf is None:
        return {
            "ok": False,
            "reason": "cn_data_1min_missing",
            "fallback": "use nested_day",
            "hint": "Place 1min qlib data at /data/ai/qlib/qlib_data/cn_data_1min then re-run.",
        }

    day_uri = cfg["paths"]["provider_uri"]
    import qlib
    from qlib.constant import REG_CN
    from qlib.backtest import backtest as qlib_backtest
    from qlib.contrib.evaluate import risk_analysis

    caps = cfg.get("capabilities", {}).get("nested") or {}
    days = int(caps.get("backtest_days") or 40)
    bounds = _1min_calendar_bounds(hf)
    if bounds is None:
        return {"ok": False, "reason": "1min_calendar_missing", "hf_provider": str(hf)}

    # Prefer last N days of production signal, then clamp to 1min coverage.
    try:
        # day-only is enough to read pickle signal meta/index
        from app.services.production.common import ensure_qlib

        ensure_qlib(cfg)
        prod_pred = load_signal_pred(cfg)
        req_start, req_end = _window(cfg, prod_pred)
    except Exception:
        req_start, req_end = bounds[0], bounds[1]
    window = _intersect_window(req_start, req_end, bounds, days=days)
    if window is None:
        return {
            "ok": False,
            "reason": "no_overlap_1min_calendar",
            "hf_bounds": {"start": bounds[0], "end": bounds[1]},
            "requested": {"start": req_start, "end": req_end},
        }
    start, end = window
    # Fit historical day signal BEFORE activating day+1min (avoids recorder re-init).
    pred = _signal_for_hf_window(cfg, start, end)
    if pred is None or pred.empty:
        return {"ok": False, "reason": "empty_hf_signal", "start": start, "end": end}
    try:
        from qlib.workflow import R

        R.end_exp()
    except Exception:
        pass
    qlib.init(provider_uri={"day": day_uri, "1min": str(hf)}, region=REG_CN)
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
    freqs_present = []
    for freq, pair in (portfolio_metric_dict or {}).items():
        report_normal, positions = pair
        freqs_present.append(str(freq))
        if report_normal is not None:
            report_normal.to_pickle(out_dir / f"report_normal_{freq}.pkl")
            if "return" in report_normal.columns:
                analysis[freq] = {
                    "excess_return_without_cost": _analysis_to_dict(
                        risk_analysis(report_normal["return"] - report_normal["bench"], freq=freq)
                    )
                }
                if "cost" in report_normal.columns:
                    analysis[freq]["excess_return_with_cost"] = _analysis_to_dict(
                        risk_analysis(
                            report_normal["return"] - report_normal["bench"] - report_normal["cost"],
                            freq=freq,
                        )
                    )
    result = {
        "ok": True,
        "mode": "nested_hf",
        "hf_provider": str(hf),
        "hf_bounds": {"start": bounds[0], "end": bounds[1]},
        "start": start,
        "end": end,
        "signal_rows": int(len(pred)),
        "freqs": freqs_present,
        "analysis": analysis,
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
    }
    dump_json(out_dir / "summary.json", result)
    dump_json(state_path(cfg, "last_nested_hf.json"), result)
    dump_json(state_path(cfg, "last_nested.json"), result)
    return result


def run_nested(cfg: dict[str, Any] | None = None, *, mode: str = "auto") -> dict[str, Any]:
    cfg = cfg or load_pipeline_config()
    mode = (mode or "auto").lower()
    if mode == "hf":
        return run_nested_hf(cfg)
    if mode == "day":
        return run_nested_day(cfg)
    # auto: prefer HF when available
    if _hf_provider(cfg) is not None:
        return run_nested_hf(cfg)
    return run_nested_day(cfg)
