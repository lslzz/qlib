"""Capability #1: Rolling OnlineManager + RollingStrategy + TrainerR (no Mongo).

Mirrors examples/online_srv/rolling_online_management.py but uses TrainerR
so Studio can run without a Mongo TaskManager.
"""

from __future__ import annotations

import pickle
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from app.services.production.common import dump_json, ensure_qlib, report_subdir, state_path
from app.services.production.config import load_pipeline_config, signal_meta_path, signal_pred_path
from app.services.production.time_contract import (
    PROTOCOL,
    label_future_offsets,
    provider_calendar,
    strict_segments,
    strict_trunc_days,
)
from app.services.production.universe import filter_pred_tradeable


def _manager_path(cfg: dict[str, Any]) -> Path:
    return state_path(cfg, "rolling_online_manager.pkl")


def _build_rolling_task(cfg: dict[str, Any], end: str) -> dict[str, Any]:
    from app.services.production.factor_promote import load_extra_features
    from app.services.production.hyperparam import load_applied_lgb_kwargs

    caps = cfg.get("capabilities", {}).get("rolling_online") or {}
    segs = caps.get("segments") or cfg["segments"]
    train = tuple(segs["train"] if isinstance(segs["train"], (list, tuple)) else segs["train"])
    valid = tuple(segs["valid"])
    test_start = segs.get("test_start") or segs.get("test", ["2025-01-01"])[0]
    if isinstance(test_start, (list, tuple)):
        test = (test_start[0], end)
    else:
        test = (test_start, end)
    label_expr = cfg["label"]["expression"]
    contract = strict_segments(
        provider_calendar(cfg["paths"]["provider_uri"]),
        {"train": train, "valid": valid, "test": test},
        max_future=label_future_offsets(label_expr)[1],
    )
    train, valid, test = (tuple(contract["effective"][k]) for k in ("train", "valid", "test"))
    handler_start = train[0]
    label_name = cfg["label"].get("name") or "LABEL0"
    market = (cfg.get("market") or {}).get("train_instruments") or cfg["market"]["instruments"]
    lgb_kwargs = {
        "loss": "mse",
        "learning_rate": 0.05,
        "max_depth": 8,
        "num_leaves": 128,
        "num_threads": 8,
        "lambda_l1": 50,
        "lambda_l2": 50,
        "colsample_bytree": 0.8,
        "subsample": 0.8,
    }
    lgb_kwargs.update(load_applied_lgb_kwargs(cfg))
    model_conf = caps.get("model") or {
        "class": "LGBModel",
        "module_path": "qlib.contrib.model.gbdt",
        "kwargs": lgb_kwargs,
    }
    extras = load_extra_features(cfg)
    if extras:
        handler_conf: dict[str, Any] = {
            "class": "Alpha158Promoted",
            "module_path": "app.services.production.handlers",
            "kwargs": {
                "start_time": handler_start,
                "end_time": end,
                "fit_start_time": train[0],
                "fit_end_time": train[1],
                "instruments": market,
                "label": ([label_expr], [label_name]),
                "extra_features": extras,
            },
        }
    else:
        handler_conf = {
            "class": caps.get("handler_class") or "Alpha158",
            "module_path": "qlib.contrib.data.handler",
            "kwargs": {
                "start_time": handler_start,
                "end_time": end,
                "fit_start_time": train[0],
                "fit_end_time": train[1],
                "instruments": market,
                "label": ([label_expr], [label_name]),
            },
        }
    return {
        "model": model_conf,
        "dataset": {
            "class": "DatasetH",
            "module_path": "qlib.data.dataset",
            "kwargs": {
                "handler": handler_conf,
                "segments": {"train": train, "valid": valid, "test": test},
            },
        },
        "record": [
            {
                "class": "SignalRecord",
                "module_path": "qlib.workflow.record_temp",
                "kwargs": {"dataset": "<DATASET>", "model": "<MODEL>"},
            },
            {"class": "SigAnaRecord", "module_path": "qlib.workflow.record_temp"},
        ],
    }


def _make_manager(cfg: dict[str, Any], end: str):
    from qlib.model.trainer import TrainerR
    from qlib.workflow.online.manager import OnlineManager
    from qlib.workflow.online.strategy import RollingStrategy
    from qlib.workflow.task.gen import RollingGen

    caps = cfg.get("capabilities", {}).get("rolling_online") or {}
    rolling_step = int(caps.get("rolling_step") or 40)
    exp_name = caps.get("experiment_name") or "studio_rolling_online"
    task = _build_rolling_task(cfg, end)
    # The template is already strict train->valid->test; RollingGen shifts segments by whole
    # sessions, and trunc_days re-guards valid/train against each new test window.
    strategy = RollingStrategy(
        exp_name,
        task,
        RollingGen(
            step=rolling_step,
            rtype=RollingGen.ROLL_SD,
            trunc_days=strict_trunc_days(cfg["label"]["expression"]),
        ),
        trusted=True,
    )
    trainer = TrainerR(experiment_name=exp_name)
    manager = OnlineManager([strategy], trainer=trainer)
    manager.studio_time_contract = _manager_contract_id(cfg)
    return manager, exp_name, rolling_step, task


def _manager_contract_id(cfg: dict[str, Any]) -> dict[str, str]:
    return {"protocol": PROTOCOL, "label": str(cfg["label"]["expression"])}


def first_train(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_pipeline_config()
    ensure_qlib(cfg)
    from qlib.data import D

    end = str(pd.Timestamp(D.calendar(start_time="2020-01-01", end_time="2099-01-01")[-1]).date())
    manager, exp_name, rolling_step, task = _make_manager(cfg, end)
    manager.first_train()
    # first_train does not prepare signals; mirror OnlineManager.routine's last step
    prepare_error = None
    try:
        manager.prepare_signals()
    except Exception as e:
        prepare_error = str(e)
    signals = manager.get_signals()
    if signals is None:
        try:
            signals = manager.get_collector()()
        except Exception as e:
            prepare_error = prepare_error or str(e)
            signals = None
    path = _manager_path(cfg)
    manager.to_pickle(str(path))
    published = _publish_signals(cfg, signals, source="rolling_online.first_train")
    out = {
        "ok": bool(published.get("ok")),
        "action": "first_train",
        "experiment_name": exp_name,
        "rolling_step": rolling_step,
        "calendar_end": end,
        "manager_path": str(path),
        "published": published,
        "prepare_error": prepare_error,
        "task_segments": task["dataset"]["kwargs"]["segments"],
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    dump_json(state_path(cfg, "last_rolling_online.json"), out)
    return out


def routine(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_pipeline_config()
    ensure_qlib(cfg)
    from qlib.workflow.online.manager import OnlineManager

    path = _manager_path(cfg)
    if not path.exists():
        return first_train(cfg)
    manager = OnlineManager.load(str(path))
    found = getattr(manager, "studio_time_contract", None)
    expected = _manager_contract_id(cfg)
    if found != expected:
        # Rolling tasks derive from the pickled strategy's template/RollingGen, so a manager
        # built under another label or protocol would keep generating leaky windows.
        out = {
            "ok": False,
            "action": "routine",
            "error": "time_contract_mismatch: rebuild with rolling-online mode=first",
            "manager_path": str(path),
            "found_contract": found,
            "expected_contract": expected,
            "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        dump_json(state_path(cfg, "last_rolling_online.json"), out)
        return out
    manager.routine()
    prepare_error = None
    signals = manager.get_signals()
    if signals is None:
        try:
            manager.prepare_signals()
            signals = manager.get_signals()
        except Exception as e:
            prepare_error = str(e)
            try:
                signals = manager.get_collector()()
            except Exception as e2:
                prepare_error = f"{prepare_error}; {e2}"
                signals = None
    manager.signals = _dedupe_signals(manager.signals)
    signals = _dedupe_signals(signals)
    manager.to_pickle(str(path))
    published = _publish_signals(cfg, signals, source="rolling_online.routine")
    out = {
        "ok": bool(published.get("ok")),
        "action": "routine",
        "manager_path": str(path),
        "published": published,
        "prepare_error": prepare_error,
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    dump_json(state_path(cfg, "last_rolling_online.json"), out)
    return out


def _dedupe_signals(signals: Any) -> Any:
    """qlib OnlineManager.prepare_signals appends `signals.loc[old_max:]`, re-adding the
    previous last day on every routine; keep the newer copy."""
    if isinstance(signals, (pd.Series, pd.DataFrame)) and signals.index.has_duplicates:
        return signals[~signals.index.duplicated(keep="last")]
    return signals


def _publish_signals(cfg: dict[str, Any], signals: Any, *, source: str) -> dict[str, Any]:
    """Persist OnlineManager signals into production signal dir when available."""
    if signals is None:
        return {"ok": False, "reason": "empty_signals"}
    if isinstance(signals, dict):
        # collector may return dict of name -> pred
        frames = []
        for v in signals.values():
            if isinstance(v, pd.Series):
                frames.append(v.to_frame(name="score"))
            elif isinstance(v, pd.DataFrame):
                df = v.copy()
                if "score" not in df.columns:
                    num = df.select_dtypes("number").columns
                    if len(num) == 0:
                        continue
                    df = df.rename(columns={num[0]: "score"})
                frames.append(df[["score"]])
        if not frames:
            return {"ok": False, "reason": "no_frame_in_dict"}
        pred = frames[0]
        for f in frames[1:]:
            pred = pred.join(f, how="outer", rsuffix="_x")
            # average overlapping score columns
            cols = [c for c in pred.columns if c == "score" or c.startswith("score")]
            pred = pred[cols].mean(axis=1).to_frame(name="score")
    elif isinstance(signals, pd.Series):
        pred = signals.to_frame(name="score")
    elif isinstance(signals, pd.DataFrame):
        pred = signals.copy()
        if "score" not in pred.columns:
            num = pred.select_dtypes("number").columns
            pred = pred.rename(columns={num[0]: "score"})
        pred = pred[["score"]]
    else:
        return {"ok": False, "reason": f"unsupported_type:{type(signals)}"}

    pred = _dedupe_signals(pred).sort_index()
    out = signal_pred_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    rolling_path = out.parent / "pred_rolling.pkl"
    with rolling_path.open("wb") as f:
        pickle.dump(pred, f)
    tradeable = filter_pred_tradeable(pred, cfg)
    # Keep production champion intact; rolling is a gated challenger candidate.
    publish_live = not out.exists()
    if publish_live:
        with out.open("wb") as f:
            pickle.dump(pred, f)
        with (out.parent / "pred_tradeable.pkl").open("wb") as f:
            pickle.dump(tradeable, f)
    asof = None
    if isinstance(pred.index, pd.MultiIndex) and "datetime" in (pred.index.names or []):
        asof = str(pd.Timestamp(pred.index.get_level_values("datetime").max()).date())
    meta = {
        "published_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "asof": asof,
        "source": source,
        "n_rows": int(len(pred)),
        "n_tradeable_rows": int(len(tradeable)),
        "signal_path": str(out if publish_live else rolling_path),
        "candidate_path": str(rolling_path),
        "published_live": publish_live,
    }
    if publish_live:
        signal_meta_path(cfg).write_text(
            __import__("json").dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    # keep a rolling-specific copy
    rdir = report_subdir(cfg, "rolling_online")
    with (rdir / "signals.pkl").open("wb") as f:
        pickle.dump(pred, f)
    dump_json(rdir / "meta.json", meta)
    return {"ok": True, **meta}


def run_rolling_online(cfg: dict[str, Any] | None = None, *, mode: str = "auto") -> dict[str, Any]:
    """auto: routine if manager exists else first_train; first|routine explicit."""
    cfg = cfg or load_pipeline_config()
    mode = (mode or "auto").lower()
    if mode == "first":
        return first_train(cfg)
    if mode == "routine":
        return routine(cfg)
    if _manager_path(cfg).exists():
        return routine(cfg)
    return first_train(cfg)
