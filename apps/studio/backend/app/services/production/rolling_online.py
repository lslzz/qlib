"""Capability #1: Rolling OnlineManager + RollingStrategy + TrainerR (no Mongo).

Mirrors examples/online_srv/rolling_online_management.py but uses TrainerR
so Studio can run without a Mongo TaskManager.
"""

from __future__ import annotations

import json
import os
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from app.services.production.common import dump_json, ensure_qlib, state_path
from app.services.production.config import load_pipeline_config
from app.services.production.research_store import root
from app.services.production.time_contract import (
    PROTOCOL,
    enforce_tasks_strict,
    label_future_offsets,
    provider_calendar,
    strict_segments,
    strict_trunc_days,
)
from app.services.production.universe import filter_pred_tradeable


def research_dir(cfg: dict[str, Any]) -> Path:
    """Exclusive area for rolling experiments; legacy production files stay untouched."""
    return root(cfg) / "rolling"


def _manager_path(cfg: dict[str, Any]) -> Path:
    return research_dir(cfg) / "manager.pkl"


def signal_path(cfg: dict[str, Any]) -> Path:
    return research_dir(cfg) / "pred.pkl"


def _save_manager(manager: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    manager.to_pickle(str(tmp))
    if path.exists():
        os.replace(path, path.with_suffix(".prev.pkl"))
    os.replace(tmp, path)


class StrictRollingHook:
    """Enforce every label boundary and fit window on each generated task."""

    def __init__(self, max_future: int, tasks_log: str | None = None):
        self.max_future = int(max_future)
        self.tasks_log = tasks_log

    def __call__(self, task: dict[str, Any], rg: Any) -> None:
        from qlib.workflow.task.gen import handler_mod

        handler_mod(task, rg)
        cal = [str(pd.Timestamp(d).date()) for d in rg.ta.cals]
        enforce_tasks_strict(cal, [task], max_future=self.max_future)
        ds = task["dataset"]["kwargs"]
        segs = ds["segments"]
        h = ds["handler"]["kwargs"]
        h["fit_start_time"], h["fit_end_time"] = segs["train"]
        if h.get("start_time") is not None and pd.Timestamp(h["start_time"]) > segs["train"][0]:
            h["start_time"] = segs["train"][0]
        if self.tasks_log:
            Path(self.tasks_log).parent.mkdir(parents=True, exist_ok=True)
            with open(self.tasks_log, "a", encoding="utf-8") as f:
                f.write(json.dumps({k: [str(pd.Timestamp(x).date()) if x is not None else None for x in v]
                                    for k, v in {**segs, "fit": segs["train"]}.items()}) + "\n")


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
    # A fresh experiment so earlier legacy or superseded tasks are never collected into this one.
    exp_name = f"{caps.get('experiment_name') or 'studio_rolling_online'}_strict_{datetime.now():%Y%m%d%H%M%S}"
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
            ds_extra_mod_func=StrictRollingHook(label_future_offsets(cfg["label"]["expression"])[1],
                                                str(research_dir(cfg) / "tasks.jsonl")),
        ),
        trusted=True,
    )
    trainer = TrainerR(experiment_name=exp_name)
    manager = OnlineManager([strategy], trainer=trainer)
    manager.studio_time_contract = _manager_contract_id(cfg)
    return manager, exp_name, rolling_step, task


def _manager_contract_id(cfg: dict[str, Any]) -> dict[str, str]:
    return {"protocol": PROTOCOL, "label": str(cfg["label"]["expression"]), "hook": "strict_rolling_v1"}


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
    _save_manager(manager, path)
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
        out = {"ok": False, "action": "routine", "error": "no_manager: run rolling-online first",
               "manager_path": str(path), "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
        dump_json(state_path(cfg, "last_rolling_online.json"), out)
        return out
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
    _save_manager(manager, path)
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
    """Persist OnlineManager signals as a research candidate."""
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
    rolling_path = signal_path(cfg)
    rolling_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = rolling_path.with_name(f".pred.tmp-{os.getpid()}")
    with tmp.open("wb") as f:
        pickle.dump(pred, f)
    os.replace(tmp, rolling_path)
    tradeable = filter_pred_tradeable(pred, cfg)
    asof = None
    if isinstance(pred.index, pd.MultiIndex) and "datetime" in (pred.index.names or []):
        asof = str(pd.Timestamp(pred.index.get_level_values("datetime").max()).date())
    # Rolling output never goes live directly, even with no live release yet: it has
    # no pinned models the daily update could continue from.
    meta = {
        "published_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "asof": asof,
        "source": source,
        "n_rows": int(len(pred)),
        "n_tradeable_rows": int(len(tradeable)),
        "signal_path": str(rolling_path),
        "candidate_path": str(rolling_path),
        "published_live": False,
    }
    dump_json(rolling_path.parent / "meta.json", {**meta, "usage": "research_candidate"})
    return {"ok": True, **meta}


def run_rolling_online(cfg: dict[str, Any] | None = None, *, mode: str = "auto") -> dict[str, Any]:
    """auto|routine: resume an existing manager; first: start a new one explicitly."""
    import fcntl

    cfg = cfg or load_pipeline_config()
    mode = (mode or "auto").lower()
    if mode not in ("auto", "first", "routine"):
        raise ValueError(f"unknown rolling mode: {mode}")
    if not ((cfg.get("capabilities") or {}).get("rolling_online") or {}).get("enabled", True):
        out = {"ok": False, "skipped": True, "reason": "rolling_online_disabled"}
        dump_json(state_path(cfg, "last_rolling_online.json"), out)
        return out
    research_dir(cfg).mkdir(parents=True, exist_ok=True)
    with (research_dir(cfg) / ".lock").open("a") as lk:
        try:
            fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"ok": False, "status": "busy", "reason": "rolling_online_running"}
        return first_train(cfg) if mode == "first" else routine(cfg)


def restore_previous_manager(cfg: dict[str, Any]) -> dict[str, Any]:
    """Swap the previous research manager back in."""
    path = _manager_path(cfg)
    prev = path.with_suffix(".prev.pkl")
    if not prev.is_file():
        return {"ok": False, "reason": "no_previous_manager"}
    tmp = path.with_suffix(".swap.pkl")
    if path.exists():
        os.replace(path, tmp)
        os.replace(prev, path)
        os.replace(tmp, prev)
    else:
        os.replace(prev, path)
    return {"ok": True, "manager_path": str(path)}
