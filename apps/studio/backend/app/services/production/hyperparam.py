"""Capability #4: Optuna hyperparameter search for LGB on Alpha158/360."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from app.services.production.common import dump_json, ensure_qlib, report_subdir, state_path
from app.services.production.config import load_pipeline_config
from app.services.production.datasets import build_handler_dataset

LGB_OVERLAY_KEYS = (
    "colsample_bytree",
    "learning_rate",
    "subsample",
    "lambda_l1",
    "lambda_l2",
    "max_depth",
    "num_leaves",
)


def load_applied_lgb_kwargs(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_pipeline_config()
    from app.services.production.research_store import locate

    path = locate(cfg, "state_dir", "applied_lgb_kwargs.json")
    if not path.exists():
        return {}
    try:
        import json

        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    kwargs = raw.get("kwargs") if isinstance(raw, dict) else None
    return dict(kwargs) if isinstance(kwargs, dict) else {}


def apply_best_hyperparams(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Persist Optuna best LGB params so daily train / rolling actually use them."""
    import json

    cfg = cfg or load_pipeline_config()
    from app.services.production.research_store import locate

    src = locate(cfg, "state_dir", "last_hyperparam.json")
    if not src.exists():
        return {"ok": False, "skipped": True, "reason": "no_last_hyperparam"}
    try:
        best = json.loads(src.read_text(encoding="utf-8"))
    except Exception as e:
        return {"ok": False, "error": str(e)}
    params = dict(best.get("best_params") or {})
    if not params:
        return {"ok": False, "skipped": True, "reason": "no_best_params"}
    caps = (cfg.get("capabilities") or {}).get("hyperparam") or {}
    kwargs: dict[str, Any] = {"loss": "mse", "num_threads": int(caps.get("num_threads") or 8)}
    for key in LGB_OVERLAY_KEYS:
        if key in params:
            kwargs[key] = params[key]
    payload = {
        "ok": True,
        "applied_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_finished_at": best.get("finished_at"),
        "best_value": best.get("best_value"),
        "objective": best.get("objective"),
        "kwargs": kwargs,
    }
    dump_json(state_path(cfg, "applied_lgb_kwargs.json"), payload)
    dump_json(report_subdir(cfg, "hyperparam") / "applied_lgb_kwargs.json", payload)
    return payload


def _valid_icir(model, dataset) -> float:
    """ICIR on the validation segment using real labels (production accuracy objective)."""
    from qlib.data.dataset.handler import DataHandlerLP

    pred = model.predict(dataset, segment="valid")
    if pred is None or len(pred) == 0:
        return float("-inf")
    label = dataset.prepare("valid", col_set="label", data_key=DataHandlerLP.DK_L)
    if isinstance(label, pd.DataFrame):
        label = label.iloc[:, 0]
    aligned = pred.align(label, join="inner")
    score, lab = aligned[0], aligned[1]
    df = pd.DataFrame({"score": score, "label": lab}).dropna()
    if not isinstance(df.index, pd.MultiIndex) or len(df) < 50:
        return float("-inf")
    ics: list[float] = []
    for _, g in df.groupby(level="datetime"):
        if len(g) < 5:
            continue
        c = g["score"].corr(g["label"])
        if pd.notna(c):
            ics.append(float(c))
    if len(ics) < 10:
        return float("-inf")
    s = pd.Series(ics)
    std = float(s.std(ddof=1))
    if not std > 1e-12:
        return float("-inf")
    return float(s.mean() / std)


def run_hyperparam(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_pipeline_config()
    ensure_qlib(cfg)
    import optuna
    from qlib.contrib.model.gbdt import LGBModel

    caps = cfg.get("capabilities", {}).get("hyperparam") or {}
    n_trials = int(caps.get("n_trials") or 20)
    dataset_kind = caps.get("dataset") or (cfg.get("capabilities") or {}).get("dataset") or "Alpha158"
    timeout = caps.get("timeout_sec")
    objective_name = str(caps.get("objective") or "icir").strip().lower()
    maximize = objective_name in {"icir", "rank_icir", "maximize_icir"}
    direction = "maximize" if maximize else "minimize"

    built = build_handler_dataset(cfg, dataset_kind=dataset_kind)
    dataset = built["dataset"]
    study_name = caps.get("study_name") or f"studio_lgb_{dataset_kind}_{objective_name}"
    storage = caps.get("storage")  # e.g. sqlite:////... optional
    manifest = built.get("task_manifest") or {}
    if storage and manifest.get("cache_key"):
        # Trials from another data, label or feature identity are never resumed.
        study_name = f"{study_name}_{manifest['cache_key']}"
    if storage:
        study = optuna.create_study(
            study_name=study_name, storage=storage, load_if_exists=True, direction=direction
        )
    else:
        study = optuna.create_study(study_name=study_name, direction=direction)

    def objective(trial: "optuna.Trial") -> float:
        kwargs = {
            "loss": "mse",
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "lambda_l1": trial.suggest_float("lambda_l1", 1e-2, 200.0, log=True),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-2, 200.0, log=True),
            "max_depth": trial.suggest_int("max_depth", 4, 10),
            "num_leaves": trial.suggest_int("num_leaves", 16, 256),
            "num_threads": int(caps.get("num_threads") or 8),
        }
        evals_result: dict = {}
        model = LGBModel(**kwargs)
        model.fit(dataset, evals_result=evals_result)
        if maximize:
            icir = _valid_icir(model, dataset)
            trial.set_user_attr("valid_icir", icir)
            return icir

        # Legacy MSE path (min valid l2).
        valid = evals_result.get("valid") or evals_result.get("valid_l") or {}
        series = None
        if isinstance(valid, dict):
            for v in valid.values():
                if isinstance(v, (list, tuple)) and v:
                    series = v
                    break
        elif isinstance(valid, (list, tuple)) and valid:
            series = [x for x in valid if isinstance(x, (int, float))]
        if not series:
            for v in evals_result.values():
                if isinstance(v, dict):
                    for vv in v.values():
                        if isinstance(vv, (list, tuple)) and vv and isinstance(vv[0], (int, float)):
                            series = vv
                            break
                if series:
                    break
        if not series:
            return 1e9
        return float(min(series))

    optimize_kwargs: dict[str, Any] = {"n_trials": n_trials}
    if timeout:
        optimize_kwargs["timeout"] = int(timeout)
    study.optimize(objective, **optimize_kwargs)

    from collections import Counter

    status_counts = Counter(t.state.name for t in study.trials)
    best = {
        "study_name": study_name,
        "dataset": dataset_kind,
        "objective": objective_name,
        "direction": direction,
        "n_trials": len(study.trials),
        "n_trials_requested": n_trials,
        "trial_status": dict(status_counts),
        "n_complete": int(status_counts.get("COMPLETE", 0)),
        "best_value": study.best_value if study.best_trial else None,
        "best_params": study.best_params if study.best_trial else {},
        "segments": built.get("segments"), "time_contract": built.get("time_contract"),
        "task_key": manifest.get("cache_key"),
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    out_dir = report_subdir(cfg, "hyperparam")
    dump_json(out_dir / "best.json", best)
    dump_json(state_path(cfg, "last_hyperparam.json"), best)
    dump_json(out_dir / "suggested_lgb_kwargs.json", {"kwargs": best["best_params"]})
    best["applied"] = apply_best_hyperparams(cfg)
    dump_json(state_path(cfg, "last_hyperparam.json"), best)
    return best
