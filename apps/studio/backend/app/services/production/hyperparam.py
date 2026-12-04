"""Capability #4: Optuna hyperparameter search for LGB on Alpha158/360."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from app.services.production.common import dump_json, ensure_qlib, report_subdir, state_path
from app.services.production.config import load_pipeline_config
from app.services.production.datasets import build_handler_dataset


def run_hyperparam(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_pipeline_config()
    ensure_qlib(cfg)
    import optuna
    from qlib.contrib.model.gbdt import LGBModel

    caps = cfg.get("capabilities", {}).get("hyperparam") or {}
    n_trials = int(caps.get("n_trials") or 20)
    dataset_kind = caps.get("dataset") or (cfg.get("capabilities") or {}).get("dataset") or "Alpha158"
    timeout = caps.get("timeout_sec")

    built = build_handler_dataset(cfg, dataset_kind=dataset_kind)
    dataset = built["dataset"]
    study_name = caps.get("study_name") or f"studio_lgb_{dataset_kind}"
    storage = caps.get("storage")  # e.g. sqlite:////... optional
    if storage:
        study = optuna.create_study(study_name=study_name, storage=storage, load_if_exists=True, direction="minimize")
    else:
        study = optuna.create_study(study_name=study_name, direction="minimize")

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
        # LightGBM record_evaluation → {"valid": {"l2": [..]}}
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
        "n_trials": len(study.trials),
        "n_trials_requested": n_trials,
        "trial_status": dict(status_counts),
        "n_complete": int(status_counts.get("COMPLETE", 0)),
        "best_value": study.best_value,
        "best_params": study.best_params,
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    out_dir = report_subdir(cfg, "hyperparam")
    dump_json(out_dir / "best.json", best)
    dump_json(state_path(cfg, "last_hyperparam.json"), best)
    # also write suggested overlay for ensemble lightgbm kwargs
    dump_json(out_dir / "suggested_lgb_kwargs.json", {"kwargs": best["best_params"]})
    return best
