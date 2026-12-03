"""Capability #5: model feature-importance interpreter."""

from __future__ import annotations

import pickle
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from app.services.production.common import dump_json, ensure_qlib, report_subdir, state_path
from app.services.production.config import load_pipeline_config
from app.services.production.datasets import build_handler_dataset


def _load_model(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)


def run_interpret(cfg: dict[str, Any] | None = None, *, model_name: str | None = None) -> dict[str, Any]:
    """Compute get_feature_importance for saved production models (or retrain LGB)."""
    cfg = cfg or load_pipeline_config()
    ensure_qlib(cfg)

    model_dir = Path(cfg["paths"]["signal_dir"]) / "models"
    names = [model_name] if model_name else None
    if names is None:
        names = [p.stem for p in model_dir.glob("*.pkl")]
    if not names:
        # train a fresh LGB for interpretation
        from qlib.contrib.model.gbdt import LGBModel

        built = build_handler_dataset(cfg)
        model = LGBModel(
            loss="mse",
            learning_rate=0.05,
            max_depth=8,
            num_leaves=128,
            num_threads=8,
            lambda_l1=50,
            lambda_l2=50,
        )
        model.fit(built["dataset"])
        model_dir.mkdir(parents=True, exist_ok=True)
        with (model_dir / "lightgbm.pkl").open("wb") as f:
            pickle.dump(model, f)
        names = ["lightgbm"]

    out_dir = report_subdir(cfg, "interpret")
    results: dict[str, Any] = {}
    for name in names:
        path = model_dir / f"{name}.pkl"
        if not path.exists():
            results[name] = {"ok": False, "reason": "missing_model"}
            continue
        model = _load_model(path)
        if not hasattr(model, "get_feature_importance"):
            results[name] = {"ok": False, "reason": "no_get_feature_importance"}
            continue
        fi = model.get_feature_importance()
        if isinstance(fi, pd.Series):
            fi_df = fi.sort_values(ascending=False).rename("importance").to_frame()
        elif isinstance(fi, pd.DataFrame):
            fi_df = fi.copy()
        else:
            fi_df = pd.Series(fi).sort_values(ascending=False).rename("importance").to_frame()
        fi_path = out_dir / f"{name}_feature_importance.csv"
        fi_df.to_csv(fi_path)
        top = fi_df.head(30)
        results[name] = {
            "ok": True,
            "n_features": int(len(fi_df)),
            "top30": top.reset_index().values.tolist()
            if "importance" in top.columns
            else top.head(30).to_dict(),
            "csv": str(fi_path),
        }

    summary = {
        "ok": True,
        "models": results,
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    dump_json(out_dir / "summary.json", summary)
    dump_json(state_path(cfg, "last_interpret.json"), summary)
    return summary
