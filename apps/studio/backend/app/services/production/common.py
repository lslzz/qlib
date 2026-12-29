"""Shared helpers for production capability modules."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def ensure_qlib(cfg: dict[str, Any], provider_uri: str | dict | None = None) -> None:
    import os

    import qlib
    from qlib.constant import REG_CN

    mlflow_uri = (cfg.get("paths") or {}).get("mlflow_uri")
    if mlflow_uri:
        os.environ["MLFLOW_TRACKING_URI"] = str(mlflow_uri)
        if cfg.get("research_run"):
            from qlib.config import C

            os.environ["QLIB_MLFLOW_URI"] = str(mlflow_uri)
            # Qlib ignores MLFLOW_TRACKING_URI and resets its defaults on every init().
            C.__dict__["_default_config"]["exp_manager"]["kwargs"]["uri"] = str(mlflow_uri)

    uri = provider_uri if provider_uri is not None else cfg["paths"]["provider_uri"]
    init_kwargs: dict[str, Any] = {"provider_uri": uri, "region": REG_CN}
    kernels = os.environ.get("STUDIO_QLIB_KERNELS")
    if kernels:
        init_kwargs["kernels"] = max(1, int(kernels))
    mem_cache = os.environ.get("STUDIO_QLIB_MEM_CACHE")
    if mem_cache:
        init_kwargs["mem_cache_size_limit"] = int(mem_cache)
    qlib.init(**init_kwargs)


def calendar_end(provider_uri: str, start: str = "2020-01-01") -> str:
    from qlib.data import D

    cal = D.calendar(start_time=start, end_time="2099-01-01")
    if len(cal) == 0:
        raise RuntimeError("empty calendar")
    return str(pd.Timestamp(cal[-1]).date())


def report_subdir(cfg: dict[str, Any], name: str) -> Path:
    p = Path(cfg["paths"]["report_dir"]) / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def state_path(cfg: dict[str, Any], name: str) -> Path:
    p = Path(cfg["paths"]["state_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p / name


def dump_json(path: Path, obj: Any) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def load_signal_pred(cfg: dict[str, Any]) -> pd.DataFrame:
    import pickle

    from app.services.production.publication import current_signal_paths

    path = current_signal_paths(cfg)["pred"]
    if not path.exists():
        raise FileNotFoundError(f"missing production signal: {path}")
    with path.open("rb") as f:
        pred = pickle.load(f)
    if isinstance(pred, pd.Series):
        return pred.to_frame(name="score")
    if isinstance(pred, pd.DataFrame):
        if "score" not in pred.columns:
            num = pred.select_dtypes("number").columns
            pred = pred.rename(columns={num[0]: "score"})
        return pred[["score"]]
    raise TypeError(type(pred))
