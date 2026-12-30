"""Load production pipeline.yaml."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from app.core.config import PROJECT_ROOT

DEFAULT_CONFIG = Path(
    os.environ.get("QLIB_STUDIO_PIPELINE_CONFIG")
    or PROJECT_ROOT / "configs" / "production" / "pipeline.yaml"
)


def load_pipeline_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    paths = raw.setdefault("paths", {})
    for key in ("signal_dir", "report_dir", "state_dir"):
        p = Path(paths.get(key, PROJECT_ROOT / "storage" / "production" / key.replace("_dir", "")))
        p.mkdir(parents=True, exist_ok=True)
        paths[key] = str(p)
    if os.environ.get("QLIB_PROVIDER_PIN"):
        from app.services.production.provider_version import apply_pin

        return apply_pin(raw)
    return raw


def signal_pred_path(cfg: dict[str, Any] | None = None) -> Path:
    cfg = cfg or load_pipeline_config()
    return Path(cfg["paths"]["signal_dir"]) / "pred_latest.pkl"


def signal_meta_path(cfg: dict[str, Any] | None = None) -> Path:
    cfg = cfg or load_pipeline_config()
    return Path(cfg["paths"]["signal_dir"]) / "pred_latest.meta.json"
