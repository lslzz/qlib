"""Load production pipeline.yaml."""

from __future__ import annotations

import math
import os
from numbers import Real
from pathlib import Path
from typing import Any

import yaml

from app.core.config import PROJECT_ROOT

DEFAULT_CONFIG = Path(
    os.environ.get("QLIB_STUDIO_PIPELINE_CONFIG")
    or PROJECT_ROOT / "configs" / "production" / "pipeline.yaml"
)


COVERAGE_KEYS = ("min_member_coverage", "min_pool_coverage")


class ConfigError(ValueError):
    pass


def coverage_floors(cfg: dict[str, Any]) -> dict[str, float | None]:
    """Each coverage floor on its own: a finite number in (0, 1], or None when unset."""
    ens = cfg.get("ensemble")
    if ens is None:
        ens = {}
    if not isinstance(ens, dict):
        raise ConfigError(f"ensemble must be a mapping, got {type(ens).__name__}")
    out: dict[str, float | None] = {}
    for key in COVERAGE_KEYS:
        v = ens.get(key)
        if v is None:
            out[key] = None
            continue
        if isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) or not 0 < v <= 1:
            raise ConfigError(f"ensemble.{key} must be a finite number in (0, 1], got {v!r}")
        out[key] = float(v)
    if ens.get("coverage_monitor") is not None or out["min_pool_coverage"] is not None:
        from app.services.production import coverage_monitor

        coverage_monitor.params(cfg, out["min_pool_coverage"])
        coverage_monitor.check_approval(cfg, out["min_pool_coverage"])
    return out


def load_pipeline_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    coverage_floors(raw)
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
