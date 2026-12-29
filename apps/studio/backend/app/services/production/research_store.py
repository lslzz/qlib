"""Where research-lane results live; production artifacts stay as the fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any

_KINDS = {"state_dir": "state", "report_dir": "reports", "signal_dir": "signals"}


def root(cfg: dict[str, Any]) -> Path:
    paths = cfg["paths"]
    if paths.get("research_root"):
        return Path(paths["research_root"])
    base = paths.get("signal_dir") or paths.get("state_dir") or paths["report_dir"]
    return Path(base).parent / "research"


def results(cfg: dict[str, Any], key: str) -> Path:
    return root(cfg) / "results" / _KINDS[key]


def _mtime(p: Path) -> float:
    try:
        m = p.stat().st_mtime
    except OSError:
        return -1.0
    if p.is_dir():
        m = max([m, *(c.stat().st_mtime for c in p.iterdir())])
    return m


def locate(cfg: dict[str, Any], key: str, name: str) -> Path:
    """Newest of the production artifact and its research-lane counterpart."""
    prod = Path(cfg["paths"][key]) / name
    if cfg.get("research_run"):
        return prod
    other = results(cfg, key) / name
    if not other.exists():
        return prod
    return other if _mtime(other) >= _mtime(prod) else prod
