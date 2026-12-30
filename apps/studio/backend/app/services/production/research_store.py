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


def _stamp(p: Path) -> str:
    """Recorded production time of an artifact; copied files cannot fake it through mtime."""
    from app.services.production import ops_state

    f = p / ".run.json" if p.is_dir() else p
    if f.suffix == ".json" or f.name == ".run.json":
        obj = ops_state.read(f)
        if isinstance(obj, dict):
            rid = str(obj.get("research_run_id") or obj.get("run_id") or "")
            if len(rid) >= 15 and rid[8] == "T":
                return f"{rid[:4]}-{rid[4:6]}-{rid[6:8]} {rid[9:11]}:{rid[11:13]}:{rid[13:15]}"
            for k in ("finished_at", "generated_at", "evaluated_at", "published_at", "created_at"):
                if obj.get(k):
                    return str(obj[k]).replace("T", " ")[:19]
    return ""


def candidates_for(cfg: dict[str, Any], key: str, name: str) -> list[Path]:
    prod = Path(cfg["paths"][key]) / name
    if cfg.get("research_run"):
        return [prod] if prod.exists() else []
    other = results(cfg, key) / name
    found = [p for p in (other, prod) if p.exists()]
    return sorted(found, key=_stamp, reverse=True)


def locate(cfg: dict[str, Any], key: str, name: str) -> Path:
    """Newest recorded of the production artifact and its research-lane counterpart."""
    found = candidates_for(cfg, key, name)
    return found[0] if found else Path(cfg["paths"][key]) / name


def matching(cfg: dict[str, Any], key: str, name: str, check: Any) -> tuple[dict[str, Any] | None, list[dict]]:
    """Newest artifact whose identity ``check`` accepts, plus why the others were refused."""
    from app.services.production import ops_state

    refused = []
    for p in candidates_for(cfg, key, name):
        obj = ops_state.read(p)
        why = "unreadable" if not isinstance(obj, dict) else check(obj)
        if why is None:
            return obj, refused
        refused.append({"path": str(p), "reason": why,
                        "protocol": obj.get("protocol") if isinstance(obj, dict) else None})
    return None, refused
