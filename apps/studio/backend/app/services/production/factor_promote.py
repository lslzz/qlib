"""Manual factor promotion: accepted_factors → promoted registry → handler extras.

Promotion is explicit (never auto from gate alone). Training/rolling must opt in
via capabilities.factor_promote.enabled / use_promoted_handler.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from app.services.production.common import dump_json, state_path
from app.services.production.config import load_pipeline_config

_LOOKAHEAD = re.compile(r"Ref\s*\(\s*\$\w+\s*,\s*-\d+", re.I)


def promoted_path(cfg: dict[str, Any] | None = None) -> Path:
    cfg = cfg or load_pipeline_config()
    return state_path(cfg, "promoted_factors.yaml")


def accepted_path(cfg: dict[str, Any] | None = None) -> Path:
    cfg = cfg or load_pipeline_config()
    return Path(cfg["paths"]["state_dir"]) / "accepted_factors.json"


def load_promoted(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    path = promoted_path(cfg)
    if not path.exists():
        return {"version": 0, "factors": [], "updated_at": None}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data.get("factors"), list):
        data["factors"] = []
    return data


def _promote_caps(cfg: dict[str, Any]) -> dict[str, Any]:
    return (cfg.get("capabilities") or {}).get("factor_promote") or {}


def quarantine_reason(cfg: dict[str, Any], name: str, expression: str) -> str | None:
    """Why a factor must stay out of new training/promotion, or None.

    ``capabilities.factor_promote.quarantine_fields`` lists provider fields whose
    recent values failed the data contract (e.g. ``amount``); any expression that
    reads them is held back. ``quarantine_names`` holds back exact factor names.
    """
    caps = _promote_caps(cfg)
    if name in {str(n).strip() for n in caps.get("quarantine_names") or []}:
        return "quarantined_name"
    for field in caps.get("quarantine_fields") or []:
        token = "$" + str(field).strip().lstrip("$")
        if re.search(re.escape(token) + r"(?![A-Za-z0-9_])", expression or ""):
            return f"quarantined_field:{token}"
    return None


def load_extra_features(
    cfg: dict[str, Any] | None = None,
    *,
    names: list[str] | None = None,
) -> list[dict[str, str]]:
    """Extras for Alpha158Promoted — empty when promote disabled.

    If ``names`` is provided, exactly those promoted factors are returned (order
    preserved) so predict-time features match an already-trained model; a pinned
    name missing from the registry raises instead of silently shrinking the
    feature dim. Without ``names`` (new training), quarantined factors are left out.
    """
    cfg = cfg or load_pipeline_config()
    caps = _promote_caps(cfg)
    if caps.get("enabled") is False:
        return []
    if not caps.get("use_promoted_handler", True):
        return []
    allow = {str(n).strip() for n in names} if names is not None else None
    out: list[dict[str, str]] = []
    for f in load_promoted(cfg).get("factors") or []:
        if not isinstance(f, dict):
            continue
        name, expr = f.get("name"), f.get("expression")
        if not (isinstance(name, str) and isinstance(expr, str) and name and expr):
            continue
        if allow is not None and name not in allow:
            continue
        if allow is None and quarantine_reason(cfg, name, expr):
            continue
        out.append({"name": name, "expression": expr})
    if allow is not None:
        by_name = {e["name"]: e for e in out}
        missing = [n for n in names if n not in by_name]  # type: ignore[union-attr]
        if missing:
            raise ValueError(f"pinned extra features missing from promoted registry: {missing}")
        out = [by_name[n] for n in names]  # type: ignore[union-attr]
    return out


def quarantined_factors(cfg: dict[str, Any] | None = None) -> list[dict[str, str]]:
    """Promoted factors currently held back from new training, with reasons."""
    cfg = cfg or load_pipeline_config()
    out: list[dict[str, str]] = []
    for f in load_promoted(cfg).get("factors") or []:
        if not isinstance(f, dict):
            continue
        name, expr = str(f.get("name") or ""), str(f.get("expression") or "")
        reason = quarantine_reason(cfg, name, expr)
        if reason:
            out.append({"name": name, "expression": expr, "reason": reason})
    return out


def signal_meta_extra_names(cfg: dict[str, Any] | None = None) -> list[str] | None:
    """Return live signal meta ``extra_features`` names, or None if unavailable."""
    cfg = cfg or load_pipeline_config()
    try:
        from app.services.production.publication import current_signal_paths

        path = current_signal_paths(cfg)["meta"]
        if not path.exists():
            return None
        import json

        meta = json.loads(path.read_text(encoding="utf-8"))
        extras = meta.get("extra_features")
        if isinstance(extras, list) and all(isinstance(x, str) for x in extras):
            return list(extras)
    except Exception:
        return None
    return None


def _reject_lookahead(expr: str) -> str | None:
    if _LOOKAHEAD.search(expr or ""):
        return "lookahead_ref_negative"
    return None


def promote_accepted_factors(
    cfg: dict[str, Any] | None = None,
    *,
    names: list[str] | None = None,
    all_accepted: bool = False,
    reviewer: str = "studio",
) -> dict[str, Any]:
    """Promote passed gate rows into promoted_factors.yaml (manual confirm)."""
    import json

    cfg = cfg or load_pipeline_config()
    ap = accepted_path(cfg)
    if not ap.exists():
        return {"ok": False, "error": "accepted_factors.json missing — run factor-gates first"}
    accepted = json.loads(ap.read_text(encoding="utf-8"))
    if not isinstance(accepted, list):
        return {"ok": False, "error": "accepted_factors.json malformed"}

    by_name = {str(r.get("name")): r for r in accepted if isinstance(r, dict) and r.get("passed")}
    if all_accepted:
        selected = list(by_name.values())
    elif names:
        selected = []
        missing = []
        for n in names:
            if n in by_name:
                selected.append(by_name[n])
            else:
                missing.append(n)
        if missing:
            return {
                "ok": False,
                "error": "names not in accepted passed set",
                "missing": missing,
                "accepted_names": sorted(by_name),
            }
    else:
        return {"ok": False, "error": "pass names=[...] or all_accepted=True"}

    existing = load_promoted(cfg)
    parked = {
        str(x).strip()
        for x in (existing.get("parked") or [])
        if isinstance(x, str) and str(x).strip()
    }
    by_expr = {
        str(f.get("expression")): f
        for f in existing.get("factors") or []
        if isinstance(f, dict) and f.get("expression")
    }
    added: list[str] = []
    skipped: list[dict[str, str]] = []
    for row in selected:
        name = str(row.get("name") or "").strip()
        expr = str(row.get("expression") or "").strip()
        if name in parked:
            skipped.append({"name": name, "reason": "parked"})
            continue
        bad = _reject_lookahead(expr) or quarantine_reason(cfg, name, expr)
        if bad:
            skipped.append({"name": name, "reason": bad})
            continue
        if not name or not expr:
            skipped.append({"name": name or "?", "reason": "empty"})
            continue
        if expr in by_expr:
            skipped.append({"name": name, "reason": "already_promoted"})
            continue
        entry = {
            "name": name,
            "expression": expr,
            "description": str(row.get("description") or ""),
            "ic_mean": row.get("ic_mean"),
            "icir": row.get("icir"),
            "coverage": row.get("coverage"),
            "gate_reason": row.get("reason"),
            "promoted_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "reviewer": reviewer,
            "source": "accepted_factors",
        }
        existing.setdefault("factors", []).append(entry)
        by_expr[expr] = entry
        added.append(name)

    existing["version"] = int(existing.get("version") or 0) + (1 if added else 0)
    existing["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    existing["reviewer"] = reviewer
    path = promoted_path(cfg)
    path.write_text(yaml.safe_dump(existing, allow_unicode=True, sort_keys=False), encoding="utf-8")
    dump_json(
        state_path(cfg, "last_factor_promote.json"),
        {"ok": True, "added": added, "skipped": skipped, "n_total": len(existing["factors"]), "path": str(path)},
    )
    return {
        "ok": True,
        "added": added,
        "skipped": skipped,
        "n_total": len(existing["factors"]),
        "promoted_path": str(path),
        "version": existing["version"],
    }
