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
from app.services.production.factor_contract import FactorRejected, factor_problem, validate_factor


def data_version(cfg: dict[str, Any]) -> str | None:
    from app.services.production.publication import data_version as _dv

    return _dv(cfg)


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
    held = {str(i) for i in caps.get("quarantine_ids") or []}
    if held:
        try:
            fid = validate_factor(expression).factor_id
        except FactorRejected:
            fid = None
        if fid in held:
            return f"quarantined_id:{fid}"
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
    reg = load_promoted(cfg)
    parked = {str(x).strip() for x in reg.get("parked") or [] if isinstance(x, str)}
    rows = [f for f in reg.get("factors") or []
            if isinstance(f, dict) and isinstance(f.get("name"), str) and isinstance(f.get("expression"), str)
            and f["name"] and f["expression"]]
    if names is not None:
        by_name = {f["name"]: f for f in rows}
        missing = [n for n in names if n not in by_name]
        if missing:
            raise ValueError(f"pinned extra features missing from promoted registry: {missing}")
        out = []
        for n in names:
            f = by_name[n]
            _check_identity(f)
            out.append({"name": n, "expression": f["expression"]})
        return out
    return [{"name": f["name"], "expression": f["expression"]} for f in rows if _held_back(cfg, f, parked) is None]


def _check_identity(f: dict[str, Any]) -> None:
    spec = validate_factor(f["expression"])
    if f.get("factor_id") and f["factor_id"] != spec.factor_id:
        raise FactorRejected(f"identity_mismatch:{f.get('name')}")


def _held_back(cfg: dict[str, Any], f: dict[str, Any], parked: set[str]) -> str | None:
    name, expr = str(f.get("name") or ""), str(f.get("expression") or "")
    held = quarantine_reason(cfg, name, expr)
    if held:
        return held
    try:
        _check_identity({**f, "name": name, "expression": expr})
    except FactorRejected as e:
        return str(e)
    return "parked" if name in parked else None


def frozen_feature_problems(cfg: dict[str, Any], features: dict[str, str] | list[dict[str, Any]]) -> list[str]:
    """Why a frozen model's extra features can no longer be trusted; columns are never dropped."""
    reg = {str(f.get("name")): f for f in load_promoted(cfg).get("factors") or [] if isinstance(f, dict)}
    items = features.items() if isinstance(features, dict) else ((f["name"], f["expression"]) for f in features)
    out = []
    for name, ident in items:
        row = reg.get(name)
        expr = ident if not str(ident).startswith("f1-") else (row or {}).get("expression")
        if not expr:
            out.append(f"{name}:unknown_expression")
            continue
        bad = factor_problem(expr) or quarantine_reason(cfg, name, expr)
        if not bad and str(ident).startswith("f1-") and validate_factor(expr).factor_id != ident:
            bad = "identity_mismatch"
        if bad:
            out.append(f"{name}:{bad}")
    return out


def factor_states(cfg: dict[str, Any], live_meta: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    reg = load_promoted(cfg)
    parked = {str(x).strip() for x in reg.get("parked") or [] if isinstance(x, str)}
    live = set((live_meta or {}).get("extra_features") or [])
    out = []
    for f in reg.get("factors") or []:
        if not isinstance(f, dict):
            continue
        held = _held_back(cfg, f, parked)
        state = "in_model" if f.get("name") in live else (
            "parked" if held == "parked" else "quarantined" if held else "registered")
        out.append({"name": f.get("name"), "state": state, "reason": held, "data_version": f.get("data_version")})
    return out


def quarantined_factors(cfg: dict[str, Any] | None = None) -> list[dict[str, str]]:
    """Promoted factors currently held back from new training, with reasons."""
    cfg = cfg or load_pipeline_config()
    reg = load_promoted(cfg)
    parked = {str(x).strip() for x in reg.get("parked") or [] if isinstance(x, str)}
    out: list[dict[str, str]] = []
    for f in reg.get("factors") or []:
        if not isinstance(f, dict):
            continue
        reason = _held_back(cfg, f, parked)
        if reason:
            out.append({"name": str(f.get("name") or ""), "expression": str(f.get("expression") or ""),
                        "reason": reason})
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
    by_id: set[str] = set()
    by_name: set[str] = set()
    for f in existing.get("factors") or []:
        if not isinstance(f, dict):
            continue
        by_name.add(str(f.get("name") or ""))
        try:
            by_id.add(validate_factor(str(f.get("expression") or "")).factor_id)
        except FactorRejected:
            pass
    added: list[str] = []
    skipped: list[dict[str, str]] = []
    for row in selected:
        name = str(row.get("name") or "").strip()
        expr = str(row.get("expression") or "").strip()
        if name in parked:
            skipped.append({"name": name, "reason": "parked"})
            continue
        if row.get("family") == "industry_relative" or row.get("usage") == "research_only":
            skipped.append({"name": name, "reason": "research_only:needs_point_in_time_industry"})
            continue
        if not name or not expr:
            skipped.append({"name": name or "?", "reason": "empty"})
            continue
        bad = factor_problem(expr) or quarantine_reason(cfg, name, expr)
        if bad:
            skipped.append({"name": name, "reason": bad})
            continue
        spec = validate_factor(expr)
        if row.get("factor_id") and row["factor_id"] != spec.factor_id:
            skipped.append({"name": name, "reason": "identity_mismatch"})
            continue
        if spec.factor_id in by_id:
            skipped.append({"name": name, "reason": "already_promoted"})
            continue
        if name in by_name:
            skipped.append({"name": name, "reason": "name_conflict"})
            continue
        entry = {
            "name": name,
            "expression": expr,
            **spec.to_dict(),
            "data_version": row.get("data_version") or data_version(cfg),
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
        by_id.add(spec.factor_id)
        by_name.add(name)
        added.append(name)

    path = promoted_path(cfg)
    existing["version"] = int(existing.get("version") or 0) + (1 if added else 0)
    existing.setdefault("factors", [])
    if added:
        existing["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        existing["reviewer"] = reviewer
        tmp = path.with_suffix(".yaml.tmp")
        tmp.write_text(yaml.safe_dump(existing, allow_unicode=True, sort_keys=False), encoding="utf-8")
        tmp.replace(path)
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
