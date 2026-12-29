"""Bridge RD-Agent factor outputs → factor_candidates.yaml → factor_gate.

Does NOT mutate Alpha158 / training handlers. Promotion stays manual.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from app.services.production.common import dump_json, report_subdir, state_path
from app.services.production.config import load_pipeline_config
from app.services.production.factor_contract import FactorRejected, validate_factor
from app.services.production.factor_gate import run_factor_gates
from app.services.production.factor_promote import quarantine_reason

_EXPR_HINT = re.compile(
    r"(\$close|\$open|\$high|\$low|\$volume|\$amount|Ref\(|Mean\(|Std\(|Sum\(|Max\(|Min\(|Abs\()",
    re.I,
)


def _studio_root() -> Path:
    return Path(__file__).resolve().parents[4]


def rdagent_output_root(cfg: dict[str, Any] | None = None) -> Path:
    cfg = cfg or load_pipeline_config()
    caps = (cfg.get("capabilities") or {}).get("rdagent") or {}
    if caps.get("output_dir"):
        return Path(caps["output_dir"])
    return _studio_root() / "storage" / "rdagent_outputs"


def candidates_path(cfg: dict[str, Any] | None = None) -> Path:
    cfg = cfg or load_pipeline_config()
    p = Path(cfg["paths"].get("factor_candidates") or "")
    if not p.is_absolute():
        p = _studio_root() / p
    return p


def _norm_name(name: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z_]+", "_", (name or "").strip())
    cleaned = cleaned.strip("_").lower() or "factor"
    if cleaned[0].isdigit():
        cleaned = f"f_{cleaned}"
    return cleaned[:64]


def _looks_like_expr(s: str) -> bool:
    s = (s or "").strip()
    if len(s) < 3 or len(s) > 500:
        return False
    if not _EXPR_HINT.search(s):
        return False
    # reject pure prose
    if " " in s and "$" not in s and "Ref(" not in s:
        return False
    return True


def _as_factor(obj: dict[str, Any], *, source: str) -> dict[str, Any] | None:
    name = obj.get("name") or obj.get("factor_name") or obj.get("feature_name")
    expr = (
        obj.get("expression")
        or obj.get("factor_expression")
        or obj.get("expr")
        or obj.get("feature")
    )
    if isinstance(expr, list) and expr:
        expr = expr[0]
    if not isinstance(expr, str) or not _looks_like_expr(expr):
        return None
    if not isinstance(name, str) or not name.strip():
        name = f"rd_{hashlib.sha256(expr.encode()).hexdigest()[:10]}"
    out = {
        "name": _norm_name(name),
        "expression": expr.strip(),
        "description": str(obj.get("description") or obj.get("desc") or f"from {source}")[:200],
        "source": source,
    }
    return out


def _walk_jsonish(node: Any, *, source: str, out: list[dict[str, Any]]) -> None:
    if isinstance(node, dict):
        fac = _as_factor(node, source=source)
        if fac:
            out.append(fac)
        for v in node.values():
            _walk_jsonish(v, source=source, out=out)
    elif isinstance(node, list):
        for item in node:
            _walk_jsonish(item, source=source, out=out)


def harvest_factors_from_dir(root: Path, *, source_tag: str = "rdagent") -> list[dict[str, Any]]:
    """Parse RD-Agent (or seed) outputs under root for Qlib factor expressions."""
    found: list[dict[str, Any]] = []
    if not root.exists():
        return found
    patterns = ("*.json", "*.yaml", "*.yml", "*.md", "*.txt", "*.py")
    files: list[Path] = []
    for pat in patterns:
        files.extend(root.rglob(pat))
    for path in sorted(set(files)):
        if path.name.startswith("."):
            continue
        if "node_modules" in path.parts or "__pycache__" in path.parts:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rel = str(path.relative_to(root)) if path.is_relative_to(root) else path.name
        src = f"{source_tag}:{rel}"
        if path.suffix.lower() in {".json"}:
            try:
                _walk_jsonish(json.loads(text), source=src, out=found)
            except Exception:
                pass
        elif path.suffix.lower() in {".yaml", ".yml"}:
            try:
                _walk_jsonish(yaml.safe_load(text) or {}, source=src, out=found)
            except Exception:
                pass
        else:
            # expression = "..." or expression: "..."
            for m in re.finditer(
                r"(?i)(?:expression|factor_expression|expr)\s*[:=]\s*[\"']([^\"']+)[\"']",
                text,
            ):
                fac = _as_factor({"expression": m.group(1)}, source=src)
                if fac:
                    found.append(fac)
            for m in re.finditer(r"(?i)\"expression\"\s*:\s*\"([^\"]+)\"", text):
                fac = _as_factor({"expression": m.group(1)}, source=src)
                if fac:
                    found.append(fac)

    # de-dupe by expression
    uniq: dict[str, dict[str, Any]] = {}
    for fac in found:
        uniq[fac["expression"]] = fac
    return list(uniq.values())


def _write_candidates(path: Path, data: dict[str, Any]) -> None:
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")


def merge_into_candidates(
    factors: list[dict[str, Any]],
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = cfg or load_pipeline_config()
    path = candidates_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, Any] = {"factors": []}
    if path.exists():
        existing = yaml.safe_load(path.read_text(encoding="utf-8")) or {"factors": []}
    if not isinstance(existing.get("factors"), list):
        existing["factors"] = []

    by_id: set[str] = set()
    by_name: set[str] = set()
    for f in existing["factors"]:
        if not isinstance(f, dict):
            continue
        by_name.add(str(f.get("name") or ""))
        try:
            by_id.add(validate_factor(str(f.get("expression") or "")).factor_id)
        except FactorRejected:
            pass
    added: list[str] = []
    skipped: list[str] = []
    rejected: list[dict[str, str]] = []
    for fac in factors:
        try:
            spec = validate_factor(fac["expression"])
        except FactorRejected as e:
            rejected.append({"name": fac["name"], "expression": fac["expression"], "reason": str(e)})
            continue
        held = quarantine_reason(cfg, fac["name"], spec.expression)
        if held:
            rejected.append({"name": fac["name"], "expression": spec.expression, "reason": held})
            continue
        if spec.factor_id in by_id:
            skipped.append(fac["name"])
            continue
        name = fac["name"]
        if name in by_name:
            name = f"{name}_{spec.factor_id[-8:]}"
        existing["factors"].append(
            {
                "name": name,
                "expression": spec.expression,
                "factor_id": spec.factor_id,
                "description": fac.get("description") or "",
                "source": fac.get("source") or "rdagent",
            }
        )
        by_id.add(spec.factor_id)
        by_name.add(name)
        added.append(name)

    if added:
        _write_candidates(path, existing)
    return {
        "candidates_path": str(path),
        "added": added,
        "skipped_existing": skipped,
        "rejected": rejected,
        "n_total": len(existing["factors"]),
    }


def write_seed_bundle(cfg: dict[str, Any] | None = None) -> Path:
    """Write a small RD-Agent-shaped factor JSON for offline gate verification.

    Used when LLM balance/keys block a live `fin_factor` loop. Expressions are
    hand-curated Qlib Alpha-style factors, not Alpha158 internals.
    """
    cfg = cfg or load_pipeline_config()
    root = rdagent_output_root(cfg)
    stamp = datetime.now().strftime("%Y%m%d%H%M%S")
    run_dir = root / f"seed_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": "rdagent_seed",
        "note": "Offline seed for Studio factor gate bridge; replace with live fin_factor outputs.",
        "factors": [
            {
                "name": "rd_mom_10",
                "expression": "$close / Ref($close, 10) - 1",
                "description": "10日动量",
            },
            {
                "name": "rd_vol_z_20",
                "expression": "($volume - Mean($volume, 20)) / (Std($volume, 20) + 1e-12)",
                "description": "20日成交量zscore",
            },
            {
                "name": "rd_range_5",
                "expression": "Mean(($high - $low) / ($close + 1e-12), 5)",
                "description": "5日均振幅",
            },
            {
                "name": "rd_vwap_bias_5",
                "expression": "$close / (Sum($amount, 5) / (Sum($volume, 5) + 1e-12) + 1e-12) - 1",
                "description": "相对5日近似VWAP偏离",
            },
        ],
    }
    (run_dir / "factors.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (run_dir / "README.md").write_text(
        "# RD-Agent seed bundle\n\nLive `rdagent fin_factor` outputs should land under "
        "`storage/rdagent_outputs/<run>/`. This seed exists so the "
        "candidates → gate bridge can be verified without LLM credit.\n",
        encoding="utf-8",
    )
    return run_dir


def import_rdagent_factors(
    cfg: dict[str, Any] | None = None,
    *,
    run_dir: str | Path | None = None,
    seed_if_empty: bool = False,
    run_gates: bool = True,
) -> dict[str, Any]:
    cfg = cfg or load_pipeline_config()
    root = Path(run_dir) if run_dir else rdagent_output_root(cfg)
    root.mkdir(parents=True, exist_ok=True)

    factors = harvest_factors_from_dir(root)
    seeded_dir = None
    if not factors and seed_if_empty:
        seeded_dir = write_seed_bundle(cfg)
        factors = harvest_factors_from_dir(seeded_dir, source_tag="rdagent_seed")

    merge = merge_into_candidates(factors, cfg)
    result: dict[str, Any] = {
        "ok": True,
        "harvested": len(factors),
        "factors": factors,
        "merge": merge,
        "seeded_dir": str(seeded_dir) if seeded_dir else None,
        "scan_root": str(root),
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    if run_gates:
        result["gates"] = run_factor_gates(cfg)
        gated = result["gates"].get("factors") if isinstance(result["gates"], dict) else None
        if isinstance(gated, list):
            rd_ids = set()
            for f in factors:
                try:
                    rd_ids.add(validate_factor(f["expression"]).factor_id)
                except FactorRejected:
                    continue
            result["rdagent_gate_rows"] = [r for r in gated if r.get("factor_id") in rd_ids]

    out_dir = report_subdir(cfg, "rdagent_import")
    dump_json(out_dir / "last_import.json", result)
    dump_json(state_path(cfg, "last_rdagent_import.json"), result)
    return result
