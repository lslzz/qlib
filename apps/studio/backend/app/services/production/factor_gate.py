"""Route 5: factor validation gates (IC / ICIR / coverage) before promotion."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from app.services.production.config import load_pipeline_config
from app.services.production.factor_contract import FactorRejected, base_feature_exposure, validate_factor


def _eval_one_factor(
    *,
    name: str,
    expression: str,
    label_expr: str,
    instruments: str,
    provider_uri: str,
    lookback_days: int,
    gates: dict[str, Any],
) -> dict[str, Any]:
    import qlib
    from qlib.constant import REG_CN
    from qlib.data import D

    from app.services.production.time_contract import label_future_offsets

    horizon = label_future_offsets(label_expr)[1]
    qlib.init(provider_uri=provider_uri, region=REG_CN)
    cal = D.calendar()
    if len(cal) < lookback_days + horizon + 1:
        return {"name": name, "passed": False, "reason": "calendar too short"}
    end = str(pd.Timestamp(cal[-1 - horizon]).date())
    start = str(pd.Timestamp(cal[-1 - horizon - lookback_days + 1]).date())
    inst = D.instruments(instruments)
    feat = D.features(inst, [expression, label_expr], start_time=start, end_time=end, freq="day")
    if feat is None or feat.empty:
        return {"name": name, "passed": False, "reason": "empty features"}
    feat = feat.copy()
    feat.columns = ["factor", "label"]
    feat = feat.dropna()
    coverage = float(len(feat)) / max(1, lookback_days * 300)  # rough
    ics = []
    for _, g in feat.groupby(level="datetime"):
        if len(g) < 20:
            continue
        ics.append(g["factor"].corr(g["label"]))
    ics = pd.Series([x for x in ics if pd.notna(x)])
    if ics.empty:
        return {"name": name, "expression": expression, "passed": False, "reason": "no ic days"}
    ic_mean = float(ics.mean())
    std = float(ics.std(ddof=1)) if len(ics) >= 2 else 0.0
    if not std > 1e-12:
        return {"name": name, "expression": expression, "passed": False, "reason": "icir_undefined"}
    icir = ic_mean / std
    # better coverage: fraction of days with enough names
    day_n = feat.groupby(level="datetime").size()
    coverage = float((day_n >= 50).mean()) if len(day_n) else 0.0
    passed = (
        ic_mean >= float(gates.get("min_ic_mean", 0.01))
        and icir >= float(gates.get("min_icir", 0.15))
        and coverage >= float(gates.get("min_coverage", 0.7))
    )
    return {
        "name": name,
        "expression": expression,
        "ic_mean": round(ic_mean, 6),
        "icir": round(icir, 6),
        "coverage": round(coverage, 4),
        "n_days": int(len(ics)),
        "window": [start, end],
        "passed": bool(passed),
        "reason": "ok" if passed else "gate_failed",
    }


def run_factor_gates(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_pipeline_config()
    cand_path = Path(cfg["paths"].get("factor_candidates") or "")
    if not cand_path.exists():
        return {"evaluated_at": datetime.now().isoformat(timespec="seconds"), "factors": [], "error": "no candidates file"}
    cands = yaml.safe_load(cand_path.read_text(encoding="utf-8")) or {}
    factors = cands.get("factors") or []
    gates = cfg.get("factor_gates") or {}
    from app.services.production.factor_promote import data_version, quarantine_reason

    version = data_version(cfg)
    results = []
    for f in factors:
        if not isinstance(f, dict):
            continue
        try:
            spec = validate_factor(f.get("expression") or "")
        except FactorRejected as e:
            results.append({"name": f.get("name"), "expression": f.get("expression"), "passed": False,
                            "reason": str(e)})
            continue
        held = quarantine_reason(cfg, str(f.get("name") or ""), spec.expression)
        if held:
            results.append({"name": f.get("name"), "expression": spec.expression, "factor_id": spec.factor_id,
                            "passed": False, "reason": held})
            continue
        try:
            row = (
                _eval_one_factor(
                    name=f.get("name") or "unnamed",
                    expression=f["expression"],
                    label_expr=cfg["label"]["expression"],
                    instruments=cfg["market"]["instruments"],
                    provider_uri=cfg["paths"]["provider_uri"],
                    lookback_days=int(gates.get("lookback_days", 252)),
                    gates=gates,
                )
            )
            results.append({**row, "factor_id": spec.factor_id, "fields": list(spec.fields),
                            "data_version": version, "evidence": "research:single_window_ic"})
        except Exception as e:
            results.append({"name": f.get("name"), "passed": False, "reason": str(e)})
    caps = (cfg.get("capabilities") or {}).get("factor_promote") or {}
    accepted = [r for r in results if r.get("passed")]
    rejected = [r for r in results if not r.get("passed")]
    out = {
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "gates": gates,
        "data_version": version,
        "base_features_on_quarantined_fields": base_feature_exposure(list(caps.get("quarantine_fields") or [])),
        "accepted": accepted,
        "rejected": rejected,
        "factors": results,
    }
    path = Path(cfg["paths"]["report_dir"]) / "factor_gates_latest.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    # promote list for transparency
    promo = Path(cfg["paths"]["state_dir"]) / "accepted_factors.json"
    promo.write_text(json.dumps(accepted, ensure_ascii=False, indent=2), encoding="utf-8")
    return out
