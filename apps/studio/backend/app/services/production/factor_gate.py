"""Route 5: factor validation gates (IC / ICIR / coverage) before promotion."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from app.services.production.config import load_pipeline_config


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

    qlib.init(provider_uri=provider_uri, region=REG_CN)
    cal = D.calendar()
    if len(cal) < lookback_days + 5:
        return {"name": name, "passed": False, "reason": "calendar too short"}
    end = str(pd.Timestamp(cal[-1]).date())
    start = str(pd.Timestamp(cal[-(lookback_days + 5)]).date())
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
    icir = float(ic_mean / (float(ics.std(ddof=0)) or 1e-12))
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
    results = []
    for f in factors:
        try:
            results.append(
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
        except Exception as e:
            results.append({"name": f.get("name"), "passed": False, "reason": str(e)})
    accepted = [r for r in results if r.get("passed")]
    rejected = [r for r in results if not r.get("passed")]
    out = {
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "gates": gates,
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
