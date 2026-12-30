"""Route 5: factor validation gates (IC / ICIR / coverage) before promotion."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from app.services.production.config import load_pipeline_config
from app.services.production.factor_contract import FactorRejected, base_feature_exposure, validate_factor
from app.services.production.universe import ExecutionScope, scopes

PROTOCOL = "factor_gate_v2"


def score_factor(feat: pd.DataFrame, sessions: list[str], scope: ExecutionScope, gates: dict[str, Any],
                 *, suspensions: dict[str, set[str]] | None = None) -> dict[str, Any]:
    """Coverage and IC over every planned matured session; empty sessions stay in the denominator."""
    min_names = int(gates.get("min_names_per_day", 50))
    cols = ("factor", "label")
    if feat is None or feat.empty:
        by_day: dict[str, pd.DataFrame] = {}
    else:
        f = feat.loc[:, list(cols)].astype("float64").replace([np.inf, -np.inf], np.nan)
        by_day = {str(pd.Timestamp(d).date()): g.droplevel("datetime") for d, g in f.groupby(level="datetime")}
    daily, ics = [], []
    sums = dict(expected=0, factor=0, label=0, both=0, covered=0)
    for d in sessions:
        why = scope.unknown_on(d)
        exp = scope.members(d) - set((suspensions or {}).get(d, ()))
        g = by_day.get(d)
        g = g.loc[g.index.isin(exp)] if g is not None else pd.DataFrame(columns=list(cols), dtype="float64")
        nf, nl = int(g["factor"].notna().sum()), int(g["label"].notna().sum())
        both = g.dropna()
        nb = len(both)
        covered = bool(exp) and nb >= min(min_names, len(exp))
        ic = None
        if why or not exp:
            reason = why or "empty_scope"
        elif nb < 20:
            reason = "factor_missing" if nf < 20 else "label_missing" if nl < 20 else "too_few_pairs"
        elif both["factor"].nunique() < 2 or both["label"].nunique() < 2:
            reason = "constant_cross_section"
        else:
            ic = float(both["factor"].corr(both["label"]))
            ics.append(ic)
            reason = None
        covered = covered and not why
        for k, v in (("expected", len(exp)), ("factor", nf), ("label", nl), ("both", nb), ("covered", int(covered))):
            sums[k] += v
        daily.append({"session": d, "expected": len(exp), "factor": nf, "label": nl, "both": nb,
                      "covered": covered, "ic": ic, "reason": reason})
    n, e = len(sessions), sums["expected"]
    coverage = sums["covered"] / n if n else 0.0
    failures: dict[str, int] = {}
    for r in daily:
        if r["reason"]:
            failures[r["reason"]] = failures.get(r["reason"], 0) + 1
    out: dict[str, Any] = {
        "protocol": PROTOCOL, "scope_id": scope.scope_id, "coverage": coverage,
        "planned_days": n, "covered_days": sums["covered"], "n_days": len(ics),
        "factor_available": sums["factor"] / e if e else None,
        "label_available": sums["label"] / e if e else None,
        "paired": sums["both"], "expected": e, "day_failures": failures, "daily": daily,
        "passed": False,
    }
    if not ics:
        return {**out, "reason": "no ic days"}
    arr = np.asarray(ics)
    ic_mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) >= 2 else 0.0
    if not std > 1e-12:
        return {**out, "ic_mean": ic_mean, "reason": "icir_undefined"}
    icir = ic_mean / std
    failed = [k for k, ok in (("ic", ic_mean >= float(gates.get("min_ic_mean", 0.01))),
                              ("icir", icir >= float(gates.get("min_icir", 0.15))),
                              ("coverage", coverage >= float(gates.get("min_coverage", 0.7)))) if not ok]
    return {**out, "ic_mean": round(ic_mean, 6), "icir": round(icir, 6), "passed": not failed,
            "failed_gates": failed, "reason": "ok" if not failed else "gate_failed"}


def exposure(frame: pd.DataFrame, others: list[str]) -> dict[str, Any]:
    """Mean daily rank correlation with liquidity, volatility and existing features."""
    tail = sorted(frame.index.get_level_values("datetime").unique())[-20:]
    f = frame.loc[frame.index.get_level_values("datetime").isin(tail)].replace([np.inf, -np.inf], np.nan)
    ranked = f.groupby(level="datetime").rank()
    out = {}
    for c in others:
        per = ranked.groupby(level="datetime")[["factor", c]].corr().xs("factor", level=1)[c]
        out[c] = round(float(per.mean()), 4) if per.notna().any() else None
    return {"sessions": len(tail), "rank_corr": out,
            "unmeasured": ["industry:no_point_in_time_industry", "size:no_market_cap_field"]}


EXPOSURE = {"liquidity": "Mean($amount, 20)", "volatility": "Std($close/Ref($close, 1), 20)"}


def _eval_one_factor(
    *,
    name: str,
    expression: str,
    label_expr: str,
    instruments: str,
    provider_uri: str,
    lookback_days: int,
    gates: dict[str, Any],
    scope: ExecutionScope | None = None,
    existing: dict[str, str] | None = None,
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
    sessions = [str(pd.Timestamp(x).date()) for x in cal[-horizon - lookback:-horizon]]
    scope = scope or ExecutionScope.from_cfg({"paths": {"provider_uri": provider_uri}}, pool=instruments)
    extra = {**EXPOSURE, **{f"existing:{k}": v for k, v in (existing or {}).items() if v != expression}}
    feat = D.features(D.instruments(instruments), [expression, label_expr, *extra.values()], start_time=start,
                      end_time=end, freq="day")
    if feat is None or feat.empty:
        return {"name": name, "expression": expression, "window": [start, end],
                **score_factor(pd.DataFrame(), sessions, scope, gates), "reason": "empty features"}
    feat = feat.copy()
    feat.columns = ["factor", "label", *extra]
    feat = feat.reorder_levels(["datetime", "instrument"])
    return {"name": name, "expression": expression, "window": [start, end],
            **score_factor(feat, sessions, scope, gates),
            "exposure": exposure(scope.restrict(feat), list(extra))}


def run_factor_gates(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_pipeline_config()
    cand_path = Path(cfg["paths"].get("factor_candidates") or "")
    if not cand_path.exists():
        return {"evaluated_at": datetime.now().isoformat(timespec="seconds"), "factors": [], "error": "no candidates file"}
    cands = yaml.safe_load(cand_path.read_text(encoding="utf-8")) or {}
    factors = cands.get("factors") or []
    gates = cfg.get("factor_gates") or {}
    from app.services.production.factor_promote import data_version, load_extra_features, quarantine_reason

    try:
        existing = {e["name"]: e["expression"] for e in load_extra_features(cfg)}
    except Exception:
        existing = {}

    version = data_version(cfg)
    results = []
    scope = ExecutionScope.from_cfg(cfg)
    for f in factors:
        if not isinstance(f, dict):
            continue
        try:
            spec = validate_factor(f.get("expression") or "")
        except FactorRejected as e:
            results.append({"name": f.get("name"), "expression": f.get("expression"), "passed": False,
                            "reason": str(e)})
            continue
        if version is None:
            results.append({"name": f.get("name"), "expression": spec.expression, "factor_id": spec.factor_id,
                            "passed": False, "reason": "data_version_unknown"})
            continue
        if not scope.verified:
            results.append({"name": f.get("name"), "expression": spec.expression, "factor_id": spec.factor_id,
                            "passed": False, "reason": f"scope:{scope.reason}"})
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
                    instruments=scope.pool,
                    scope=scope,
                    existing=existing,
                    provider_uri=cfg["paths"]["provider_uri"],
                    lookback_days=int(gates.get("lookback_days", 252)),
                    gates=gates,
                )
            )
            results.append({**row, "factor_id": spec.factor_id, "fields": list(spec.fields),
                            "data_version": version, "evidence": "research:single_window_ic"})
        except Exception as e:
            results.append({"name": f.get("name"), "expression": spec.expression, "factor_id": spec.factor_id,
                            "data_version": version, "passed": False, "reason": str(e)})
    caps = (cfg.get("capabilities") or {}).get("factor_promote") or {}
    accepted = [r for r in results if r.get("passed")]
    rejected = [r for r in results if not r.get("passed")]
    out = {
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": PROTOCOL,
        "gates": gates,
        "data_version": version,
        "scope": scope.describe(),
        "label": cfg.get("label"),
        "pools": scopes(cfg),
        "attempts": {"n": len(results), "rule": "single window, positive IC direction", "names": [r.get("name") for r in results]},
        "base_features_on_quarantined_fields": base_feature_exposure(list(caps.get("quarantine_fields") or [])),
        "accepted": accepted,
        "rejected": rejected,
        "factors": results,
    }
    detail = Path(cfg["paths"]["report_dir"]) / "factor_gates_daily.json"
    detail.write_text(json.dumps({r.get("name"): r.pop("daily") for r in results if "daily" in r},
                                 ensure_ascii=False), encoding="utf-8")
    path = Path(cfg["paths"]["report_dir"]) / "factor_gates_latest.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    # promote list for transparency
    promo = Path(cfg["paths"]["state_dir"]) / "accepted_factors.json"
    promo.write_text(json.dumps(accepted, ensure_ascii=False, indent=2), encoding="utf-8")
    return out
