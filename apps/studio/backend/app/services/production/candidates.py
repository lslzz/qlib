"""Exclusive candidate releases that go live only after forward validation and approval.

``signals/candidates/<id>/`` holds one frozen model set (or frozen weights over the
live models) and its scores. A candidate that passes the ranking screen is frozen
with its acceptance criteria, accumulates scores on sessions after the freeze, is
judged once those labels mature, and then waits for a named human approval.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from app.services.production.publication import (
    PRED,
    PublishError,
    _atomic_bytes,
    _dates,
    _rows_on,
    _sha256,
    current_release_id,
    data_version,
    label_id,
    model_version,
    open_current,
    open_release,
    publish_lock,
    publish_release,
)

FORMAT = "studio_candidate_v1"
ACTIVE = "ACTIVE.json"
HOLDING_STATES = {"shadow", "awaiting_approval", "research_comparison"}
REQUIRED_TERMS = ("min_forward_days", "min_label_coverage", "min_weeks", "min_net_gain", "max_drawdown_worsening")
GATE_KEYS = ("promote_min_ic_lift", "promote_min_icir_lift", "promote_long_max_ic_drop",
             "promote_long_max_icir_drop", "min_common_coverage", "long_lookback_days")


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def root(cfg: dict[str, Any]) -> Path:
    return Path(cfg["paths"]["signal_dir"]) / "candidates"


def _json(path: Path, obj: Any) -> None:
    _atomic_bytes(path, json.dumps(obj, ensure_ascii=False, indent=2, default=str).encode("utf-8"))


def _read(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _load(path: Path) -> pd.DataFrame:
    with path.open("rb") as f:
        return pickle.load(f)


def bundle_id(cfg: dict[str, Any]) -> str | None:
    """Live models plus their blend; unchanged by the daily score refresh."""
    rel = open_current(cfg)
    if rel is None:
        return None
    mv = model_version(Path(cfg["paths"]["signal_dir"]) / "models")
    m = rel.meta
    body = {"models": mv, "weights": m.get("ensemble_weights"), "norm": m.get("ensemble_norm"),
            "ema": m.get("ensemble_ema_span")}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()[:16]


def stage(cfg: dict[str, Any], pred: pd.DataFrame, meta: dict[str, Any], *, source: str,
          models: Path | None = None, research: bool = False, move_models: bool = False) -> dict[str, Any]:
    """Freeze scores and models into a directory no other job writes."""
    cid = f"{datetime.now():%Y%m%dT%H%M%S%f}-{source.replace('_', '-')}-{os.getpid()}"
    base = root(cfg)
    tmp, final = base / f".tmp-{cid}", base / cid
    tmp.mkdir(parents=True)
    try:
        if models is not None:
            (os.replace if move_models else shutil.copytree)(models, tmp / "models")
        with (tmp / PRED).open("wb") as f:
            pickle.dump(pred, f)
        mdir = tmp / "models" if models is not None else Path(cfg["paths"]["signal_dir"]) / "models"
        meta = {**meta, "candidate_id": cid, "signal_path": str(final / PRED), "model_dir": str(final / "models")
                if models is not None else None}
        _json(tmp / "meta.json", meta)
        files = {p.relative_to(tmp).as_posix(): {"size": p.stat().st_size, "sha256": _sha256(p)}
                 for p in sorted(tmp.rglob("*")) if p.is_file()}
        _json(tmp / "manifest.json", {
            "format": FORMAT, "candidate_id": cid, "source": source, "created_at": _now(),
            "owns_models": models is not None, "model_version": model_version(mdir),
            "data_version": data_version(cfg), "label_id": label_id(meta.get("label") or cfg.get("label")),
            "research": research, "files": files})
        _json(tmp / "state.json", {"status": "research_only" if research else "staged",
                                   "history": [{"at": _now(), "status": "staged"}]})
        os.replace(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    prune(cfg)
    return meta


def import_candidate(cfg: dict[str, Any], src: Path) -> str:
    """Copy a verified staged candidate from a research workspace, bytes unchanged."""
    cid = src.name
    final = root(cfg) / cid
    if final.exists():
        return cid
    tmp = root(cfg) / f".tmp-import-{cid}"
    root(cfg).mkdir(parents=True, exist_ok=True)
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(src, tmp)
    try:
        man = _read(tmp / "manifest.json") or {}
        if man.get("format") != FORMAT or man.get("candidate_id") != cid:
            raise PublishError(f"candidate {cid}: unexpected manifest")
        for name, info in man["files"].items():
            p = tmp / name
            if not p.is_file() or p.stat().st_size != info["size"] or _sha256(p) != info["sha256"]:
                raise PublishError(f"candidate {cid}: {name} does not match manifest")
        state = _read(tmp / "state.json") or {}
        if state.get("status") not in ("staged", "research_only"):
            raise PublishError(f"candidate {cid}: only staged candidates can be imported")
        _json(tmp / "state.json", {**state, "imported_from": str(src.parent.parent.parent)})
        os.replace(tmp, final)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    prune(cfg)
    return cid


def candidate_dir(cfg: dict[str, Any], cid: str) -> Path:
    if not cid or Path(cid).name != cid or cid.startswith("."):
        raise PublishError(f"invalid candidate id: {cid}")
    d = root(cfg) / cid
    if not (d / "manifest.json").is_file():
        raise PublishError(f"unknown candidate: {cid}")
    return d


def open_candidate(cfg: dict[str, Any], cid: str, *, verify: bool = False) -> dict[str, Any]:
    d = candidate_dir(cfg, cid)
    man = _read(d / "manifest.json") or {}
    if man.get("format") != FORMAT:
        raise PublishError(f"candidate {cid}: unexpected manifest")
    if verify:
        for name, info in man["files"].items():
            p = d / name
            if not p.is_file() or p.stat().st_size != info["size"] or _sha256(p) != info["sha256"]:
                raise PublishError(f"candidate {cid}: {name} does not match manifest")
    return {"candidate_id": cid, "path": d, "manifest": man, "meta": _read(d / "meta.json"),
            "state": _read(d / "state.json")}


def _set_state(c: dict[str, Any], status: str, **fields: Any) -> dict[str, Any]:
    st = {**c["state"], **fields, "status": status}
    if status != c["state"].get("status"):
        st["history"] = [*c["state"].get("history", []), {"at": _now(), "status": status}]
    _json(c["path"] / "state.json", st)
    c["state"] = st
    return st


def active(cfg: dict[str, Any]) -> dict[str, Any] | None:
    ptr = _read(root(cfg) / ACTIVE) or {}
    cid = ptr.get("candidate_id")
    if not cid:
        return None
    c = open_candidate(cfg, cid)
    return c if c["state"]["status"] in HOLDING_STATES else None


def _summary(c: dict[str, Any]) -> dict[str, Any]:
    st, man = c["state"], c["manifest"]
    return {"candidate_id": c["candidate_id"], "source": man["source"], "created_at": man["created_at"],
            "model_version": man["model_version"], **{k: v for k, v in st.items() if k != "history"}}


def list_candidates(cfg: dict[str, Any], n: int = 10) -> dict[str, Any]:
    base = root(cfg)
    ids = sorted(p.name for p in base.iterdir() if p.is_dir() and not p.name.startswith(".")) if base.is_dir() else []
    act = active(cfg)
    return {"active": _summary(act) if act else None,
            "recent": [{k: v for k, v in _summary(open_candidate(cfg, i)).items()
                        if k in ("candidate_id", "source", "created_at", "model_version", "status", "reason")}
                       for i in ids[-n:][::-1]]}


def prune(cfg: dict[str, Any]) -> list[str]:
    """Drop payloads of old finished candidates; manifests and reports stay."""
    keep = int((cfg.get("evolution") or {}).get("keep_candidates") or 12)
    act = (_read(root(cfg) / ACTIVE) or {}).get("candidate_id")
    dirs = sorted(p for p in root(cfg).iterdir() if p.is_dir() and not p.name.startswith("."))
    out = []
    for d in dirs[:-keep]:
        if d.name == act or not (d / PRED).exists():
            continue
        if (_read(d / "state.json") or {}).get("status") in HOLDING_STATES:
            continue
        for name in (PRED, "shadow.pkl"):
            (d / name).unlink(missing_ok=True)
        shutil.rmtree(d / "models", ignore_errors=True)
        out.append(d.name)
    return out


def latest_pred_path(cfg: dict[str, Any], tag: str) -> Path:
    """Newest full candidate for a dataset family, falling back to the legacy file."""
    from app.services.production.research_store import locate

    meta = _read(locate(cfg, "state_dir", f"last_train_{tag}.json")) if cfg["paths"].get("state_dir") else None
    cid = str((meta or {}).get("candidate_id") or "")
    if cid and Path(cid).name == cid and (root(cfg) / cid / PRED).is_file():
        return root(cfg) / cid / PRED
    p = Path((meta or {}).get("signal_path") or "")
    if cid and p.is_file() and root(cfg).resolve() in p.resolve().parents:
        return p
    return Path(cfg["paths"]["signal_dir"]) / f"pred_{tag}.pkl"


def acceptance_terms(evo: dict[str, Any]) -> dict[str, Any]:
    promo = dict(evo.get("promotion") or {})
    return {"gate": {k: evo.get(k) for k in GATE_KEYS},
            "promotion": {k: promo.get(k) for k in REQUIRED_TERMS},
            "missing": [k for k in REQUIRED_TERMS if promo.get(k) is None]}


def _attempts(cfg: dict[str, Any], window: dict[str, Any]) -> int:
    log = root(cfg) / "screens.jsonl"
    key = f"{window.get('start')}..{window.get('end')}"
    rows = [json.loads(x) for x in log.read_text().splitlines()] if log.is_file() else []
    return sum(r["window"] == key for r in rows)


def offer(cfg: dict[str, Any], cid: str, screen: dict[str, Any], evo: dict[str, Any], *,
          base_bundle: str | None, base_release: str | None, selection: dict[str, Any] | None = None) -> dict[str, Any]:
    """Record the ranking screen and put a passing candidate into shadow."""
    from app.services.production.time_contract import provider_calendar

    c = open_candidate(cfg, cid, verify=True)
    if c["manifest"]["research"]:
        return _summary(c)
    window = (screen.get("short") or {}).get("range") or {}
    attempt = _attempts(cfg, window) + 1
    with (root(cfg) / "screens.jsonl").open("a") as f:
        f.write(json.dumps({"candidate_id": cid, "window": f"{window.get('start')}..{window.get('end')}",
                            "passed": bool(screen.get("promote")), "source": c["manifest"]["source"]}) + "\n")
    _json(c["path"] / "screen.json", {**screen, "attempt_on_window": attempt, "selection_window": selection})
    incomplete = [s for s in c["meta"].get("skipped_models") or [] if ":fit_error:" in s]
    reason = None
    if incomplete or c["meta"].get("ensemble_weight_fallback"):
        reason = f"incomplete_ensemble:{incomplete or c['meta'].get('ensemble_weight_fallback')}"
    elif c["manifest"]["label_id"] != label_id(cfg.get("label")):
        reason = "label_differs_from_production"
    elif not screen.get("promote"):
        reason = screen.get("reason")
    if reason:
        status = "pending" if str(reason).startswith("pending:") else "rejected"
        _set_state(c, status, reason=reason, screen_attempt=attempt)
        return _summary(c)
    with publish_lock(cfg):
        if active(cfg) is not None:
            _set_state(c, "research_only", reason="another_candidate_in_shadow", screen_attempt=attempt)
            return _summary(c)
        frozen = _now()
        cal = provider_calendar(cfg["paths"]["provider_uri"])
        _set_state(c, "shadow", reason="collecting_forward_sample", frozen_at=frozen,
                   forward_after=max(cal[-1], frozen[:10]), terms=acceptance_terms(evo),
                   base_bundle=base_bundle, base_release=base_release, screen_attempt=attempt,
                   selection_window=selection)
        _json(root(cfg) / ACTIVE, {"candidate_id": cid, "since": frozen})
    return _summary(c)


def _predict(cfg: dict[str, Any], c: dict[str, Any], end: str) -> pd.DataFrame:
    from app.services.production.common import ensure_qlib
    from app.services.production.online import _predict_live_members
    from app.services.production.train_ensemble import combine_ensemble

    ensure_qlib(cfg)
    mdir = c["path"] / "models" if c["manifest"]["owns_models"] else Path(cfg["paths"]["signal_dir"]) / "models"
    if model_version(mdir) != c["manifest"]["model_version"]:
        raise PublishError("candidate models changed since staging")
    pred_map, *_ = _predict_live_members(cfg, mdir, end)
    m = c["meta"]
    weights = m.get("ensemble_weights")
    if weights is not None and set(weights) != set(pred_map):
        raise PublishError("candidate weights do not cover its members")
    return combine_ensemble(pred_map, weights=weights, norm=m.get("ensemble_norm") or "zscore",
                            ema_span=int(m.get("ensemble_ema_span") or 1))


def _forward(c: dict[str, Any]) -> tuple[pd.DataFrame | None, dict[str, str]]:
    p = c["path"] / "shadow.pkl"
    return (_load(p) if p.is_file() else None), (_read(c["path"] / "shadow_ledger.json") or {})


def _extend_shadow(cfg: dict[str, Any], c: dict[str, Any], cal: list[str]) -> pd.DataFrame | None:
    """Append this session's cross-section; earlier shadow dates are never rewritten."""
    old, ledger = _forward(c)
    last = max(ledger) if ledger else c["state"]["forward_after"]
    today = cal[-1]
    if today <= last:
        return None
    pred = _predict(cfg, c, today)
    # Only the current session is genuinely forward; gaps from missed runs stay gaps.
    rows = _rows_on(pred, [today])
    if rows.empty:
        raise PublishError(f"candidate produced no scores for {today}")
    new = rows if old is None else pd.concat([old, rows]).sort_index()
    _atomic_bytes(c["path"] / "shadow.pkl", pickle.dumps(new))
    _json(c["path"] / "shadow_ledger.json", {**ledger, today: _now()})
    return pred


def _criterion(name: str, value: Any, limit: Any, direction: str = ">=") -> dict[str, Any]:
    if limit is None:
        result = "undefined_threshold"
    elif value is None:
        result = "missing"
    else:
        result = "pass" if (value >= limit if direction == ">=" else value <= limit) else "fail"
    return {"name": name, "value": value, "threshold": limit, "direction": direction, "result": result}


def weekly_comparison(cfg: dict[str, Any], base: pd.DataFrame, other: pd.DataFrame, start: str,
                      end: str) -> dict[str, Any]:
    from app.services.production import weekly_replay as wr
    from app.services.production.backtest_contract import BacktestSignal
    from app.services.production.common import ensure_qlib
    from app.services.production.time_contract import provider_calendar
    from app.services.production.universe import filter_pred_tradeable
    from app.services.rebalance_service import STRATEGY_PRESETS
    from app.services.production.evaluation_contract import _slice

    ensure_qlib(cfg)
    conf = ((cfg.get("capabilities") or {}).get("portfolio") or {}).get("weekly_replay") or {}
    preset = STRATEGY_PRESETS[conf.get("preset", "top10")]
    params = {k: conf.get(k, preset[k]) for k in ("topk", "n_drop", "max_per_l2", "rebalance_weekday")}
    params["use_inverse_vol"] = bool(conf.get("use_inverse_vol", True))
    cal = provider_calendar(cfg["paths"]["provider_uri"])
    a, b = (filter_pred_tradeable(_slice(x, start, end), cfg) for x in (base, other))
    codes = sorted({str(i) for x in (a, b) for i in x.index.get_level_values("instrument").unique()})
    i0 = max(0, next(i for i, d in enumerate(cal) if d >= start) - 90)
    i1 = min(len(cal) - 1, next(i for i, d in enumerate(cal) if d >= end) + 1)
    m = wr.load_market(codes, cal[i0], cal[i1], cfg["market"]["benchmark"])
    industry, _ = wr._industry_snapshot(cfg)
    res = wr.compare_signals(BacktestSignal(a, None), BacktestSignal(b, None), m, industry=industry,
                             params=params, cash=float(conf.get("cash", 300_000)))
    out: dict[str, Any] = {"protocol": wr.PROTOCOL, "params": params, "window": res["signal_window"]}
    keep = ("total_return", "net_excess_return", "max_drawdown", "total_fees", "turnover", "cost_stress",
            "unfilled_rate", "quote_coverage", "n_orders", "n_filled", "worst_week", "benchmark_return")
    for mode in ("frozen_exposure", "dynamic_exposure"):
        x, y = res[mode]["base"], res[mode]["other"]
        wx, wy = (r["nav"].resample("W-FRI").last().dropna().pct_change().dropna() for r in (x, y))
        diff = (wy - wx).dropna()
        out[mode] = {"base": {k: x[k] for k in keep}, "other": {k: y[k] for k in keep}, "n_weeks": int(len(diff)),
                     "net_gain": round(y["total_return"] - x["total_return"], 4),
                     "drawdown_worsening": round(x["max_drawdown"] - y["max_drawdown"], 4),
                     "mean_weekly_gain": round(float(diff.mean()), 5) if len(diff) else None,
                     "mean_weekly_gain_without_best": round(float(diff.drop(diff.idxmax()).mean()), 5)
                     if len(diff) > 1 else None,
                     "paired": res[mode]["paired"]}
    return out


def evaluate_candidate(cfg: dict[str, Any], c: dict[str, Any], n_days: int) -> dict[str, Any]:
    """Conjunctive acceptance on the forward window fixed at freeze time."""
    from app.services.production import evolve
    from app.services.production.evaluation_contract import compare_on_common_sample, threshold

    st = c["state"]
    terms = st["terms"]
    gate = {k: v for k, v in terms["gate"].items() if v is not None}
    promo = terms["promotion"]
    rel = open_current(cfg)
    live = rel.load(PRED)
    fwd, _ = _forward(c)
    fwd = _rows_on(fwd, _dates(fwd)[:n_days])
    first = _dates(fwd)[0]
    min_cov = threshold(gate, "min_common_coverage", 0.9)
    v = compare_on_common_sample(cfg, live, fwd, lookback_days=n_days, min_coverage=min_cov, not_before=first,
                                 min_days=n_days)
    crit: list[dict[str, Any]] = []
    cov = v.get("coverage") or {}
    crit.append(_criterion("coverage_of_live_pool", cov.get("champion"), min_cov))
    crit.append(_criterion("label_coverage", cov.get("label_coverage"), promo.get("min_label_coverage")))
    report: dict[str, Any] = {"candidate_id": c["candidate_id"], "base_release": rel.release_id, "evaluated_at": _now(),
                              "terms": terms, "forward": v, "data_version": data_version(cfg)}
    if v["status"] != "ok":
        crit.append(_criterion("forward_validation", None, 0))
        verdict = "rejected" if str(v["reason"]).startswith("coverage_below") else "pending"
    else:
        rng = v["range"]
        live_scope, own_scope = rel.meta.get("instruments"), c["meta"].get("instruments")
        same_scope = live_scope is None or own_scope is None or live_scope == own_scope
        crit.append({"name": "same_execution_scope", "value": own_scope, "threshold": live_scope,
                     "direction": "==", "result": "pass" if same_scope else "fail"})
        # Long stability uses history that ends where the forward window begins.
        replay = _load(c["path"] / PRED)
        long_days = int(gate.get("long_lookback_days") or 252)
        lg = compare_on_common_sample(cfg, live, replay, lookback_days=long_days, min_coverage=min_cov)
        report["long"] = lg
        ok = lg["status"] == "ok"
        crit += evolve.gate_criteria(v["champion"], v["challenger"], gate,
                                     champion_long_ev=lg["champion"] if ok else None,
                                     challenger_long_ev=lg["challenger"] if ok else None)
        try:
            wk = weekly_comparison(cfg, live, fwd, rng["start"], rng["end"])
        except Exception as e:
            wk = {"error": str(e)}
        report["weekly"] = wk
        for mode in ("frozen_exposure", "dynamic_exposure"):
            w = wk.get(mode) or {}
            crit.append(_criterion(f"{mode}.weeks", w.get("n_weeks"), promo.get("min_weeks")))
            crit.append(_criterion(f"{mode}.net_gain", w.get("net_gain"), promo.get("min_net_gain")))
            crit.append(_criterion(f"{mode}.drawdown_worsening", w.get("drawdown_worsening"),
                                   promo.get("max_drawdown_worsening"), "<="))
        results = {x["result"] for x in crit}
        if "fail" in results:
            verdict = "rejected"
        elif terms["missing"]:
            verdict = "research_comparison"
        elif "missing" in results:
            verdict = "pending"
        else:
            verdict = "awaiting_approval"
    report.update({"criteria": crit, "verdict": verdict})
    return report


def advance(cfg: dict[str, Any]) -> dict[str, Any]:
    """Daily shadow step for the single active candidate; never publishes."""
    from app.services.production.evaluation_contract import last_mature_date
    from app.services.production.time_contract import provider_calendar

    c = active(cfg)
    if c is None:
        return {"ok": True, "skipped": True, "reason": "no_active_candidate"}
    st = c["state"]
    if bundle_id(cfg) != st.get("base_bundle"):
        _set_state(c, "invalidated", reason="live_bundle_changed")
        return {"ok": True, **_summary(c)}
    if st["status"] != "shadow":
        return {"ok": True, **_summary(c)}
    cal = provider_calendar(cfg["paths"]["provider_uri"])
    _extend_shadow(cfg, c, cal)
    _, ledger = _forward(c)
    cutoff = last_mature_date(cfg, cal)
    mature = [d for d in ledger if d <= cutoff]
    need = int(st["terms"]["promotion"].get("min_forward_days") or (cfg.get("evolution") or {}).get("lookback_days")
               or 40)
    _set_state(c, "shadow", forward_days=len(ledger), mature_forward_days=len(mature), required_forward_days=need,
               first_forward_date=min(ledger) if ledger else None)
    if len(mature) < need:
        return {"ok": True, **_summary(c)}
    prior = _read(c["path"] / "acceptance.json")
    if prior and prior.get("checked_through") == cal[-1]:
        return {"ok": True, **_summary(c)}
    rep = evaluate_candidate(cfg, c, need)
    rep["checked_through"] = cal[-1]
    _json(c["path"] / "acceptance.json", rep)
    fails = [x["name"] for x in rep["criteria"] if x["result"] != "pass"]
    status = rep["verdict"] if rep["verdict"] != "pending" else "shadow"
    _set_state(c, status, reason=f"{rep['verdict']}:{','.join(fails)}" if fails else rep["verdict"],
               acceptance_sha256=_sha256(c["path"] / "acceptance.json"))
    return {"ok": True, **_summary(c)}


def approve(cfg: dict[str, Any], cid: str, *, approver: str, note: str = "") -> dict[str, Any]:
    """The only path from a candidate to the live signal."""
    from app.services.production import evolve
    from app.services.production.time_contract import provider_calendar

    approver = (approver or "").strip()
    if not approver:
        raise PublishError("approval needs a named approver")
    c = open_candidate(cfg, cid, verify=True)
    st = c["state"]
    ptr = (_read(root(cfg) / ACTIVE) or {}).get("candidate_id")
    if st["status"] != "awaiting_approval" or ptr != cid:
        raise PublishError(f"candidate is {st['status']}; only an accepted candidate can be approved")
    acc = c["path"] / "acceptance.json"
    if not acc.is_file() or _sha256(acc) != st.get("acceptance_sha256") or (_read(acc) or {}).get("verdict") != \
            "awaiting_approval":
        raise PublishError("acceptance report missing or altered")
    base = current_release_id(cfg)
    if bundle_id(cfg) != st.get("base_bundle"):
        _set_state(c, "invalidated", reason="live_bundle_changed")
        raise PublishError("live models or weights changed since the candidate was frozen")
    if c["manifest"]["owns_models"]:
        from app.services.production.factor_promote import load_extra_features
        from app.services.production.factor_contract import validate_factor

        allowed = {validate_factor(f["expression"]).factor_id for f in load_extra_features(cfg)}
        held = sorted(n for n, i in (c["meta"].get("extra_feature_ids") or {}).items() if i not in allowed)
        if held:
            raise PublishError(f"candidate uses factors no longer allowed for training: {held}")
    cal = provider_calendar(cfg["paths"]["provider_uri"])
    pred = _predict(cfg, c, cal[-1])
    snap = evolve.snapshot_champion(cfg)
    if snap.get("release_id") != base:
        raise PublishError("current release changed during approval; live signal left untouched")
    previous_models = model_version(evolve._champion_dir(cfg) / "models")
    models = c["path"] / "models" if c["manifest"]["owns_models"] else None
    dst = Path(cfg["paths"]["signal_dir"]) / "models"
    now = _now()
    meta = {**c["meta"], "publish": True, "promoted_at": now, "approved_by": approver, "approved_at": now,
            "approval_note": note, "generated_at": now, "model_dir": str(dst), "calendar_end": cal[-1],
            "gate_report": {"candidate_id": cid, "path": str(acc), "sha256": st["acceptance_sha256"],
                            "verdict": "awaiting_approval"}}
    rel = publish_release(cfg, pred, meta, producer=f"approve_{c['manifest']['source']}", base=base,
                          pre_commit=(lambda: evolve._swap_in_copy(models, dst)) if models else None,
                          model_dir=models)
    if models:
        evolve._drop_swapped_out(dst)
    _set_state(c, "activated", reason=f"approved_by:{approver}", release_id=rel["release_id"], approved_at=now)
    _json(Path(cfg["paths"]["state_dir"]) / "last_promotion.json",
          {"candidate_id": cid, "release_id": rel["release_id"], "approver": approver, "note": note, "at": now,
           "previous_release": base, "previous_model_version": previous_models})
    try:
        from app.services.board_cache import cache_clear

        cache_clear()
    except Exception:
        pass
    return {"ok": True, "candidate_id": cid, "release_id": rel["release_id"], "previous_release": base,
            "effective_from": rel.get("effective_from")}


def rollback(cfg: dict[str, Any], cid: str, *, by: str, note: str = "") -> dict[str, Any]:
    """Undo the latest approved promotion; published dates keep their scores."""
    from app.services.production import evolve

    by = (by or "").strip()
    if not by:
        raise PublishError("rollback needs a named operator")
    path = Path(cfg["paths"]["state_dir"]) / "last_promotion.json"
    last = _read(path) or {}
    if last.get("candidate_id") != cid:
        raise PublishError(f"{cid} is not the latest promotion")
    if last.get("rollback"):
        raise PublishError(f"{cid} was already rolled back")
    previous = last.get("previous_release")
    if not previous or evolve._champion_release_id(cfg) != previous:
        raise PublishError("champion snapshot does not hold the release before this promotion")
    open_release(cfg, previous, verify=True)
    if open_release(cfg, last["release_id"]).meta.get("parent_release_id") != previous:
        raise PublishError("promotion lineage is inconsistent")
    want = last.get("previous_model_version")
    if not want or model_version(evolve._champion_dir(cfg) / "models") != want:
        raise PublishError("champion snapshot models do not match the release before this promotion")

    live = open_current(cfg)
    cur, seen = live, set()
    while cur is not None and cur.release_id != last["release_id"]:
        parent = cur.meta.get("parent_release_id")
        if cur.meta.get("producer") != "online_update" or not parent or parent in seen:
            cur = None
            break
        seen.add(parent)
        cur = open_release(cfg, parent)
    if cur is None:
        raise PublishError("live signal is no longer this promotion; refusing an unrelated rollback")

    now = _now()
    audit = {"candidate_id": cid, "promoted_release": last["release_id"], "by": by, "note": note, "at": now}
    out = evolve.restore_champion(cfg, base=live.release_id, extra={"rollback": audit})
    if not out.get("ok"):
        raise PublishError(out.get("error") or "rollback failed")
    _json(path, {**last, "rollback": {**audit, "release_id": out["release_id"]}})
    _set_state(open_candidate(cfg, cid), "rolled_back", reason=f"rolled_back_by:{by}",
               rollback_release_id=out["release_id"])
    inflight = active(cfg)
    if inflight:
        _set_state(inflight, "invalidated", reason="live_bundle_changed")
    try:
        from app.services.board_cache import cache_clear

        cache_clear()
    except Exception:
        pass
    return {"ok": True, "candidate_id": cid, "release_id": out["release_id"], "restored_from": previous}


def dismiss(cfg: dict[str, Any], cid: str, *, by: str, note: str = "") -> dict[str, Any]:
    c = open_candidate(cfg, cid)
    if c["state"]["status"] not in HOLDING_STATES:
        raise PublishError(f"candidate is {c['state']['status']}")
    _set_state(c, "dismissed", reason=f"dismissed_by:{by}", note=note)
    return {"ok": True, **_summary(c)}



def submit(cfg: dict[str, Any], cid: str) -> dict[str, Any]:
    """Screen a manually trained candidate against the live release."""
    from app.services.production import evolve
    from app.services.production.publication import ensure_bootstrapped

    c = open_candidate(cfg, cid, verify=True)
    if c["state"]["status"] != "staged":
        raise PublishError(f"candidate is {c['state']['status']}")
    base = ensure_bootstrapped(cfg)
    rel = open_current(cfg)
    evo = evolve._evo_cfg(cfg)
    g = evolve.gate_pair(cfg, rel.load(PRED), _load(c["path"] / PRED), evo)
    return offer(cfg, cid, g, evo, base_bundle=bundle_id(cfg), base_release=base)
