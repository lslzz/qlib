"""Exclusive candidate releases that go live only after forward validation and approval.

``signals/candidates/<id>/`` holds one frozen model set (or frozen weights over the
live models) and its scores. A candidate that passes the ranking screen is frozen
with its acceptance criteria, accumulates scores on sessions after the freeze, is
judged once those labels mature, and then waits for a named human approval.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import math
import pickle
import shutil
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from app.services.production.publication import (
    OFFICIAL,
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
    official_days,
    open_release,
    pin_release,
    publish_lock,
    publish_release,
    release_bundle,
    section_digest,
)

FORMAT = "studio_candidate_v1"
ACTIVE = "ACTIVE.json"
HOLDING_STATES = {"shadow", "awaiting_approval", "research_comparison"}
TERMS_PROTOCOL = "promotion_terms_v2"
REQUIRED_TERMS = ("min_forward_days", "min_label_coverage", "min_weeks", "min_net_gain", "max_drawdown_worsening")
TERM_SPEC = {
    "min_forward_days": ("mature_sessions", ">=", "positive_int"),
    "min_label_coverage": ("Y/C", ">=", "fraction"),
    "min_weeks": ("complete_weeks", ">=", "positive_int"),
    "min_net_gain": ("cumulative_net_return_diff", ">=", "finite"),
    "max_drawdown_worsening": ("MDD_base-MDD_candidate", "<=", "non_negative"),
}
OPTIONAL_TERMS = {"max_missing_days": 0, "extension_days": 0, "decision_grace_sessions": 5,
                  "max_retries": 3, "evidence_valid_sessions": 10}
GATE_KEYS = ("promote_min_ic_lift", "promote_min_icir_lift", "promote_long_max_ic_drop",
             "promote_long_max_icir_drop", "promote_long_icir_lift", "long_icir_rule", "min_common_coverage",
             "long_lookback_days")
PLAN_TIME = "14:45:00"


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
    return _bundle(rel.meta, model_version(Path(cfg["paths"]["signal_dir"]) / "models"))


def _bundle(meta: dict[str, Any], mv: str | None) -> str:
    return release_bundle({**meta, "model_version": mv})


def _digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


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
    from app.services.production.evolve import _evo_cfg

    act = active(cfg)
    live = _summary(act) if act else None
    if live is not None:
        if live["status"] == "research_comparison":
            live["legacy_hold"] = {"action": "candidates dismiss <id> <who>", "audit": act["state"].get("history"),
                                   "terms": (act["state"].get("terms") or {}).get("missing")}
        else:
            acc = _read(act["path"] / "acceptance.json") or {}
            live["remaining"] = [x["name"] for x in acc.get("criteria") or [] if x["result"] != "pass"] or (
                [] if live["status"] == "awaiting_approval" else (act["state"].get("terms") or {}).get("hard"))
            live["next_step"] = "manual_approval" if live["status"] == "awaiting_approval" else live.get(
                "next_step") or "collect_forward_sample"
    return {"active": live, "terms": acceptance_terms(_evo_cfg(cfg)),
            "recent": [{k: v for k, v in _summary(open_candidate(cfg, i)).items()
                        if k in ("candidate_id", "source", "created_at", "model_version", "status", "reason")}
                       for i in ids[-n:][::-1]]}


def prune(cfg: dict[str, Any]) -> list[str]:
    """Drop payloads of old finished candidates; manifests and reports stay."""
    keep = int((cfg.get("evolution") or {}).get("keep_candidates") or 12)
    act = (_read(root(cfg) / ACTIVE) or {}).get("candidate_id")
    dirs = sorted(p for p in root(cfg).iterdir() if p.is_dir() and not p.name.startswith("."))
    state = cfg["paths"].get("state_dir")
    promoted = (_read(Path(state) / "last_promotion.json") or {}).get("candidate_id") if state else None
    out = []
    for d in dirs[:-keep]:
        if d.name in (act, promoted) or not (d / PRED).exists():
            continue
        st = _read(d / "state.json") or {}
        # Unknown states and frozen evidence stay for audit.
        if not st.get("status") or st["status"] in HOLDING_STATES or st.get("frozen_at") \
                or (d / "shadow" / "manifest.json").is_file():
            continue
        for name in (PRED, "base_replay.pkl"):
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


def _term_error(key: str, v: Any, kind: str) -> str | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return f"{key}:not_a_finite_number"
    if kind == "positive_int" and (not isinstance(v, int) or v < 1):
        return f"{key}:expected_positive_int"
    if kind == "count" and (not isinstance(v, int) or v < 0):
        return f"{key}:expected_non_negative_int"
    if kind == "fraction" and not 0 <= v <= 1:
        return f"{key}:outside_0_1"
    if kind == "non_negative" and v < 0:
        return f"{key}:expected_non_negative"
    return None


def acceptance_terms(evo: dict[str, Any]) -> dict[str, Any]:
    """Validated promotion terms; nothing missing is filled in on the owner's behalf."""
    from app.services.production.evolve import gate_rules

    promo = evo.get("promotion") or {}
    errors: list[str] = []
    if not isinstance(promo, dict):
        promo, errors = {}, ["promotion:not_a_mapping"]
    values = {}
    for k, (_, _, kind) in TERM_SPEC.items():
        v = promo.get(k)
        why = _term_error(k, v, kind) if v is not None else None
        if why:
            errors.append(why)
        values[k] = v
    for k in OPTIONAL_TERMS:
        if promo.get(k) is not None:
            why = _term_error(k, promo[k], "count")
            if why:
                errors.append(why)
        values[k] = OPTIONAL_TERMS[k] if promo.get(k) is None else promo[k]
    unknown = sorted(set(promo) - set(values) - {"weekly_evidence", "label_coverage_scope"})
    errors += [f"{k}:unknown_term" for k in unknown]
    values["weekly_evidence"] = promo.get("weekly_evidence") or "strict"
    values["label_coverage_scope"] = promo.get("label_coverage_scope") or "aggregate"
    if values["weekly_evidence"] not in ("strict", "proxy"):
        errors.append("weekly_evidence:expected_strict_or_proxy")
    if values["label_coverage_scope"] not in ("aggregate", "daily"):
        errors.append("label_coverage_scope:expected_aggregate_or_daily")
    days, weeks = values["min_forward_days"], values["min_weeks"]
    if not errors and isinstance(days, int) and isinstance(weeks, int):
        need = _sessions_for_weeks(weeks)
        if days + values["extension_days"] < need:
            errors.append(f"unreachable:min_weeks={weeks}_needs_{need}_sessions")
    for k, kind in (("min_common_coverage", "fraction"), ("long_lookback_days", "positive_int")):
        if evo.get(k) is not None and (why := _term_error(k, evo[k], kind)):
            errors.append(why)
    rules = gate_rules(evo)
    errors += rules["errors"]
    explicit = set(evo["_explicit"]) if "_explicit" in evo else set(evo)
    gate = {k: evo.get(k) for k in GATE_KEYS if k != "promote_long_max_icir_drop" or k in explicit or
            "promote_long_icir_lift" not in explicit}
    gate["_explicit"] = sorted(k for k in GATE_KEYS if k in explicit and evo.get(k) is not None)
    body = {"protocol": TERMS_PROTOCOL, "gate": gate, "rules": rules, "promotion": values,
            "hard": ["unpaired_days", "forward_valid_days", "coverage_of_live_pool", "label_coverage",
                     "same_execution_scope", *rules["rules"], "weekly_evidence", "weeks", "net_gain",
                     "drawdown_worsening"],
            "diagnostic": ["cost_stress", "bootstrap_interval", "without_best_week", "risk_matched",
                           "diagnostic_scopes", "by_regime"],
            "spec": {k: {"unit": u, "direction": d, "source": f"config:evolution.promotion.{k}"
                         if promo.get(k) is not None else "unset"} for k, (u, d, _) in TERM_SPEC.items()},
            "missing": [k for k in REQUIRED_TERMS if promo.get(k) is None], "errors": errors}
    return {**body, "ready": not body["missing"] and not errors, "digest": _digest(body)}


def _sessions_for_weeks(weeks: int) -> int:
    # One anchoring week, every counted week, and the slack of starting midweek.
    return 5 * weeks + 5


def weekly_params(cfg: dict[str, Any]) -> dict[str, Any]:
    from app.services.order_rules import BUY_FEE_RATE, MIN_FEE, SELL_FEE_RATE
    from app.services.production import weekly_replay as wr
    from app.services.rebalance_service import STRATEGY_PRESETS

    conf = ((cfg.get("capabilities") or {}).get("portfolio") or {}).get("weekly_replay") or {}
    preset = STRATEGY_PRESETS[conf.get("preset", "top10")]
    params = {k: conf.get(k, preset[k]) for k in ("topk", "n_drop", "max_per_l2", "rebalance_weekday")}
    params["use_inverse_vol"] = bool(conf.get("use_inverse_vol", True))
    return {"protocol": wr.PROTOCOL, "params": params, "cash": float(conf.get("cash", 300_000)),
            "fees": {"buy": BUY_FEE_RATE, "sell": SELL_FEE_RATE, "min": MIN_FEE},
            "benchmark": (cfg.get("market") or {}).get("benchmark")}


def trading_identity(cfg: dict[str, Any]) -> str:
    from app.services.production.universe import ExecutionScope

    return _digest([weekly_params(cfg), ExecutionScope.from_cfg(cfg).scope_id, label_id(cfg.get("label"))])


def freeze_window(cfg: dict[str, Any], forward_after: str, promo: dict[str, Any]) -> dict[str, Any]:
    """The whole forward schedule, fixed before any forward result exists."""
    from app.services.production.evaluation_contract import label_horizon
    from app.services.production.time_contract import exchange_calendar

    days, src = exchange_calendar(cfg)
    ahead = [d for d in days if d > forward_after]
    n = int(promo["min_forward_days"]) + int(promo["extension_days"])
    h, grace = label_horizon(cfg), int(promo["decision_grace_sessions"])
    if len(ahead) < n + h + grace:
        return {"error": f"calendar_too_short:{src}:{len(ahead)}<{n + h + grace}"}
    window = ahead[:n]
    ends = [d for d, nxt in zip(ahead[:n + 1], ahead[1:n + 2]) if pd.Timestamp(d).isocalendar()[:2] !=
            pd.Timestamp(nxt).isocalendar()[:2]]
    if len(ends) - 1 < int(promo["min_weeks"]):
        return {"error": f"unreachable:min_weeks={promo['min_weeks']}_calendar_allows_{max(0, len(ends) - 1)}"}
    return {"start": window[0], "end": window[-1], "sessions": window, "calendar_source": src,
            "mature_on": ahead[n - 1 + h], "deadline": ahead[n - 1 + h + grace], "label_horizon": h,
            "week_ends": ends, "max_missing_days": int(promo["max_missing_days"])}


def _attempts(cfg: dict[str, Any], window: dict[str, Any]) -> int:
    log = root(cfg) / "screens.jsonl"
    key = f"{window.get('start')}..{window.get('end')}"
    rows = [json.loads(x) for x in log.read_text().splitlines()] if log.is_file() else []
    return sum(r["window"] == key for r in rows)


def offer(cfg: dict[str, Any], cid: str, screen: dict[str, Any], evo: dict[str, Any], *,
          base_bundle: str | None, base_release: str | None, selection: dict[str, Any] | None = None) -> dict[str, Any]:
    """Record the ranking screen and put a passing candidate into shadow."""
    from app.services.production.evaluation_contract import check_weights, last_mature_date
    from app.services.production.time_contract import provider_calendar
    from app.services.production.universe import ExecutionScope

    c = open_candidate(cfg, cid, verify=True)
    if c["manifest"]["research"]:
        return _summary(c)
    window = (screen.get("short") or {}).get("range") or {}
    attempt = _attempts(cfg, window) + 1
    with (root(cfg) / "screens.jsonl").open("a") as f:
        f.write(json.dumps({"candidate_id": cid, "window": f"{window.get('start')}..{window.get('end')}",
                            "passed": bool(screen.get("promote")), "source": c["manifest"]["source"]}) + "\n")
    _json(c["path"] / "screen.json", {**screen, "attempt_on_window": attempt, "selection_window": selection})
    terms = acceptance_terms(evo)
    incomplete = [s for s in c["meta"].get("skipped_models") or [] if ":fit_error:" in s]
    w, bounds = c["meta"].get("ensemble_weights"), c["meta"].get("weight_bounds")
    bad_w = check_weights(w, min_weight=bounds[0], max_weight=bounds[1]) if w and bounds else []
    reason = None
    if incomplete or c["meta"].get("ensemble_weight_fallback"):
        reason = f"incomplete_ensemble:{incomplete or c['meta'].get('ensemble_weight_fallback')}"
    elif bad_w:
        reason = f"invalid_weights:{','.join(bad_w)}"
    elif c["manifest"]["label_id"] != label_id(cfg.get("label")):
        reason = "label_differs_from_production"
    elif not screen.get("promote"):
        reason = screen.get("reason")
    if reason and str(reason).startswith("pending:config:"):
        reason = None
    if reason:
        status = "pending" if str(reason).startswith("pending:") else "rejected"
        _set_state(c, status, reason=reason, screen_attempt=attempt, terms=terms)
        return _summary(c)
    scope = ExecutionScope.from_cfg(cfg)
    frozen = _now()
    cal = provider_calendar(cfg["paths"]["provider_uri"])
    after = max(cal[-1], frozen[:10])
    plan = freeze_window(cfg, after, terms["promotion"]) if terms["ready"] else {}
    study = None
    if terms["missing"]:
        study = "terms_missing:" + ",".join(terms["missing"])
    elif terms["errors"]:
        study = "terms_invalid:" + ",".join(terms["errors"])
    elif not scope.verified:
        study = f"scope_unverified:{scope.reason}"
    elif plan.get("error"):
        study = plan["error"]
    if study:
        _set_state(c, "research_only", reason=study, terms=terms, screen_attempt=attempt, selection_window=selection)
        return _summary(c)
    with publish_lock(cfg):
        if active(cfg) is not None:
            _set_state(c, "research_only", reason="another_candidate_in_shadow", screen_attempt=attempt)
            return _summary(c)
        if bundle_id(cfg) != base_bundle:
            _set_state(c, "invalidated", reason="live_bundle_changed", screen_attempt=attempt)
            return _summary(c)
        live = open_current(cfg)
        pin_release(cfg, live.release_id, role="candidate_base")
        _atomic_bytes(c["path"] / "base_replay.pkl", pickle.dumps(live.load(PRED)))
        _set_state(c, "shadow", reason="collecting_forward_sample", frozen_at=frozen, forward_after=after,
                   terms=terms, window=plan, scope_id=scope.scope_id, trading=trading_identity(cfg),
                   trading_params=weekly_params(cfg),
                   long_window={"end": last_mature_date(cfg, cal), "days": int(evo.get("long_lookback_days") or 252),
                                "data_version": data_version(cfg), "base_release": live.release_id,
                                "base_sha256": _sha256(c["path"] / "base_replay.pkl"),
                                "candidate_sha256": c["manifest"]["files"][PRED]["sha256"]},
                   base_bundle=base_bundle, base_release=base_release, screen_attempt=attempt,
                   selection_window=selection, retries=0)
        _json(root(cfg) / ACTIVE, {"candidate_id": cid, "since": frozen})
    return _summary(c)


def _predict(cfg: dict[str, Any], c: dict[str, Any], end: str) -> pd.DataFrame:
    from app.services.production.common import ensure_qlib
    from app.services.production.online import _check_coverage, _predict_live_members, blend_scope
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
    blend: dict[str, Any] = {}
    out = combine_ensemble(pred_map, weights=weights, norm=m.get("ensemble_norm") or "zscore",
                           ema_span=int(m.get("ensemble_ema_span") or 1), diagnostics=blend,
                           scope=blend_scope(cfg, end))
    _check_coverage(cfg, blend)
    return out


@contextmanager
def _shadow_lock(c: dict[str, Any]):
    d = c["path"] / "shadow"
    (d / "days").mkdir(parents=True, exist_ok=True)
    with (d / ".lock").open("a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def shadow_manifest(c: dict[str, Any]) -> dict[str, Any]:
    d = c["path"] / "shadow"
    man = _read(d / "manifest.json")
    ident = _digest([c["candidate_id"], c["manifest"]["model_version"], c["state"].get("frozen_at")])
    if man is None:
        return {"identity": ident, "candidate_id": c["candidate_id"], "days": {}}
    if man.get("identity") != ident:
        raise PublishError("shadow manifest belongs to another candidate")
    for day, e in man["days"].items():
        f = d / "days" / e["file"]
        if not f.is_file() or _sha256(f) != e["sha256"]:
            raise PublishError(f"shadow {day} does not match its manifest")
    return man


def _forward(c: dict[str, Any]) -> tuple[pd.DataFrame | None, dict[str, dict[str, Any]]]:
    days = shadow_manifest(c)["days"]
    if not days:
        return None, {}
    rows = [_load(c["path"] / "shadow" / "days" / days[k]["file"]) for k in sorted(days)]
    return pd.concat(rows).sort_index(), days


def commit_shadow(cfg: dict[str, Any], c: dict[str, Any], day: str, rows: pd.DataFrame, *,
                  generated_at: str, used_data: str | None) -> dict[str, Any]:
    """Store one immutable cross-section, then publish it through the manifest."""
    from app.services.production.time_contract import exchange_calendar, next_session

    rows = rows[["score"]].sort_index()
    content = section_digest(rows)
    with _shadow_lock(c):
        man = shadow_manifest(c)
        prior = man["days"].get(day)
        d = c["path"] / "shadow"
        if prior:
            if prior["digest"] == content:
                return prior
            with (d / "conflicts.jsonl").open("a") as f:
                f.write(json.dumps({"day": day, "kept": prior["digest"], "refused": content, "at": _now()}) + "\n")
            raise PublishError(f"shadow {day} is already frozen with different scores")
        if day <= c["state"]["forward_after"]:
            raise PublishError(f"shadow {day} is not after the freeze {c['state']['forward_after']}")
        name = f"{day}-{content}.pkl"
        _atomic_bytes(d / "days" / name, pickle.dumps(rows))
        stored = _now()
        nxt = next_session(exchange_calendar(cfg)[0], day)
        avail = max(generated_at, stored)
        entry = {"file": name, "sha256": _sha256(d / "days" / name), "digest": content, "n": int(len(rows)),
                 "generated_at": generated_at, "persisted_at": stored,
                 "available_at": max(avail, f"{nxt} 09:30:00") if nxt else None,
                 "data_version": used_data, "label_id": c["manifest"]["label_id"],
                 "model_version": c["manifest"]["model_version"], "scope_id": c["state"].get("scope_id"),
                 "weights": c["meta"].get("ensemble_weights"), "candidate_id": c["candidate_id"]}
        _json(d / "manifest.json", {**man, "days": {**man["days"], day: entry}})
        return entry


def _extend_shadow(cfg: dict[str, Any], c: dict[str, Any], cal: list[str]) -> pd.DataFrame | None:
    """Append this session's cross-section; earlier shadow dates are never rewritten."""
    ledger = shadow_manifest(c)["days"]
    last = max(ledger) if ledger else c["state"]["forward_after"]
    today = cal[-1]
    # Only the current session is genuinely forward; gaps from missed runs stay gaps.
    if today <= last or today not in c["state"]["window"]["sessions"]:
        return None
    used = data_version(cfg)
    pred = _predict(cfg, c, today)
    generated = _now()
    rows = _rows_on(pred, [today])
    if rows.empty:
        raise PublishError(f"candidate produced no scores for {today}")
    commit_shadow(cfg, c, today, rows, generated_at=generated, used_data=used)
    return pred


def pair_days(cfg: dict[str, Any], c: dict[str, Any], rel, official: pd.DataFrame) -> list[dict[str, Any]]:
    """Per frozen session: whether both sides were usable at the same decision cutoff."""
    from app.services.production.time_contract import exchange_calendar, next_session

    st = c["state"]
    sessions = st["window"]["sessions"]
    owners = official_days(cfg, rel, sessions, official=official)
    ledger = shadow_manifest(c)["days"]
    cal = exchange_calendar(cfg)[0]
    want_label = label_id(cfg.get("label"))
    out = []
    for d in sessions:
        o, s = owners[d], ledger.get(d)
        nxt = next_session(cal, d)
        cutoff = f"{nxt} {PLAN_TIME}" if nxt else None
        why = []
        if d <= st["forward_after"]:
            why.append("before_freeze")
        if cutoff is None:
            why.append("calendar_unknown")
        if o.get("problem"):
            why.append(f"official:{o['problem']}")
        else:
            if o.get("bundle") != st.get("base_bundle"):
                why.append("official:other_bundle")
            if o.get("label_id") != want_label:
                why.append("official:other_label")
            if cutoff and (o["published_at"] > cutoff or o["effective_from"] > cutoff):
                why.append("official:not_effective_by_cutoff")
        if s is None:
            why.append("shadow:missing")
        elif not s.get("available_at"):
            why.append("shadow:timestamp_missing")
        else:
            if cutoff and s["available_at"] > cutoff:
                why.append("shadow:late")
            if s.get("label_id") != want_label:
                why.append("shadow:other_label")
            if s.get("scope_id") != st.get("scope_id"):
                why.append("shadow:other_scope")
            if not o.get("problem") and s.get("data_version") != o.get("data_version"):
                why.append("data_version_mismatch")
        out.append({"session": d, "cutoff": cutoff, "paired": not why, "reasons": why,
                    "official": {k: o.get(k) for k in ("owner", "container", "published_at", "effective_from",
                                                       "model_version", "data_version", "digest", "bundle")},
                    "shadow": None if s is None else {k: s.get(k) for k in (
                        "candidate_id", "generated_at", "persisted_at", "available_at", "model_version",
                        "data_version", "digest", "sha256")}})
    return out


def _criterion(name: str, value: Any, limit: Any, direction: str = ">=", *, unit: str | None = None,
               source: str | None = None, denominator: Any = None, why: str | None = None) -> dict[str, Any]:
    if limit is None:
        result = "undefined_threshold"
    elif value is None or (isinstance(value, float) and not math.isfinite(value)):
        result = "missing"
    else:
        result = "pass" if (value >= limit if direction == ">=" else value <= limit) else "fail"
    return {"name": name, "value": value, "threshold": limit, "direction": direction, "result": result,
            "unit": unit, "source": source, "denominator": denominator, "role": "hard",
            **({"detail": why} if why else {})}


def weekly_comparison(cfg: dict[str, Any], base: pd.DataFrame, other: pd.DataFrame, start: str,
                      end: str, *, pairs: list[dict[str, Any]] | None = None,
                      frozen: dict[str, Any] | None = None, prior: pd.DataFrame | None = None,
                      detail_dir: Path | None = None) -> dict[str, Any]:
    from app.services.production import intraday_quotes as iq
    from app.services.production import weekly_replay as wr
    from app.services.production.backtest_contract import BacktestBlocked, BacktestSignal
    from app.services.production.common import ensure_qlib
    from app.services.production.time_contract import exchange_calendar, provider_calendar
    from app.services.production.universe import ExecutionScope, filter_pred_tradeable
    from app.services.production.evaluation_contract import _slice

    ensure_qlib(cfg)
    frozen = frozen or weekly_params(cfg)
    if frozen["protocol"] != wr.PROTOCOL:
        raise RuntimeError(f"weekly protocol changed: {frozen['protocol']} -> {wr.PROTOCOL}")
    params, cash = frozen["params"], frozen["cash"]
    cal = provider_calendar(cfg["paths"]["provider_uri"])
    scope = ExecutionScope.from_cfg(cfg)
    a, b = ((scope.restrict(_slice(x, start, end)) if scope.verified else filter_pred_tradeable(_slice(x, start, end),
                                                                                              cfg))
            for x in (base, other))
    first = next(i for i, d in enumerate(cal) if d >= start)
    last = min(len(cal) - 1, next(i for i, d in enumerate(cal) if d >= end) + 1)
    hist = None
    if prior is not None and first > 60:
        h = _slice(prior, cal[max(0, first - 120)], cal[first - 1])
        hist = scope.restrict(h) if scope.verified else filter_pred_tradeable(h, cfg)
    codes = sorted({str(i) for x in (a, b, hist) if x is not None
                    for i in x.index.get_level_values("instrument").unique()})
    m = wr.load_market(codes, cal[max(0, first - (210 if hist is not None else 90))], cal[last], frozen["benchmark"])
    industry, meta = wr._industry_snapshot(cfg)
    ahead = [d for d in exchange_calendar(cfg)[0] if d > cal[-1]]
    kw = dict(industry=industry, params=params, cash=cash, calendar=[*cal, *ahead], stress=True,
              prior=BacktestSignal(hist, None) if hist is not None and len(hist) else None)
    gaps: list[Any] = []
    window = None
    if pairs is None:
        sig_a, sig_b = BacktestSignal(a, None), BacktestSignal(b, None)
        gaps.append("no_pair_provenance")
    else:
        def sources(side: str) -> dict[str, Any]:
            rows = {}
            for p in pairs:
                src = dict(p.get(side) or {})
                at = src.get("available_at") or max(src.get("published_at") or "", src.get("effective_from") or "")
                rows[p["session"]] = {**src, "available_at": at or None,
                                      "problem": None if p["paired"] else ";".join(p["reasons"])}
            return rows
        sig_a = BacktestSignal(a, None, sources=sources("official"), strict=True)
        sig_b = BacktestSignal(b, None, sources=sources("shadow"), strict=True)
        window = (start, end)
    store = iq.store_root(cfg)
    used: dict[str, str] = {}
    strict = {}
    if pairs is not None:
        strict = {"quotes": wr.file_quotes(store, used), "industry_at": lambda d: iq.load_industry(store, d)}
    try:
        res = wr.compare_signals(sig_a, sig_b, m, window=window, **strict, **kw)
    except BacktestBlocked as e:
        if e.reason == "no_paired_decisions":
            return {"protocol": wr.PROTOCOL, "params": params, "evidence_mode": "none",
                    "evidence_gap": [{"reason": e.reason, "detail": e.detail}],
                    "decisions": e.detail.get("decisions", [])}
        if not e.reason.startswith("quote_"):
            raise
        gaps.append({"reason": e.reason, "detail": e.detail})
        used.clear()
        res = wr.compare_signals(sig_a, sig_b, m, window=window, **kw)
    if not scope.verified:
        gaps.append({"reason": "membership_unverified", "detail": scope.reason})
    unpaired = [d for d in res["decisions"] if not d["paired"]]
    if unpaired:
        gaps.append({"reason": "unpaired_decisions", "decisions": unpaired})
    for mode in ("frozen_exposure", "dynamic_exposure"):
        pr = res[mode]["paired"]
        if pr["unmatched"] or pr["gaps"]:
            gaps.append({"reason": "broken_weeks", "mode": mode, "unmatched": pr["unmatched"], "gaps": pr["gaps"]})
    out: dict[str, Any] = {"protocol": wr.PROTOCOL, "params": params, "fees": frozen["fees"], "cash": cash,
                           "window": res["signal_window"], "decisions": res["decisions"],
                           "industry": meta, "scope": scope.describe(), "data_version": data_version(cfg),
                           "evidence_mode": "strict" if not gaps else "proxy", "evidence_gap": gaps or None,
                           "risk_matched": res["risk_matched"],
                           "intraday_quotes": used or None,
                           "industry_basis": "captured_with_plan_quotes" if used else "current_snapshot",
                           "st_basis": "name_on_captured_quote" if used else "unavailable"}
    if detail_dir is not None:
        out["details"] = save_weekly_details(Path(detail_dir), res)
    keep = ("start", "end", "total_return", "net_excess_return", "max_drawdown", "total_fees", "turnover",
            "cost_stress", "unfilled_rate", "quote_coverage", "n_orders", "n_filled", "worst_week", "benchmark_return",
            "avg_target_exposure", "avg_daily_exposure", "volatility", "excluded_weeks", "stale_valuation",
            "open_stale", "n_rebalances", "n_review_cancelled", "unrebalanced_weeks", "holiday_skips",
            "max_single_l2_weight", "avg_holding_corr_20d", "pnl_contribution", "exposure_path", "quotes",
            "final_equity")
    for mode in ("frozen_exposure", "dynamic_exposure"):
        x, y, pr = res[mode]["base"], res[mode]["other"], res[mode]["paired"]
        sa, sb = pr["span_base"], pr["span_other"]
        sens = pr.get("sensitivity") or {}
        out[mode] = {"base": {k: x.get(k) for k in keep}, "other": {k: y.get(k) for k in keep},
                     "span_base": sa, "span_other": sb, "n_weeks": len(pr["weeks"]),
                     "net_gain": sb["cumulative"] - sa["cumulative"] if pr["weeks"] else None,
                     "drawdown_worsening": sa["max_drawdown"] - sb["max_drawdown"] if pr["weeks"] else None,
                     "mean_weekly_gain": sens.get("mean_diff"),
                     "mean_weekly_gain_without_best": sens.get("mean_diff_without_best"),
                     "resimulated_cost_stress": res[mode].get("resimulated_cost_stress"), "paired": pr}
    s_ = (out["frozen_exposure"]["paired"].get("sensitivity") or {})
    out["disclosure"] = {"sign_flips_without_best_week": s_.get("sign_flips"),
                         "best_week": s_.get("best_week"),
                         "cost_stress": out["frozen_exposure"]["resimulated_cost_stress"]}
    return out


def save_weekly_details(root: Path, res: dict[str, Any]) -> dict[str, Any]:
    """Persist every fill and daily NAV in a content-addressed directory."""
    blobs: dict[str, bytes] = {}
    for mode in ("frozen_exposure", "dynamic_exposure"):
        for side in ("base", "other"):
            x = res[mode][side]
            body = {"ledger": x["ledger"],
                    "closing_corporate_actions": x["closing_corporate_actions"],
                    "nav": [[str(d.date()), float(v)] for d, v in x["nav"].items()]}
            blobs[f"{mode}_{side}.json"] = json.dumps(body, ensure_ascii=False, sort_keys=True,
                                                      default=str).encode("utf-8")
    files = {k: hashlib.sha256(v).hexdigest() for k, v in blobs.items()}
    key = _digest(files)[:16]
    for k, v in blobs.items():
        _atomic_bytes(root / key / k, v)
    return {"dir": key, "files": files}


def weekly_details_problem(root: Path, details: dict[str, Any] | None) -> str | None:
    if not details or not details.get("files"):
        return "weekly_details_missing"
    key = str(details.get("dir") or "")
    if not key or Path(key).name != key:
        return "weekly_details_missing"
    for name, sha in details["files"].items():
        f = root / key / name
        if Path(name).name != name or not f.is_file() or _sha256(f) != sha:
            return f"weekly_details_altered:{name}"
    return None


class RetryLater(RuntimeError):
    def __init__(self, stage: str, err: Any):
        super().__init__(f"{stage}: {err}")
        self.stage = stage


def _same_scope(cfg: dict[str, Any], live: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    """The candidate must be trained and blended over the pool the desk trades."""
    from app.services.production.universe import scopes

    want = scopes(cfg)["execution_pool"]
    own, base = meta.get("instruments"), live.get("instruments")
    row = {"name": "same_execution_scope", "value": own, "threshold": want, "direction": "==", "base": base,
           "role": "hard", "source": "market.execution_instruments"}
    if not own or not base:
        return {**row, "result": "missing", "detail": "scope_undeclared"}
    own_exec = (meta.get("scope") or {}).get("execution_pool", want)
    base_exec = (live.get("scope") or {}).get("execution_pool", want)
    ok = own == base and own_exec == base_exec == want
    return {**row, "result": "pass" if ok else "fail"}


def evaluate_candidate(cfg: dict[str, Any], c: dict[str, Any]) -> dict[str, Any]:
    """Conjunctive acceptance on the forward window fixed at freeze time."""
    from app.services.production import evolve
    from app.services.production.evaluation_contract import compare_on_common_sample, threshold
    from app.services.production.time_contract import provider_calendar

    st = c["state"]
    terms, win = st["terms"], st["window"]
    gate = {k: v for k, v in terms["gate"].items() if v is not None}
    promo, spec = terms["promotion"], terms["spec"]
    rel = open_current(cfg)
    official = rel.load(OFFICIAL)
    pairs = pair_days(cfg, c, rel, official)
    paired = [x["session"] for x in pairs if x["paired"]]
    fwd, _ = _forward(c)
    report: dict[str, Any] = {"artifact": "candidate_acceptance", "candidate_id": c["candidate_id"],
                              "base_release": rel.release_id,
                              "evaluated_at": _now(), "terms": terms, "window": win, "pairs": pairs,
                              "data_version": data_version(cfg), "trading": trading_identity(cfg),
                              "inputs_digest": _pair_digest(pairs)}

    def term(key, value, name=None, denominator=None, unit=None):
        return _criterion(name or key, value, promo[key], spec[key]["direction"], unit=unit or spec[key]["unit"],
                          source=spec[key]["source"], denominator=denominator)

    gap = len(pairs) - len(paired)
    allowed = int(promo["max_missing_days"]) + int(promo["extension_days"])
    crit = [_criterion("unpaired_days", gap, allowed, "<=", unit="sessions", source="frozen:max_missing_days+extension_days",
                       denominator=len(pairs))]
    report["unpaired"] = {x["session"]: x["reasons"] for x in pairs if not x["paired"]}
    if not paired:
        report.update(criteria=crit, verdict="insufficient")
        return report
    base, mine = _rows_on(official, paired), _rows_on(fwd, paired)
    min_cov = threshold(gate, "min_common_coverage", 0.9)
    need = int(promo["min_forward_days"])
    v = compare_on_common_sample(cfg, base, mine, lookback_days=len(pairs), min_coverage=0.0, min_days=1,
                                 window=(win["start"], win["end"]), diagnostics=True)
    if v.get("retryable"):
        raise RetryLater("forward_labels", v["reason"])
    report["forward"] = v
    cov = v.get("coverage") or {}
    if "champion" not in v:
        crit.append(_criterion("forward_validation", None, 0, why=v.get("reason")))
        report.update(criteria=crit, verdict="insufficient")
        return report
    days = v.get("sessions") or {}
    valid = days.get("ic_valid", cov.get("labeled_rows") and len(paired))
    crit.append(term("min_forward_days", valid, "forward_valid_days", len(pairs)))
    rows = [r for r in v.get("days") or [] if r["session"] in set(paired)]
    if rows:
        cnt = {k: sum(r[k] for r in rows) for k in ("expected", "finite_base", "finite_candidate", "finite_both",
                                                     "mature_labeled")}
        ratio = lambda a, b: cnt[a] / cnt[b] if cnt[b] else None  # noqa: E731
        coverage = min((ratio("finite_both", "finite_base") or 0.0), (ratio("finite_both", "finite_candidate") or 0.0),
                       (ratio("finite_candidate", "expected") or 0.0))
        label_cov = ratio("mature_labeled", "finite_both")
        if promo["label_coverage_scope"] == "daily":
            label_cov = min((r["mature_labeled"] / r["finite_both"] if r["finite_both"] else 0.0) for r in rows)
        den_cov, den_lab = cnt["expected"], cnt["finite_both"]
        daily = [r["mature_labeled"] / r["finite_both"] for r in rows if r["finite_both"]]
        report["label_coverage"] = {"aggregate": ratio("mature_labeled", "finite_both"),
                                    "daily_min": min(daily, default=None), "scope": promo["label_coverage_scope"],
                                    "below_floor": [r["session"] for r in rows if r["finite_both"] and
                                                    r["mature_labeled"] / r["finite_both"] < promo["min_label_coverage"]]}
    else:
        coverage = min(cov.get("champion") or 0.0, cov.get("challenger") or 0.0)
        label_cov, den_cov, den_lab = cov.get("label_coverage"), cov.get("expected"), cov.get("common_rows")
    crit.append(_criterion("coverage_of_live_pool", coverage, min_cov, unit="fraction",
                           source="frozen:min_common_coverage", denominator=den_cov))
    crit.append(term("min_label_coverage", label_cov, "label_coverage", den_lab))
    crit.append(_same_scope(cfg, rel.meta, c["meta"]))

    lw = st["long_window"]
    cal = provider_calendar(cfg["paths"]["provider_uri"])
    shadow_base = c["path"] / "base_replay.pkl"
    if _sha256(shadow_base) != lw["base_sha256"]:
        raise PublishError("frozen base replay altered")
    k = cal.index(lw["end"]) if lw["end"] in cal else -1
    if k + 1 < lw["days"]:
        lg = {"status": "pending", "reason": "insufficient_sample:long_window_unavailable"}
    else:
        lg = compare_on_common_sample(cfg, _load(shadow_base), _load(c["path"] / PRED), lookback_days=lw["days"],
                                      min_coverage=min_cov, min_days=lw["days"],
                                      window=(cal[k + 1 - lw["days"]], cal[k]))
    if lg.get("retryable"):
        raise RetryLater("long_labels", lg["reason"])
    report["long"] = lg
    ok = lg["status"] == "ok"
    crit += [{**x, "role": "hard"} for x in evolve.gate_criteria(
        v["champion"], v["challenger"], gate,
        champion_long_ev=lg["champion"] if ok else None, challenger_long_ev=lg["challenger"] if ok else None)]

    try:
        wk = weekly_comparison(cfg, base, mine, win["start"], win["end"], pairs=pairs, frozen=st.get("trading_params"),
                               prior=_load(shadow_base), detail_dir=c["path"] / "weekly_details")
    except Exception as e:
        raise RetryLater("weekly_comparison", e) from e
    report["weekly"] = wk
    evidence = wk.get("evidence_mode")
    if promo["weekly_evidence"] == "strict":
        crit.append({"name": "weekly_evidence", "value": evidence, "threshold": "strict", "direction": "==",
                     "result": "pass" if evidence == "strict" else "missing", "role": "hard",
                     "source": "frozen:weekly_evidence", "detail": wk.get("evidence_gap")})
    for mode in ("frozen_exposure", "dynamic_exposure"):
        w = wk.get(mode) or {}
        n_w = w.get("n_weeks")
        crit.append(term("min_weeks", n_w, f"{mode}.weeks", n_w))
        crit.append(term("min_net_gain", w.get("net_gain"), f"{mode}.net_gain", n_w))
        crit.append(term("max_drawdown_worsening", w.get("drawdown_worsening"), f"{mode}.drawdown_worsening", n_w))
    report["diagnostics"] = wk.get("disclosure")
    short_sample = {"forward_valid_days", "unpaired_days"} | {f"{m}.weeks" for m in ("frozen_exposure",
                                                                                     "dynamic_exposure")}
    failed = [x for x in crit if x["result"] == "fail"]
    if any(x["name"] not in short_sample for x in failed):
        verdict = "rejected"
    elif failed:
        verdict = "insufficient"
    elif any(x["result"] != "pass" for x in crit):
        verdict = "insufficient" if any(x["name"] == "weekly_evidence" and x["result"] != "pass" for x in crit) \
            else "pending"
    else:
        verdict = "awaiting_approval"
    report.update({"criteria": crit, "verdict": verdict, "status": verdict, "asof": win["end"]})
    return report


def _pair_digest(pairs: list[dict[str, Any]]) -> str:
    return _digest([{**x, "official": {k: v for k, v in x["official"].items() if k != "container"}} for x in pairs])


def _invalidate_reason(cfg: dict[str, Any], st: dict[str, Any]) -> str | None:
    if bundle_id(cfg) != st.get("base_bundle"):
        return "live_bundle_changed"
    if (st.get("terms") or {}).get("protocol") != TERMS_PROTOCOL or not st.get("window"):
        return "terms_protocol_outdated"
    t = st["terms"]
    if _digest({k: v for k, v in t.items() if k not in ("ready", "digest")}) != t.get("digest"):
        return "terms_altered"
    if trading_identity(cfg) != st.get("trading"):
        return "trading_rules_changed"
    return None


def _ahead(cfg: dict[str, Any], day: str, n: int) -> str | None:
    from app.services.production.time_contract import exchange_calendar, next_session

    return next_session(exchange_calendar(cfg)[0], day, n)


def advance(cfg: dict[str, Any]) -> dict[str, Any]:
    """Daily shadow step for the single active candidate; never publishes."""
    from app.services.production.evaluation_contract import last_mature_date
    from app.services.production.time_contract import provider_calendar

    recover_approval(cfg)
    recover_rollback(cfg)
    c = active(cfg)
    if c is None:
        return {"ok": True, "skipped": True, "reason": "no_active_candidate"}
    st = c["state"]
    why = None if st["status"] == "research_comparison" and not st.get("window") else _invalidate_reason(cfg, st)
    if why:
        _set_state(c, "invalidated", reason=why)
        return {"ok": True, **_summary(c)}
    if st["status"] != "shadow":
        return {"ok": True, **_summary(c), **({"held_by_legacy": True} if st["status"] == "research_comparison" else {})}
    cal = provider_calendar(cfg["paths"]["provider_uri"])
    win = st["window"]
    _extend_shadow(cfg, c, cal)
    ledger = shadow_manifest(c)["days"]
    cutoff = last_mature_date(cfg, cal)
    mature = [d for d in ledger if d <= cutoff]
    seen = [d for d in win["sessions"] if d <= cal[-1]]
    weeks_done = [d for d in win["week_ends"][1:] if d <= cal[-1]]
    _set_state(c, "shadow", forward_days=len(ledger), mature_forward_days=len(mature),
               required_forward_days=st["terms"]["promotion"]["min_forward_days"],
               required_weeks=st["terms"]["promotion"]["min_weeks"], elapsed_weeks=len(weeks_done),
               first_forward_date=min(ledger) if ledger else None, earliest_maturity=win["mature_on"],
               next_maturity=next((cal[cal.index(d) + win["label_horizon"]] if cal.index(d) + win["label_horizon"]
                                   < len(cal) else _ahead(cfg, d, win["label_horizon"])
                                   for d in sorted(ledger) if d > cutoff and d in cal), None),
               missing_dates=[d for d in seen if d not in ledger])
    if cal[-1] < win["mature_on"]:
        return {"ok": True, **_summary(c)}
    prior = _read(c["path"] / "acceptance.json")
    retries = int(st.get("retries") or 0)
    limit = int(st["terms"]["promotion"]["max_retries"])
    try:
        rep = evaluate_candidate(cfg, c)
    except RetryLater as e:
        retries += 1
        _set_state(c, "shadow" if retries < limit else "insufficient", retries=retries,
                   reason=f"retry_{retries}/{limit}:{e.stage}", last_error=str(e),
                   next_step="retry_same_window" if retries < limit else "inspect_and_restage")
        return {"ok": retries < limit, "error": str(e), **_summary(c)}
    rep["checked_through"] = cal[-1]
    rep["attempt"] = (prior or {}).get("attempt", 0) + 1
    _json(c["path"] / "acceptance.json", rep)
    fails = [x["name"] for x in rep["criteria"] if x["result"] != "pass"]
    status = rep["verdict"]
    if status == "pending":
        status = "shadow" if cal[-1] < win["deadline"] else "insufficient"
    _set_state(c, status, reason=f"{rep['verdict']}:{','.join(fails)}" if fails else rep["verdict"],
               acceptance_sha256=_sha256(c["path"] / "acceptance.json"), decided_on=cal[-1])
    return {"ok": True, **_summary(c)}


def _finish_approval(cfg: dict[str, Any], c: dict[str, Any], intent: dict[str, Any], rid: str) -> None:
    _json(Path(cfg["paths"]["state_dir"]) / "last_promotion.json",
          {"candidate_id": c["candidate_id"], "release_id": rid, "approver": intent["approver"],
           "note": intent["note"], "at": intent["at"], "previous_release": intent["previous_release"],
           "previous_model_version": intent["previous_model_version"]})
    _set_state(c, "activated", reason=f"approved_by:{intent['approver']}", release_id=rid, approved_at=intent["at"])


def recover_approval(cfg: dict[str, Any]) -> str | None:
    """Complete the bookkeeping of an approval whose release was already switched in."""
    from app.services.production.publication import releases_root

    if not root(cfg).is_dir():
        return None
    ptr = (_read(root(cfg) / ACTIVE) or {}).get("candidate_id")
    if not ptr:
        return None
    c = open_candidate(cfg, ptr)
    intent = c["state"].get("approval_intent")
    if c["state"]["status"] != "awaiting_approval" or not intent:
        return None
    rid, seen = current_release_id(cfg), set()
    while rid and rid not in seen and rid != intent["previous_release"]:
        seen.add(rid)
        rel = open_release(cfg, rid)
        if rel.meta.get("producer", "").startswith("approve_") and rel.meta.get("candidate_id") == ptr:
            from app.services.production import evolve

            evolve._drop_swapped_out(Path(cfg["paths"]["signal_dir"]) / "models")
            _finish_approval(cfg, c, intent, rid)
            return rid
        parent = rel.manifest.get("parent")
        rid = parent if parent and (releases_root(cfg) / parent / "manifest.json").is_file() else None
    return None


def approve(cfg: dict[str, Any], cid: str, *, approver: str, note: str = "") -> dict[str, Any]:
    """The only path from a candidate to the live signal."""
    from app.services.production import evolve
    from app.services.production.time_contract import provider_calendar

    approver = (approver or "").strip()
    if not approver:
        raise PublishError("approval needs a named approver")
    recover_approval(cfg)
    c = open_candidate(cfg, cid, verify=True)
    st = c["state"]
    ptr = (_read(root(cfg) / ACTIVE) or {}).get("candidate_id")
    if st["status"] != "awaiting_approval" or ptr != cid:
        raise PublishError(f"candidate is {st['status']}; only an accepted candidate can be approved")
    acc = c["path"] / "acceptance.json"
    rep = _read(acc) if acc.is_file() else {}
    if not rep or _sha256(acc) != st.get("acceptance_sha256") or rep.get("verdict") != "awaiting_approval":
        raise PublishError("acceptance report missing or altered")
    base = current_release_id(cfg)
    why = _invalidate_reason(cfg, st)
    if why == "live_bundle_changed":
        _set_state(c, "invalidated", reason=why)
        raise PublishError("live models or weights changed since the candidate was frozen")
    cal = provider_calendar(cfg["paths"]["provider_uri"])
    if not why:
        decided = st.get("decided_on")
        age = sum(d > decided for d in cal) if decided else None
        if age is None or age > st["terms"]["promotion"]["evidence_valid_sessions"]:
            why = "evidence_expired"
    if not why:
        rel_now = open_current(cfg)
        if rep.get("terms") != st["terms"] or rep.get("inputs_digest") != _pair_digest(
                pair_days(cfg, c, rel_now, rel_now.load(OFFICIAL))):
            why = "evidence_changed"
    if not why:
        wk = rep.get("weekly") or {}
        why = weekly_details_problem(c["path"] / "weekly_details", wk.get("details"))
        if not why and wk.get("intraday_quotes"):
            from app.services.production import intraday_quotes as iq
            from app.services.production.backtest_contract import BacktestBlocked

            for k, sha in wk["intraday_quotes"].items():
                day, stage = k.split("/")
                try:
                    same = iq.load_stage(iq.store_root(cfg), day, stage)[1]["sha256"] == sha
                except BacktestBlocked:
                    same = False
                if not same:
                    why = f"intraday_quotes_changed:{k}"
                    break
    if why:
        _set_state(c, "invalidated", reason=why)
        raise PublishError(f"candidate invalidated: {why}")
    from app.services.production.factor_promote import frozen_feature_problems

    stale = frozen_feature_problems(cfg, c["meta"].get("extra_feature_ids") or {}) \
        if c["meta"].get("extra_feature_ids") else []
    if stale and c["manifest"]["owns_models"]:
        raise PublishError(f"candidate uses factors no longer allowed for training: {stale}")
    if c["manifest"]["owns_models"]:
        from app.services.production.factor_promote import load_extra_features
        from app.services.production.factor_contract import validate_factor

        allowed = {validate_factor(f["expression"]).factor_id for f in load_extra_features(cfg)}
        held = sorted(n for n, i in (c["meta"].get("extra_feature_ids") or {}).items() if i not in allowed)
        if held:
            raise PublishError(f"candidate uses factors no longer allowed for training: {held}")
    from app.services.production.universe import ExecutionScope

    used = data_version(cfg)
    pred = _predict(cfg, c, cal[-1])
    snap = evolve.snapshot_champion(cfg)
    if snap.get("release_id") != base:
        raise PublishError("current release changed during approval; live signal left untouched")
    previous_models = model_version(evolve._champion_dir(cfg) / "models")
    models = c["path"] / "models" if c["manifest"]["owns_models"] else None
    dst = Path(cfg["paths"]["signal_dir"]) / "models"
    now = _now()
    intent = {"approver": approver, "note": note, "at": now, "previous_release": base,
              "previous_model_version": previous_models}
    _set_state(c, "awaiting_approval", approval_intent=intent)
    meta = {**{k: v for k, v in c["meta"].items() if k not in (
                "input_data_version", "expected_session", "job_run_id", "data_admission", "execution_scope",
                "member_drift")},
            "expected_session": cal[-1], "input_data_version": used,
            "execution_scope": ExecutionScope.from_cfg(cfg).describe(),
            "publish": True, "promoted_at": now, "approved_by": approver, "approved_at": now,
            "approval_note": note, "generated_at": now, "model_dir": str(dst), "calendar_end": cal[-1],
            "gate_report": {"candidate_id": cid, "path": str(acc), "sha256": st["acceptance_sha256"],
                            "verdict": "awaiting_approval"}}
    rel = publish_release(cfg, pred, meta, producer=f"approve_{c['manifest']['source']}", base=base,
                          pre_commit=(lambda: evolve._swap_in_copy(models, dst)) if models else None,
                          model_dir=models)
    if models:
        evolve._drop_swapped_out(dst)
    _finish_approval(cfg, c, intent, rel["release_id"])
    try:
        from app.services.board_cache import cache_clear

        cache_clear()
    except Exception:
        pass
    return {"ok": True, "candidate_id": cid, "release_id": rel["release_id"], "previous_release": base,
            "effective_from": rel.get("effective_from")}


def recover_rollback(cfg: dict[str, Any]) -> str | None:
    from app.services.production.publication import releases_root

    path = Path(cfg["paths"]["state_dir"]) / "last_promotion.json"
    last = _read(path) or {}
    audit = last.get("rollback_intent")
    if not audit:
        return None
    rid = current_release_id(cfg)
    seen = set()
    while rid and rid not in seen and rid != last.get("release_id") and (releases_root(cfg) / rid).is_dir():
        seen.add(rid)
        rel = open_release(cfg, rid)
        if rel.meta.get("rollback") == audit:
            body = {k: v for k, v in last.items() if k != "rollback_intent"}
            _json(path, {**body, "rollback": {**audit, "release_id": rid}})
            c = open_candidate(cfg, last["candidate_id"])
            _set_state(c, "rolled_back", reason=f"rolled_back_by:{audit['by']}", rollback_release_id=rid)
            inflight = active(cfg)
            if inflight:
                _set_state(inflight, "invalidated", reason="live_bundle_changed")
            return rid
        rid = rel.manifest.get("parent")
    return None


def rollback(cfg: dict[str, Any], cid: str, *, by: str, note: str = "") -> dict[str, Any]:
    """Undo the latest approved promotion; published dates keep their scores."""
    from app.services.production import evolve

    by = (by or "").strip()
    if not by:
        raise PublishError("rollback needs a named operator")
    recover_rollback(cfg)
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
    _json(path, {**last, "rollback_intent": audit})
    out = evolve.restore_champion(cfg, base=live.release_id, extra={"rollback": audit})
    if not out.get("ok"):
        raise PublishError(out.get("error") or "rollback failed")
    last = {k: v for k, v in last.items() if k != "rollback_intent"}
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
