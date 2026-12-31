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
TERMS_PROTOCOL = "promotion_terms_v3"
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


SLICE_PROTOCOL = "long_slice_v2"
SLICE_FILE = "long_slice.pkl"
_SLICE_FIELDS = {"sessions": list, "membership": dict, "scope": dict, "pools": dict, "label": dict,
                 "calendar": list, "base": pd.DataFrame, "candidate": pd.DataFrame,
                 "settlement": dict, "price_dates": dict}


class SliceError(RuntimeError):
    """The frozen long-window inputs cannot be trusted; the candidate must be restaged."""


def _price_digest(cfg: dict[str, Any], cal: list[str], codes: list[str], lo: str, hi: str) -> str | None:
    """Digest of the raw provider prices behind the window's labels, read without the label loader."""
    import re

    import numpy as np

    from app.services.production.data_audit import read_field_window

    base = Path(cfg["paths"]["provider_uri"])
    fields = sorted(set(re.findall(r"\$([A-Za-z_]\w*)", str((cfg.get("label") or {}).get("expression") or ""))))
    if not (base / "features").is_dir() or lo not in cal or hi not in cal or cal.index(lo) > cal.index(hi):
        return None
    a, b = cal.index(lo), cal.index(hi)
    h = hashlib.sha256()
    for code in codes:
        for f in fields:
            v = read_field_window(base, code, f, a, b)
            h.update(f"{code}.{f}".encode())
            h.update(np.where(np.isfinite(v), v, np.nan).astype("<f8").tobytes())
    return h.hexdigest()[:20]


def _settlement_dates(span: list[str], sessions: list[str], entry: int, exit_: int) -> dict[str, dict[str, str]]:
    pos = {d: i for i, d in enumerate(span)}
    return {d: {"entry": span[pos[d] + entry], "exit": span[pos[d] + exit_]} for d in sessions}


def _freeze_long_slice(cfg: dict[str, Any], c: dict[str, Any], base: pd.DataFrame,
                       lw: dict[str, Any], scope: Any) -> dict[str, Any]:
    """Seal sessions, membership, scores and settled labels once; any whole-input failure raises."""
    from app.services.production import evaluate as ev
    from app.services.production.evaluation_contract import frozen_eligibility, membership_digest, planned_sessions
    from app.services.production.time_contract import label_future_offsets, provider_calendar
    from app.services.production.universe import scopes

    label = dict(cfg.get("label") or {})
    expr = label.get("expression")
    try:
        entry, exit_ = label_future_offsets(expr)
    except ValueError as e:
        raise SliceError(f"label_expression:{e}") from None
    if label.get("horizon_days") is not None and label["horizon_days"] != exit_:
        raise SliceError(f"label_expression:horizon_days={label['horizon_days']}!={exit_}")
    if label_id(label) != c["manifest"]["label_id"]:
        raise SliceError("label_expression:differs_from_candidate")
    cal = provider_calendar(cfg["paths"]["provider_uri"])
    k = cal.index(lw["end"]) if lw["end"] in cal else -1
    if k < 0 or k + exit_ >= len(cal):
        raise SliceError(f"immature_window:{lw['end']}")
    if k + 1 < lw["days"]:
        raise SliceError(f"window_too_short:{k + 1}<{lw['days']}")
    sessions = planned_sessions(cfg, cal, lookback_days=lw["days"], start=cal[k + 1 - lw["days"]], end=cal[k])
    if len(sessions) != lw["days"]:
        raise SliceError(f"window_too_short:{len(sessions)}<{lw['days']}")
    unknown = next((why for d in sessions if (why := scope.unknown_on(d))), None)
    if unknown:
        raise SliceError(f"membership_unknown:{unknown}")
    membership = {d: sorted(scope.members(d)) for d in sessions}
    E = frozen_eligibility(sessions, membership)
    if not len(E):
        raise SliceError("membership_empty")
    try:
        raw = ev.load_labels(cfg, sessions[0], sessions[-1])
    except Exception as e:
        raise SliceError(f"labels_unavailable:{e}") from None
    if not len(raw):
        raise SliceError("labels_empty")
    dts = pd.DatetimeIndex(raw.index.get_level_values("datetime"))
    if dts.max() > pd.Timestamp(sessions[-1]):
        raise SliceError(f"labels_immature:{dts.max().date()}>{sessions[-1]}")
    if not dts.isin(pd.DatetimeIndex(sessions)).all():
        raise SliceError("labels_outside_window")
    # Reindexing keeps one cell per eligible pair; unsettled cells stay NaN for the Y/C rule.
    labels = ev._plain(raw.reindex(E)).astype(float).rename("label")
    settled = int(labels.notna().sum())
    if not settled:
        raise SliceError("labels_all_unsettled")
    span = cal[k + 1 - lw["days"]:k + 1 + exit_]
    codes = sorted({x for v in membership.values() for x in v})
    body = {"protocol": SLICE_PROTOCOL, "sessions": sessions, "membership": membership,
            "membership_digest": membership_digest(membership), "scope": scope.describe(), "pools": scopes(cfg),
            "calendar": span, "calendar_end": cal[-1],
            "price_digest": _price_digest(cfg, cal, codes, span[0], span[-1]),
            "label": label, "labels": labels,
            "settlement": {"version": ev.SETTLEMENT_VERSION, "expression": expr, "label_id": label_id(label),
                           "entry_offset": entry, "exit_offset": exit_, "mature_through": sessions[-1],
                           "data_version": lw["data_version"], "digest": ev.label_digest(labels),
                           "settled": settled, "unsettled": len(labels) - settled},
            "price_dates": _settlement_dates(span, sessions, entry, exit_), "data_version": lw["data_version"],
            "base": _rows_on(base, sessions), "candidate": _rows_on(_load(c["path"] / PRED), sessions)}
    path = c["path"] / SLICE_FILE
    _atomic_bytes(path, pickle.dumps(body))
    return {"slice_sha256": _sha256(path), "slice_protocol": SLICE_PROTOCOL, "sessions": sessions,
            "membership_digest": body["membership_digest"], "label_frozen": True,
            "label_digest": body["settlement"]["digest"]}


def _settlement_problem(body: dict[str, Any], lw: dict[str, Any], E: pd.MultiIndex) -> str | None:
    from app.services.production import evaluate as ev
    from app.services.production.time_contract import label_future_offsets

    labels, st, sessions = body.get("labels"), body["settlement"], body["sessions"]
    if not isinstance(labels, pd.Series) or not isinstance(labels.index, pd.MultiIndex):
        return "long_slice_labels_missing"
    try:
        if st.get("version") != ev.SETTLEMENT_VERSION:
            return "long_slice_settlement_version"
        expr = body["label"].get("expression")
        if st.get("expression") != expr or st.get("label_id") != label_id(body["label"]):
            return "long_slice_label_expression"
        entry, exit_ = label_future_offsets(expr)
        if (st.get("entry_offset"), st.get("exit_offset")) != (entry, exit_):
            return "long_slice_label_expression"
        if not sessions or st.get("mature_through") != sessions[-1] or sessions[-1] != lw.get("end") \
                or body["calendar"] != [*sessions, *body["calendar"][len(sessions):]] \
                or len(body["calendar"]) != len(sessions) + exit_:
            return "long_slice_maturity"
        if body["price_dates"] != _settlement_dates(body["calendar"], sessions, entry, exit_):
            return "long_slice_price_dates"
        if not labels.index.equals(E):
            return "long_slice_label_index"
        digest = ev.label_digest(labels)
        if digest != st.get("digest") or digest != lw.get("label_digest"):
            return "long_slice_label_digest"
    except (KeyError, IndexError, TypeError, ValueError):
        return "long_slice_settlement_invalid"
    return None


def _load_long_slice(path: Path, lw: dict[str, Any]) -> dict[str, Any]:
    """Verified frozen inputs. The file is left untouched whatever is wrong with it."""
    from app.services.production.evaluation_contract import frozen_eligibility, membership_digest

    f = path / SLICE_FILE
    if not lw.get("slice_sha256"):
        raise SliceError("long_slice_legacy:restage_required")
    try:
        raw = f.read_bytes()
    except FileNotFoundError:
        raise SliceError("long_slice_missing") from None
    except OSError as e:
        raise SliceError(f"long_slice_unreadable:{type(e).__name__}") from None
    if hashlib.sha256(raw).hexdigest() != lw["slice_sha256"]:
        raise SliceError("long_slice_altered")
    try:
        body = pickle.loads(raw)
    except Exception as e:
        raise SliceError(f"long_slice_corrupt:{type(e).__name__}") from None
    if not isinstance(body, dict) or body.get("protocol") != SLICE_PROTOCOL:
        legacy = isinstance(body, dict) and "protocol" not in body and "sessions" in body
        raise SliceError("long_slice_legacy:restage_required" if legacy else "long_slice_unrecognized")
    if body.get("label_error") or body.get("error"):
        raise SliceError("long_slice_label_error")
    bad = [k for k, t in _SLICE_FIELDS.items() if not isinstance(body.get(k), t)]
    if bad:
        raise SliceError(f"long_slice_unrecognized:{','.join(bad)}")
    sessions = body["sessions"]
    try:
        E = frozen_eligibility(sessions, body["membership"])
        same = membership_digest(body["membership"]) == body.get("membership_digest")
    except (TypeError, ValueError):
        same = False
    if not same or sessions != lw.get("sessions") or not body["scope"].get("scope_id"):
        raise SliceError("long_slice_inconsistent")
    why = _settlement_problem(body, lw, E)
    if why:
        raise SliceError(why)
    return body


def _long_revision(cfg: dict[str, Any], sl: dict[str, Any], lw: dict[str, Any]) -> dict[str, Any]:
    """How the live provider differs from the slice; reported only, never applied to it."""
    from app.services.production.time_contract import provider_calendar
    from app.services.production.universe import ExecutionScope

    now = data_version(cfg)
    out: dict[str, Any] = {"frozen_data_version": lw.get("data_version"), "data_version": now,
                           "frozen_calendar_end": sl.get("calendar_end"), "changed": []}
    try:
        cal = provider_calendar(cfg["paths"]["provider_uri"])
        span = sl["calendar"]
        out["calendar_end"] = cal[-1] if cal else None
        out["appended_sessions"] = sum(d > (sl.get("calendar_end") or "") for d in cal)
        if span:
            if [d for d in cal if span[0] <= d <= span[-1]] != span:
                out["changed"].append("calendar")
            live = ExecutionScope.from_cfg(cfg)
            moved = [d for d in sl["sessions"] if sorted(live.members(d)) != list(sl["membership"][d])]
            if moved:
                out["changed"].append("membership")
                out["membership_days"] = len(moved)
            codes = sorted({x for v in sl["membership"].values() for x in v})
            if "calendar" not in out["changed"] and sl.get("price_digest") is not None \
                    and _price_digest(cfg, cal, codes, span[0], span[-1]) != sl["price_digest"]:
                out["changed"].append("prices")
    except Exception as e:  # a broken live provider must not stop a frozen recomputation
        return {**out, "kind": "unverifiable", "error": f"{type(e).__name__}:{e}"}
    if out["changed"]:
        out["kind"] = "in_window_revision"
    elif now == lw.get("data_version"):
        out["kind"] = "unchanged"
    else:
        out["kind"] = "appended_only" if out["appended_sessions"] else "outside_window_change"
    return out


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
    from app.services.production.evaluate import EVAL_PROTOCOL
    from app.services.production.evaluation_contract import coverage_rule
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
    if values["weekly_evidence"] != "strict":
        errors.append("weekly_evidence:formal_requires_strict")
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
    coverage = None
    if not errors and all(values[k] is not None for k in REQUIRED_TERMS):
        floor = 0.9 if evo.get("min_common_coverage") is None else evo["min_common_coverage"]
        n_long = int(evo.get("long_lookback_days") or 252)
        lim = {"min_label_coverage": values["min_label_coverage"], "label_scope": values["label_coverage_scope"]}
        coverage = {"evaluation_protocol": EVAL_PROTOCOL,
                    "forward": coverage_rule("forward", floor, min_valid_days=days,
                                             max_missing_days=values["max_missing_days"] + values["extension_days"],
                                             **lim),
                    "long": coverage_rule("long", floor, min_valid_days=n_long, max_missing_days=0, **lim)}
    body = {"protocol": TERMS_PROTOCOL, "gate": gate, "rules": rules, "promotion": values, "coverage": coverage,
            "hard": ["unpaired_days", "forward_valid_days", "coverage_of_live_pool", "label_coverage",
                     "same_execution_scope", "long_coverage", *rules["rules"], "weekly_evidence", "weeks", "net_gain",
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


def _validation_problem(cfg: dict[str, Any], *sources: dict[str, Any] | None) -> str | None:
    """Research validation cited by a candidate must be independent in this project's ledger."""
    for src in sources:
        if not src or "validation_evidence" not in src:
            continue
        from app.services.production import experiments as ex
        from app.services.production import validation_usage as vu

        try:
            ev = ex.independent_evidence(cfg, src["validation_evidence"])
            if (ev["target"], ev["scope"]) != (vu.target_of(cfg), vu.scope_of(cfg)):
                return "validation_evidence:other_target_or_scope"
        except Exception as e:
            return f"validation_evidence:{e}"
    return None


def offer(cfg: dict[str, Any], cid: str, screen: dict[str, Any], evo: dict[str, Any], *,
          base_bundle: str | None, base_release: str | None, selection: dict[str, Any] | None = None) -> dict[str, Any]:
    """Record the ranking screen and put a passing candidate into shadow."""
    from app.services.production.evaluation_contract import check_weights, last_mature_date
    from app.services.production.time_contract import provider_calendar
    from app.services.production.universe import ExecutionScope

    c = open_candidate(cfg, cid, verify=True)
    # A failed freeze is final for this candidate; recovery means staging a new one.
    if c["manifest"]["research"] or c["state"].get("freeze_failures"):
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
    reason = _validation_problem(cfg, screen, c["meta"], c["state"])
    cited = next((s["validation_evidence"] for s in (screen, c["meta"], c["state"])
                  if "validation_evidence" in s), None)
    if reason:
        _set_state(c, "rejected", reason=reason, screen_attempt=attempt, terms=terms)
        return _summary(c)
    if cited is not None:
        _set_state(c, c["state"]["status"], validation_evidence=cited)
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
        replay = live.load(PRED)
        blob = pickle.dumps(replay)
        log = root(cfg) / "freezes.jsonl"
        n_try = (len(log.read_text().splitlines()) if log.is_file() else 0) + 1

        def note(**kw):
            row = {"attempt": n_try, "candidate_id": cid, "at": frozen, **kw}
            with log.open("a") as f:
                f.write(json.dumps(row) + "\n")
            return row

        try:
            long_window = {"end": last_mature_date(cfg, cal), "days": int(evo.get("long_lookback_days") or 252),
                           "data_version": data_version(cfg), "base_release": live.release_id,
                           "base_sha256": hashlib.sha256(blob).hexdigest(),
                           "candidate_sha256": c["manifest"]["files"][PRED]["sha256"]}
            long_window.update(_freeze_long_slice(cfg, c, replay, long_window, scope))
        except Exception as e:
            why = str(e) if isinstance(e, SliceError) else f"{type(e).__name__}:{e}"
            (c["path"] / SLICE_FILE).unlink(missing_ok=True)
            _set_state(c, "insufficient", reason=f"long_freeze_failed:{why}", terms=terms, screen_attempt=attempt,
                       selection_window=selection, freeze_attempt=n_try,
                       freeze_failures=[note(ok=False, reason=why)], next_step="restage_required")
            return _summary(c)
        note(ok=True, slice_sha256=long_window["slice_sha256"])
        pin_release(cfg, live.release_id, role="candidate_base")
        _atomic_bytes(c["path"] / "base_replay.pkl", blob)
        _set_state(c, "shadow", reason="collecting_forward_sample", frozen_at=frozen, forward_after=after,
                   freeze_attempt=n_try,
                   terms=terms, window=plan, scope_id=scope.scope_id, trading=trading_identity(cfg),
                   trading_params=weekly_params(cfg), long_window=long_window,
                   base_bundle=base_bundle, base_release=base_release, screen_attempt=attempt,
                   selection_window=selection, retries=0)
        _json(root(cfg) / ACTIVE, {"candidate_id": cid, "since": frozen})
    return _summary(c)


def _predict(cfg: dict[str, Any], c: dict[str, Any], end: str) -> pd.DataFrame:
    from app.services.production.common import ensure_qlib
    from app.services.production.online import _check_coverage, _predict_live_members, blend_scope
    from app.services.production.train_ensemble import checked_floors, combine_ensemble

    checked_floors(cfg)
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
    _check_coverage(cfg, blend, out)
    if blend.get("nonfinite_members"):
        out.attrs["nonfinite_members"] = blend["nonfinite_members"]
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
            if o.get("forward_eligible") is False:
                why.append("official:admission_ineligible")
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


def _sha_of(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _weekly_sources(cfg: dict[str, Any], base: pd.DataFrame, other: pd.DataFrame, start: str, end: str,
                    frozen: dict[str, Any] | None, prior: pd.DataFrame | None) -> dict[str, Any]:
    """Every external input of one weekly comparison, loaded once."""
    from app.services.production import weekly_replay as wr
    from app.services.production.common import ensure_qlib
    from app.services.production.evaluation_contract import _slice
    from app.services.production.time_contract import exchange_calendar, provider_calendar
    from app.services.production.universe import ExecutionScope, filter_pred_tradeable

    ensure_qlib(cfg)
    frozen = frozen or weekly_params(cfg)
    if frozen["protocol"] != wr.PROTOCOL:
        raise RuntimeError(f"weekly protocol changed: {frozen['protocol']} -> {wr.PROTOCOL}")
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
    return {"frozen": frozen, "scope": scope, "a": a, "b": b, "hist": hist, "m": m, "industry": industry,
            "meta": meta, "calendar": [*cal, *ahead]}


def _market_digest(m: Any) -> str:
    import numpy as np

    h = hashlib.sha256()
    for name in ("close", "open", "factor", "bench"):
        x = getattr(m, name)
        x = x.to_frame(name) if isinstance(x, pd.Series) else x
        h.update(_sha_of([name, [str(i) for i in x.index], [str(c) for c in x.columns]]).encode())
        v = x.to_numpy(dtype="<f8")
        h.update(np.where(np.isfinite(v), v, np.nan).astype("<f8").tobytes())
    return h.hexdigest()


def _weekly_fingerprint(cfg: dict[str, Any], src: dict[str, Any], quotes: list[str],
                        industry_days: list[str]) -> dict[str, Any]:
    import inspect

    from app.services import order_rules
    from app.services.production import evaluate as ev
    from app.services.production import intraday_quotes as iq
    from app.services.production import weekly_replay as wr

    store = iq.store_root(cfg)
    q = {k: iq.load_stage(store, *k.split("/"))[1]["sha256"] for k in sorted(quotes)}
    ind = {d: _sha_of(iq.load_industry(store, d)) for d in sorted(industry_days)}
    days = src["m"].days
    # Only the sessions that decide whether the replayed weeks are complete matter.
    horizon = str((pd.Timestamp(days[-1]) + pd.Timedelta(days=14)).date())
    scores = {k: ev.label_digest(src[k]["score"]) if src[k] is not None and len(src[k]) else None
              for k in ("a", "b", "hist")}
    parts = {"market": _market_digest(src["m"]), "quotes": _sha_of(q), "industry": _sha_of(ind),
             "costs": _sha_of([wr.BUY_FEE_RATE, wr.SELL_FEE_RATE, wr.MIN_FEE, list(wr.COST_STRESS),
                               inspect.getsource(order_rules)]),
             "rules": _sha_of([wr.PROTOCOL, src["frozen"], wr.LIMIT_UP_THRESHOLD, wr.LIMIT_DOWN_THRESHOLD,
                               wr.REGIME_BREADTH_SAMPLE, wr.QUOTE_MAX_AGE_MIN]),
             "calendar": _sha_of([d for d in src["calendar"] if days[0] <= d <= horizon]),
             "scores": _sha_of(scores)}
    return {"parts": parts, "quotes": sorted(quotes), "industry_days": sorted(industry_days),
            "digest": _sha_of(parts)}


def weekly_inputs_now(cfg: dict[str, Any], base: pd.DataFrame, other: pd.DataFrame, start: str, end: str, *,
                      frozen: dict[str, Any] | None, prior: pd.DataFrame | None,
                      recorded: dict[str, Any]) -> dict[str, Any]:
    """Fingerprint of the same weekly inputs as they stand now, without replaying."""
    src = _weekly_sources(cfg, base, other, start, end, frozen, prior)
    return _weekly_fingerprint(cfg, src, recorded["quotes"], recorded["industry_days"])


def weekly_comparison(cfg: dict[str, Any], base: pd.DataFrame, other: pd.DataFrame, start: str,
                      end: str, *, pairs: list[dict[str, Any]] | None = None,
                      frozen: dict[str, Any] | None = None, prior: pd.DataFrame | None = None,
                      detail_dir: Path | None = None) -> dict[str, Any]:
    from app.services.production import intraday_quotes as iq
    from app.services.production import weekly_replay as wr
    from app.services.production.backtest_contract import BacktestBlocked, BacktestSignal

    src = _weekly_sources(cfg, base, other, start, end, frozen, prior)
    frozen, scope, a, b, hist, m = (src[k] for k in ("frozen", "scope", "a", "b", "hist", "m"))
    industry, meta = src["industry"], src["meta"]
    params, cash = frozen["params"], frozen["cash"]
    kw = dict(industry=industry, params=params, cash=cash, calendar=src["calendar"], stress=True,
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
    industry_days: set[str] = set()

    def industry_at(d):
        industry_days.add(d)
        return iq.load_industry(store, d)

    if pairs is not None:
        strict = {"quotes": wr.file_quotes(store, used), "industry_at": industry_at}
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
    if not gaps:
        out["inputs"] = _weekly_fingerprint(cfg, src, list(used), list(industry_days))
        out["exposure_digest"] = _sha_of({f"{m}.{s}": res[m][s].get("exposure_path")
                                          for m in ("frozen_exposure", "dynamic_exposure") for s in ("base", "other")})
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


def common_coverage(rows: list[dict[str, Any]]) -> tuple[float | None, int, dict[str, Any]]:
    """Lowest C/E of the window with the denominator it was computed on; None when a day has no pool."""
    from app.services.production.evaluation_contract import coverage_rule, judge_coverage

    chk = judge_coverage(rows, [r.get("session") for r in rows],
                         coverage_rule("report", 0.0, max_missing_days=None))
    daily = [(r["finite_both"] / r["expected"], r["expected"], r.get("session")) for r in rows if r.get("expected")]
    low = min(daily, key=lambda x: x[0]) if daily else (None, 0, None)
    detail = {**chk["rates"], "daily_min_C/E": low[0], "daily_min_session": low[2], "daily_min_den": low[1],
              "empty_days": chk["undefined"]}
    if chk["undefined"]:
        return None, 0, detail
    return low[0], low[1], detail


def _coverage_criterion(name: str, t: dict[str, Any], ok: bool, source: str) -> dict[str, Any]:
    row = _criterion(name, t["value"], t["threshold"], unit=t["ratio"], source=source, denominator=t["den"],
                     why=None if ok else t["reason"])
    if not ok and row["result"] == "pass":
        row["result"] = "fail"
    return {**row, "ratio": t["ratio"], "scope": t["scope"], "numerator": t["num"], "session": t["session"],
            "sessions": t["sessions"]}


def research_coverage(part: dict[str, Any], planned: list[str], rule: dict[str, Any], unpaired=()) -> dict[str, Any]:
    """Lenient reading of older or injected comparisons. Diagnostic only: never feeds a verdict."""
    from app.services.production.evaluation_contract import judge_coverage

    if part.get("days") is not None:
        return {**judge_coverage(part["days"], planned, rule, unpaired=unpaired), "formal": False}
    keys = {"expected": "E", "finite_base": "A", "finite_candidate": "B", "finite_both": "C"}
    rows = [{**{k: r[v] for k, v in keys.items()}, "session": r["session"]}
            for r in (part.get("coverage_check") or {}).get("table") or []]
    return {**judge_coverage(rows, planned, rule, unpaired=unpaired, labels=False), "formal": False}


def _judge(part: dict[str, Any], planned: list[str], rule: dict[str, Any], unpaired=()) -> dict[str, Any]:
    """Formal verdict over validated daily rows; callers run ``_evidence_problem`` first."""
    from app.services.production.evaluation_contract import judge_coverage

    return judge_coverage(part["days"], planned, rule, unpaired=unpaired)


def _evidence_problem(part: Any, planned: list[str], rule: dict[str, Any], unpaired=(), *,
                      judged: bool = True) -> str | None:
    from app.services.production.evaluation_contract import _canon, daily_evidence_problem

    if not isinstance(part, dict):
        return "missing"
    try:
        bad = daily_evidence_problem(part, planned)
        if bad:
            return bad
        chk = part.get("coverage_check")
        if not isinstance(chk, dict):
            return "coverage_check:missing"
        if judged:
            again = _judge(part, planned, rule, unpaired)
            if not again["passed"]:
                return again["trigger"]["ratio"]
            if _canon(chk) != _canon(again):
                return "coverage_check"
    except (AttributeError, KeyError, TypeError, ValueError) as e:
        return f"malformed:{type(e).__name__}"
    return None


def _long_input_problem(part: dict[str, Any], sl: dict[str, Any]) -> str | None:
    from app.services.production.evaluation_contract import evidence_input_problem, frozen_eligibility

    if (part.get("scope") or {}).get("scope_id") != sl["scope"]["scope_id"]:
        return "scope.scope_id"
    return evidence_input_problem(part, sl["sessions"], frozen_eligibility(sl["sessions"], sl["membership"]),
                                  sl["base"], sl["candidate"], sl["labels"])


def _forward_input_problem(part: dict[str, Any], sessions: list[str], base, mine, *, E=None, label=None) -> str | None:
    from app.services.production.evaluation_contract import evidence_input_problem

    return evidence_input_problem(part, sessions, E, base, mine, label)


def coverage_problem(st: dict[str, Any], rep: dict[str, Any], *, inputs: dict[str, Any] | None = None) -> str | None:
    """Re-judge the recorded daily facts under the frozen rules before anything goes live.

    ``inputs`` optionally carries the frozen long slice and forward scores the rows must match.
    """
    rules = (st.get("terms") or {}).get("coverage") or {}
    lw = st.get("long_window") or {}
    if (rep.get("long") or {}).get("slice_sha256") != lw.get("slice_sha256"):
        return "coverage_recheck:long_slice"
    pairs = rep.get("pairs")
    sessions = (st.get("window") or {}).get("sessions") or []
    if not isinstance(pairs, list) or [x.get("session") for x in pairs] != sessions:
        return "coverage_recheck:forward:pairs"
    skip = {x["session"]: x["reasons"] for x in pairs if not x.get("paired")}
    if rep.get("unpaired") != skip:
        return "coverage_recheck:forward:unpaired"
    for stage, planned, gap in (("forward", sessions, list(skip)), ("long", lw.get("sessions") or [], [])):
        part = rep.get(stage) or {}
        if not rules.get(stage) or not planned:
            return f"coverage_recheck:{stage}:missing"
        bad = _evidence_problem(part, planned, rules[stage], gap)
        if not bad and (part.get("scope") or {}).get("scope_id") != st.get("scope_id"):
            bad = "scope.scope_id"
        if not bad and stage == "long" and part.get("label_digest") != lw.get("label_digest"):
            bad = "label_digest"
        if not bad and stage == "forward" and (part.get("scope") or {}).get("basis") != "point_in_time_membership":
            bad = "scope.basis"
        if not bad and stage == "forward" and part.get("label_digest") != (rep.get("forward_evidence") or {}).get(
                "label_digest"):
            bad = "label_digest"
        if not bad and inputs is not None:
            bad = _long_input_problem(part, inputs["long"]) if stage == "long" else _forward_input_problem(
                part, planned, **inputs["forward"])
        if bad:
            return f"coverage_recheck:{stage}:{bad}"
    return None


def _evidence_inputs(c: dict[str, Any], rep: dict[str, Any]) -> dict[str, Any]:
    from app.services.production.evaluation_contract import frozen_eligibility

    st = c["state"]
    fw = _load_forward(c["path"], rep.get("forward_evidence"))
    if fw["sessions"] != st["window"]["sessions"] or _pair_digest(fw["pairs"]) != rep.get("inputs_digest"):
        raise SliceError("forward_evidence_altered")
    return {"long": _load_long_slice(c["path"], st["long_window"]),
            "forward": {"base": fw["base"], "mine": fw["candidate"], "label": fw["labels"],
                        "E": frozen_eligibility(fw["sessions"], fw["membership"])}}


FORWARD_PROTOCOL = "forward_evidence_v1"
FORWARD_DIR = "forward_evidence"
VERSIONS_DIR = "acceptance"


class EvidenceUnavailable(RuntimeError):
    """Inputs needed to settle the forward window cannot be read right now."""


def _raw_prices(cfg: dict[str, Any], cal: list[str], codes: list[str], span: list[str]) -> dict[str, Any] | None:
    """Provider prices behind the labels, read without the label loader."""
    import re

    from app.services.production.data_audit import read_field_window

    base = Path(cfg["paths"]["provider_uri"])
    if not (base / "features").is_dir():
        return None
    fields = sorted(set(re.findall(r"\$([A-Za-z_]\w*)", str((cfg.get("label") or {}).get("expression") or ""))))
    a, b = cal.index(span[0]), cal.index(span[-1])
    return {f: pd.DataFrame({x: read_field_window(base, x, f, a, b) for x in codes}, index=span, dtype=float)
            for f in fields}


def _resolve_forward(cfg: dict[str, Any], sessions: list[str]) -> dict[str, Any]:
    """Membership, mature labels and settlement prices of the frozen forward window as they stand now."""
    from app.services.production import evaluate as ev
    from app.services.production.evaluation_contract import frozen_eligibility, membership_digest
    from app.services.production.time_contract import label_future_offsets, provider_calendar
    from app.services.production.universe import ExecutionScope

    label = dict(cfg.get("label") or {})
    try:
        entry, exit_ = label_future_offsets(label.get("expression"))
        cal = provider_calendar(cfg["paths"]["provider_uri"])
        if not cal or cal[-1] < sessions[-1]:
            raise EvidenceUnavailable(f"calendar_ends_before:{sessions[-1]}")
        inside = [d for d in cal if sessions[0] <= d <= sessions[-1]]
        span = [d for d in cal if d >= sessions[0]][:len(inside) + exit_]
        if len(span) < len(inside) + exit_:
            raise EvidenceUnavailable(f"window_immature:{sessions[-1]}")
        scope = ExecutionScope.from_cfg(cfg)
        unknown = next((why for d in sessions if (why := scope.unknown_on(d))), None)
        if unknown:
            raise EvidenceUnavailable(f"membership_unknown:{unknown}")
        membership = {d: sorted(scope.members(d)) for d in sessions}
        E = frozen_eligibility(sessions, membership)
        raw = ev.load_labels(cfg, sessions[0], sessions[-1])
        labels = ev._plain(raw.reindex(E)).astype(float).rename("label")
        if not labels.notna().any():
            raise EvidenceUnavailable("labels_empty")
        codes = sorted({x for v in membership.values() for x in v})
        prices = _raw_prices(cfg, cal, codes, span)
    except EvidenceUnavailable:
        raise
    except Exception as e:
        raise EvidenceUnavailable(f"{type(e).__name__}:{e}") from e
    missing: dict[str, list[str]] = {}
    for d, i in labels.index[labels.isna().to_numpy()]:
        missing.setdefault(str(d.date()), []).append(str(i))
    body = {"protocol": FORWARD_PROTOCOL, "sessions": list(sessions), "membership": membership,
            "membership_digest": membership_digest(membership), "scope_id": scope.scope_id, "calendar": span,
            "price_dates": _settlement_dates(span, [d for d in sessions if d in span], entry, exit_),
            "labels": labels, "missing": missing, "prices": prices,
            "settlement": {"version": ev.SETTLEMENT_VERSION, "expression": label.get("expression"),
                           "label_id": label_id(label), "entry_offset": entry, "exit_offset": exit_,
                           "digest": ev.label_digest(labels), "settled": int(labels.notna().sum()),
                           "unsettled": int(labels.isna().sum())}}
    return {"body": body, "raw": raw, "E": E, "calendar_end": cal[-1]}


def _seal_forward(cfg: dict[str, Any], c: dict[str, Any], res: dict[str, Any], pairs, base, mine,
                  used: str | None) -> dict[str, Any]:
    from app.services.production import evaluate as ev

    body = dict(res["body"])
    seen_path = c["path"] / FORWARD_DIR / "first_seen.json"
    seen = _read(seen_path) or {}
    now = _now()
    first, grew = {}, False
    for d in body["sessions"]:
        day = body["labels"].loc[pd.Timestamp(d):pd.Timestamp(d)]
        if not day.notna().any():
            continue
        if d not in seen:
            seen[d] = {"at": now, "mature_on": body["price_dates"][d]["exit"], "digest": ev.label_digest(day),
                       "data_version": used}
            grew = True
        first[d] = seen[d]
    if grew:
        _json(seen_path, seen)
    body.update(pairs=[{**x, "official": {k: v for k, v in x["official"].items() if k != "container"}}
                       for x in pairs],
                base=base, candidate=mine, first_available=first, data_version=used,
                calendar_end=res["calendar_end"], sealed_at=now)
    blob = pickle.dumps(body)
    sha = hashlib.sha256(blob).hexdigest()
    f = c["path"] / FORWARD_DIR / f"{sha}.pkl"
    if not f.is_file():
        _atomic_bytes(f, blob)
    return {"protocol": FORWARD_PROTOCOL, "file": f.name, "sha256": sha,
            "membership_digest": body["membership_digest"], "label_digest": body["settlement"]["digest"],
            "settlement_version": body["settlement"]["version"], "data_version": used,
            "calendar_end": res["calendar_end"], "settled": body["settlement"]["settled"],
            "unsettled": body["settlement"]["unsettled"], "pairs_digest": _pair_digest(pairs)}


def _load_forward(path: Path, ref: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(ref, dict) or ref.get("protocol") != FORWARD_PROTOCOL:
        raise SliceError("forward_evidence_missing")
    name = str(ref.get("file") or "")
    if not name or Path(name).name != name:
        raise SliceError("forward_evidence_missing")
    try:
        raw = (path / FORWARD_DIR / name).read_bytes()
    except OSError:
        raise SliceError("forward_evidence_missing") from None
    if hashlib.sha256(raw).hexdigest() != ref.get("sha256"):
        raise SliceError("forward_evidence_altered")
    body = pickle.loads(raw)
    if body.get("protocol") != FORWARD_PROTOCOL or body["settlement"]["digest"] != ref.get("label_digest"):
        raise SliceError("forward_evidence_altered")
    return body


def _forward_diff(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    import numpy as np

    changed, days, who = [], set(), set()
    out: dict[str, Any] = {}
    if old["calendar"] != new["calendar"] or old["price_dates"] != new["price_dates"]:
        changed.append("calendar")
        days |= set(old["calendar"]) ^ set(new["calendar"])
    if old["scope_id"] != new["scope_id"] or old["membership"] != new["membership"]:
        changed.append("membership")
        for d in old["sessions"]:
            delta = set(old["membership"][d]) ^ set(new["membership"].get(d) or [])
            if delta:
                days.add(d)
                who |= delta
    keys = ("version", "expression", "label_id", "entry_offset", "exit_offset")
    if any(old["settlement"][k] != new["settlement"][k] for k in keys):
        changed.append("settlement")
    a, b = old["labels"], new["labels"]
    both = a.index.intersection(b.index)
    x, y = a.reindex(both).to_numpy(), b.reindex(both).to_numpy()
    moved = both[~((x == y) | (np.isnan(x) & np.isnan(y)))]
    if len(moved):
        changed.append("labels")
        days |= {str(d.date()) for d, _ in moved}
        who |= {str(i) for _, i in moved}
    was, now = set(a.dropna().index), set(b.dropna().index)
    out["sample"] = {"settled_before": len(was), "settled_after": len(now), "gained": len(now - was),
                     "lost": len(was - now)}
    pa, pb = old.get("prices"), new.get("prices")
    if (pa is None) != (pb is None) or (pa is not None and set(pa) != set(pb)):
        changed.append("prices")
    elif pa is not None:
        hit: set[str] = set()
        for f in pa:
            cols = pa[f].columns.intersection(pb[f].columns)
            idx = pa[f].index.intersection(pb[f].index)
            u, v = pa[f].loc[idx, cols].to_numpy(), pb[f].loc[idx, cols].to_numpy()
            r, k = np.nonzero(~((u == v) | (np.isnan(u) & np.isnan(v))))
            hit |= {str(idx[i]) for i in r}
            who |= {str(cols[i]) for i in k}
        if hit:
            changed.append("prices")
            out["price_sessions"] = sorted(hit)
            days |= {d for d, t in old["price_dates"].items() if t["entry"] in hit or t["exit"] in hit}
    return {"changed": changed, "sessions": sorted(days), "instruments": sorted(who), **out}


def forward_check(cfg: dict[str, Any], c: dict[str, Any], rep: dict[str, Any]) -> dict[str, Any]:
    """Classify how today's inputs of the frozen forward window relate to the sealed ones."""
    ref = rep.get("forward_evidence") or {}
    old = _load_forward(c["path"], ref)
    st, wk = c["state"], rep.get("weekly") or {}
    recorded = wk.get("inputs")
    if not isinstance(recorded, dict) or not recorded.get("parts") or recorded.get("digest") != ref.get(
            "weekly_inputs"):
        raise SliceError("forward_evidence_weekly_inputs_missing")
    now = data_version(cfg)
    head = {"sealed_data_version": old["data_version"], "data_version": now, "checked_at": _now()}
    try:
        res = _resolve_forward(cfg, st["window"]["sessions"])
        cur = weekly_inputs_now(cfg, old["base"], old["candidate"], st["window"]["start"], st["window"]["end"],
                                frozen=st.get("trading_params"), prior=_load(c["path"] / "base_replay.pkl"),
                                recorded=recorded)
        if data_version(cfg) != now:
            raise EvidenceUnavailable("provider_changed_during_check")
    except Exception as e:
        return {**head, "kind": "unverifiable", "changed": [], "error": f"{type(e).__name__}:{e}"}
    diff = _forward_diff(old, res["body"])
    diff["changed"] += [f"weekly.{k}" for k in sorted(set(recorded["parts"]) | set(cur["parts"]))
                        if recorded["parts"].get(k) != cur["parts"].get(k)]
    if diff["changed"]:
        kind = "in_window_revision"
    elif now == old["data_version"]:
        kind = "unchanged"
    else:
        kind = "appended_only" if res["calendar_end"] > old["calendar_end"] else "outside_window_change"
    return {**head, "kind": kind, **diff, "current_label_digest": res["body"]["settlement"]["digest"]}


def _metrics(rep: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    fwd = rep.get("forward") or {}
    for side, name in (("champion", "base"), ("challenger", "candidate")):
        ic = (fwd.get(side) or {}).get("ic_main_board") or {}
        for k in ("ic_mean", "icir", "rank_ic_mean", "n_days"):
            out[f"{name}.{k}"] = ic.get(k)
    for mode in ("frozen_exposure", "dynamic_exposure"):
        for k in ("n_weeks", "net_gain", "drawdown_worsening"):
            out[f"{mode}.{k}"] = ((rep.get("weekly") or {}).get(mode) or {}).get(k)
    return out


def _outcome_diff(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    a, b = _metrics(old), _metrics(new)
    ca = {x["name"]: x["result"] for x in old.get("criteria") or []}
    cb = {x["name"]: x["result"] for x in new.get("criteria") or []}
    return {"verdict": {"before": old.get("verdict"), "after": new.get("verdict")},
            "metrics": {k: {"before": a[k], "after": b[k],
                            "delta": b[k] - a[k] if None not in (a[k], b[k]) else None} for k in a},
            "criteria": {k: {"before": ca.get(k), "after": cb.get(k)} for k in sorted(set(ca) | set(cb))
                         if ca.get(k) != cb.get(k)}}


def evaluate_candidate(cfg: dict[str, Any], c: dict[str, Any]) -> dict[str, Any]:
    """Conjunctive acceptance on the forward window fixed at freeze time."""
    from app.services.production import evolve
    from app.services.production.evaluation_contract import compare_on_common_sample, coverage_rule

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
    rules = terms["coverage"]
    unpaired = list(report["unpaired"])
    from app.services.production.universe import ExecutionScope

    scope = ExecutionScope.from_cfg(cfg)
    resolved = None
    if scope.verified and not any(scope.unknown_on(d) for d in win["sessions"]):
        try:
            resolved = _resolve_forward(cfg, win["sessions"])
        except EvidenceUnavailable as e:
            raise RetryLater("forward_labels", e) from e
        report["forward_evidence"] = _seal_forward(cfg, c, resolved, pairs, base, mine, report["data_version"])
    # Metrics are computed leniently; the frozen rule then judges the full plan below.
    v = compare_on_common_sample(cfg, base, mine, lookback_days=len(pairs), min_days=1,
                                 rule=coverage_rule("measure", 0.0, min_valid_days=1, max_missing_days=None,
                                                    daily=False),
                                 window=(win["start"], win["end"]), diagnostics=True,
                                 label=resolved["raw"] if resolved else None)
    if v.get("retryable"):
        raise RetryLater("forward_labels", v["reason"])
    report["forward"] = v
    prior = ((_read(c["path"] / "acceptance.json") or {}).get("forward") or {}).get("label_digest")
    if prior and v.get("label_digest") and prior != v["label_digest"]:
        report["forward_label_revision"] = {"previous": prior, "current": v["label_digest"]}
    if v.get("status") == "pending" and "champion" not in v and v.get("days") is None \
            and v.get("coverage_check") is None:
        crit.append(_criterion("forward_validation", None, 0, why=v.get("reason")))
        report.update(criteria=crit, verdict="insufficient")
        return report
    if (v.get("scope") or {}).get("basis") != "point_in_time_membership":
        crit.append(_criterion("coverage_of_live_pool", None, rules["forward"]["min_coverage"], unit="C/E",
                               source="frozen:min_common_coverage", why="membership_unknown"))
        report.update(criteria=crit, verdict="insufficient")
        return report
    defect = _evidence_problem(v, win["sessions"], rules["forward"], unpaired, judged=False)
    if not defect:
        defect = _forward_input_problem(v, win["sessions"], base, mine, E=resolved["E"],
                                        label=resolved["body"]["labels"]) if resolved else "forward_evidence_missing"
    if defect:
        crit.append(_criterion("forward_evidence", None, 0, why=f"forward:{defect}"))
        report.update(criteria=crit, verdict="insufficient", status="insufficient", asof=win["end"])
        return report
    chk = v["coverage_check"] = _judge(v, win["sessions"], rules["forward"], unpaired)
    bad = chk["violations"]
    crit.append(term("min_forward_days", chk["valid_days"], "forward_valid_days", len(pairs)))
    report["coverage_rates"] = chk["rates"]
    if "missing" in bad and gap <= allowed:
        crit[0] = {**crit[0], "value": len(chk["missing"]), "result": "fail", "sessions": chk["missing"]}
    crit.append(_coverage_criterion("coverage_of_live_pool", chk["coverage"], "coverage" not in bad,
                                    "frozen:min_common_coverage"))
    rows = [r for r in v["days"] if r["session"] not in set(unpaired)]
    daily = [r["mature_labeled"] / r["finite_both"] for r in rows if r["finite_both"]]
    report["label_coverage"] = {"aggregate": chk["rates"]["Y/C"]["value"],
                                "daily_min": min(daily, default=None), "scope": promo["label_coverage_scope"],
                                "below_floor": [r["session"] for r in rows if r["finite_both"] and
                                                r["mature_labeled"] / r["finite_both"] < promo["min_label_coverage"]]}
    crit.append(_coverage_criterion("label_coverage", chk["labels"], "labels" not in bad,
                                    spec["min_label_coverage"]["source"]))
    crit.append(_same_scope(cfg, rel.meta, c["meta"]))

    lw = st["long_window"]
    shadow_base = c["path"] / "base_replay.pkl"
    if _sha256(shadow_base) != lw["base_sha256"]:
        raise PublishError("frozen base replay altered")
    try:
        sl = _load_long_slice(c["path"], lw)
    except SliceError as e:
        report["long"] = {"status": "invalid", "reason": str(e), "input_source": "frozen_slice"}
        crit.append(_criterion("long_slice", None, SLICE_PROTOCOL, why=str(e)))
        report.update(criteria=crit, verdict="invalidated", status="invalidated", invalid_reason=str(e),
                      asof=win["end"])
        return report
    lg = compare_on_common_sample(cfg, sl["base"], sl["candidate"], lookback_days=lw["days"],
                                  rule=rules["long"], min_days=len(sl["sessions"]),
                                  window=(sl["sessions"][0], sl["sessions"][-1]), sessions=sl["sessions"],
                                  membership=sl["membership"], label=sl["labels"],
                                  frozen_scope={**sl["scope"], "pools": sl["pools"], "label": sl["label"]})
    lg["slice_sha256"] = lw["slice_sha256"]
    lg["settlement"] = sl["settlement"]
    rev = _long_revision(cfg, sl, lw)
    report["long_revision"] = rev
    if rev["changed"]:
        report["revision"] = rev
    if lg["status"] == "invalid":
        report["long"] = lg
        crit.append(_criterion("long_sample", None, 0, why=lg["reason"]))
        report.update(criteria=crit, verdict="insufficient", status="insufficient", asof=win["end"])
        return report
    report["long"] = lg
    ok = lg["status"] == "ok"
    lchk = lg.get("coverage_check")
    if lchk is None and lg["status"] == "pending" and lg.get("days") is None:
        crit.append(_criterion("long_coverage", None, rules["long"]["min_coverage"], why=lg.get("reason")))
    else:
        defect = _evidence_problem(lg, sl["sessions"], rules["long"], judged=False) \
            or _long_input_problem(lg, sl)
        if not defect:
            from app.services.production.evaluation_contract import _canon

            again = _judge(lg, sl["sessions"], rules["long"])
            if _canon(lchk) != _canon(again) or ok != again["passed"]:
                defect = "coverage_check"
        if defect:
            crit.append(_criterion("long_evidence", None, 0, why=f"long:{defect}"))
            report.update(criteria=crit, verdict="insufficient", status="insufficient", asof=win["end"])
            return report
        crit.append(_coverage_criterion("long_coverage", lchk["trigger"], ok, "frozen:coverage.long"))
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
    formal_weekly = evidence == "strict" and promo["weekly_evidence"] == "strict"
    gap_why = wk.get("evidence_gap")
    bound = (wk.get("inputs") or {}).get("digest") if isinstance(wk.get("inputs"), dict) else None
    if formal_weekly and not bound:
        formal_weekly, gap_why = False, "weekly_inputs_unbound"
    report["forward_evidence"].update(weekly_inputs=bound, weekly_details=(wk.get("details") or {}).get("dir"),
                                      exposure_digest=wk.get("exposure_digest"))
    crit.append({"name": "weekly_evidence", "value": evidence, "threshold": "strict", "direction": "==",
                 "result": "pass" if formal_weekly else "missing", "role": "hard",
                 "source": "frozen:weekly_evidence", "detail": gap_why})
    for mode in ("frozen_exposure", "dynamic_exposure"):
        w = wk.get(mode) or {}
        n_w = w.get("n_weeks")
        if not formal_weekly:
            for key, name, value in (("min_weeks", f"{mode}.weeks", n_w),
                                     ("min_net_gain", f"{mode}.net_gain", w.get("net_gain")),
                                     ("max_drawdown_worsening", f"{mode}.drawdown_worsening",
                                      w.get("drawdown_worsening"))):
                crit.append({"name": name, "value": value, "threshold": promo[key], "direction": spec[key]["direction"],
                             "result": "missing", "role": "diagnostic", "source": spec[key]["source"],
                             "detail": "proxy_or_missing_weekly_evidence"})
            continue
        crit.append(term("min_weeks", n_w, f"{mode}.weeks", n_w))
        crit.append(term("min_net_gain", w.get("net_gain"), f"{mode}.net_gain", n_w))
        crit.append(term("max_drawdown_worsening", w.get("drawdown_worsening"), f"{mode}.drawdown_worsening", n_w))
    report["diagnostics"] = wk.get("disclosure")
    short_sample = {"forward_valid_days", "unpaired_days", "coverage_of_live_pool", "label_coverage",
                    "long_coverage"} | {f"{m}.weeks" for m in ("frozen_exposure",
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
    if verdict in ("awaiting_approval", "rejected") and data_version(cfg) != report["data_version"]:
        raise RetryLater("provider", "data changed during evaluation")
    report.update({"criteria": crit, "verdict": verdict, "status": verdict, "asof": win["end"]})
    return report


def _pair_digest(pairs: list[dict[str, Any]]) -> str:
    return _digest([{**x, "official": {k: v for k, v in x["official"].items() if k != "container"}} for x in pairs])


def _invalidate_reason(cfg: dict[str, Any], st: dict[str, Any], path: Path | None = None) -> str | None:
    if bundle_id(cfg) != st.get("base_bundle"):
        return "live_bundle_changed"
    if (st.get("terms") or {}).get("protocol") != TERMS_PROTOCOL or not st.get("window"):
        return "terms_protocol_outdated"
    t = st["terms"]
    if _digest({k: v for k, v in t.items() if k not in ("ready", "digest")}) != t.get("digest"):
        return "terms_altered"
    if trading_identity(cfg) != st.get("trading"):
        return "trading_rules_changed"
    if path is not None:
        try:
            _load_long_slice(path, st.get("long_window") or {})
        except SliceError as e:
            return str(e)
    return None


def _invalidate(c: dict[str, Any], why: str) -> dict[str, Any]:
    extra = {"next_step": "restage_required", "invalidated_at": _now()} if why.startswith(("long_slice", "forward_evidence", "acceptance_version")) else {}
    return _set_state(c, "invalidated", reason=why, **extra)


def _ahead(cfg: dict[str, Any], day: str, n: int) -> str | None:
    from app.services.production.time_contract import exchange_calendar, next_session

    return next_session(exchange_calendar(cfg)[0], day, n)


class Busy(PublishError):
    """Another approval or re-evaluation holds this candidate."""


@contextmanager
def _decision_lock(c: dict[str, Any]):
    """Serialises evaluation, approval and dismissal of one candidate without holding the publish lock."""
    with (c["path"] / ".decision.lock").open("a+") as fh:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Busy(f"approval or evaluation in progress for {c['candidate_id']}") from None
        try:
            c["state"] = _read(c["path"] / "state.json")
            yield c
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _version_path(c: dict[str, Any], version: str) -> Path:
    if not version or Path(version).name != version or version.startswith("."):
        raise PublishError(f"invalid acceptance version: {version}")
    return c["path"] / VERSIONS_DIR / f"{version}.json"


def _decide(cfg: dict[str, Any], c: dict[str, Any], cal: list[str]) -> dict[str, Any]:
    """Evaluate the frozen window and store the outcome as a new immutable acceptance version."""
    st = c["state"]
    win = st["window"]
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
    if rep.get("verdict") == "awaiting_approval":
        try:
            defect = coverage_problem(c["state"], rep, inputs=_evidence_inputs(c, rep))
        except SliceError as e:
            defect = f"coverage_recheck:forward:{e}"
        if defect:
            rep.update(verdict="insufficient", status="insufficient",
                       criteria=[*(rep.get("criteria") or []), _criterion("evidence_at_save", None, 0, why=defect)])
    rep["checked_through"] = cal[-1]
    rep["attempt"] = max((prior or {}).get("attempt", 0), int(st.get("acceptance_attempt") or 0)) + 1
    pending = st.get("superseding")
    if pending:
        old = _read(_version_path(c, pending["version"])) or {}
        rep["supersedes"] = pending["version"]
        rep["forward_revision"] = {**pending["check"], **_outcome_diff(old, rep)}
    version = f"acc{rep['attempt']}-{_sha_of(rep)[:16]}"
    rep["version"] = version
    _json(_version_path(c, version), rep)
    _json(c["path"] / "acceptance.json", rep)
    fails = [x["name"] + (f"({x['detail']})" if x["name"] in ("forward_evidence", "long_evidence",
                                                             "evidence_at_save") else "")
             for x in rep["criteria"] if x["result"] != "pass" and x.get("role") != "diagnostic"]
    status = rep["verdict"]
    if status == "invalidated":
        _invalidate(c, rep["invalid_reason"])
        return {"ok": True, **_summary(c)}
    if status == "pending":
        status = "shadow" if cal[-1] < win["deadline"] else "insufficient"
    extra = {"retries": 0, "next_step": None, "last_error": None} if pending else {}
    _set_state(c, status, reason=f"{rep['verdict']}:{','.join(fails)}" if fails else rep["verdict"],
               acceptance_sha256=_sha256(c["path"] / "acceptance.json"), acceptance_version=version,
               acceptance_attempt=rep["attempt"], decided_on=cal[-1], superseding=None, approval_intent=None,
               last_check=None, **extra)
    return {"ok": True, **_summary(c)}


def _supersede(cfg: dict[str, Any], c: dict[str, Any], check: dict[str, Any]) -> dict[str, Any]:
    """Void the stored acceptance first, then judge the same window again on the revised inputs."""
    from app.services.production.time_contract import provider_calendar

    st = c["state"]
    old = st["acceptance_version"]
    why = ",".join(check["changed"])
    gone = [*(st.get("superseded") or []), {"version": old, "sha256": st.get("acceptance_sha256"),
                                            "at": _now(), "reason": why}]
    _set_state(c, "shadow", reason=f"evidence_revised:{why}", superseded=gone, acceptance_sha256=None,
               acceptance_version=None, approval_intent=None, retries=0, next_step="retry_same_window",
               superseding={"version": old, "check": check})
    return _decide(cfg, c, provider_calendar(cfg["paths"]["provider_uri"]))


def _stored_report(c: dict[str, Any]) -> dict[str, Any]:
    st, acc = c["state"], c["path"] / "acceptance.json"
    rep = _read(acc) if acc.is_file() else {}
    if not rep or _sha256(acc) != st.get("acceptance_sha256") or rep.get("verdict") != "awaiting_approval":
        raise PublishError("acceptance report missing or altered")
    return rep


def _version_problem(c: dict[str, Any], rep: dict[str, Any]) -> str | None:
    ver = c["state"].get("acceptance_version")
    if not ver or rep.get("version") != ver:
        return "acceptance_version_unbound"
    kept = _version_path(c, ver)
    if not kept.is_file() or _sha256(kept) != c["state"].get("acceptance_sha256"):
        return "acceptance_version_altered"
    return None


def advance(cfg: dict[str, Any]) -> dict[str, Any]:
    """Daily shadow step for the single active candidate; never publishes."""
    recover_approval(cfg)
    recover_rollback(cfg)
    c = active(cfg)
    if c is None:
        return {"ok": True, "skipped": True, "reason": "no_active_candidate"}
    try:
        with _decision_lock(c):
            if c["state"]["status"] not in HOLDING_STATES:
                return {"ok": True, "skipped": True, "reason": "no_active_candidate"}
            return _advance(cfg, c)
    except Busy:
        return {"ok": True, "skipped": True, "candidate_id": c["candidate_id"], "reason": "approval_in_progress"}


def _advance(cfg: dict[str, Any], c: dict[str, Any]) -> dict[str, Any]:
    from app.services.production.evaluation_contract import last_mature_date
    from app.services.production.time_contract import provider_calendar

    st = c["state"]
    why = None if st["status"] == "research_comparison" and not st.get("window") else _invalidate_reason(cfg, st, c["path"])
    if why:
        _invalidate(c, why)
        return {"ok": True, **_summary(c)}
    if st["status"] == "awaiting_approval":
        try:
            rep = _stored_report(c)
        except PublishError:
            return {"ok": True, **_summary(c)}  # approval refuses it; the altered file stays for inspection
        why = _version_problem(c, rep)
        if not why:
            try:
                check = forward_check(cfg, c, rep)
            except SliceError as e:
                why = str(e)
        if why:
            _invalidate(c, why)
            return {"ok": True, **_summary(c)}
        if check["kind"] == "in_window_revision":
            return _supersede(cfg, c, check)
        _set_state(c, "awaiting_approval", last_check={k: check.get(k) for k in (
            "kind", "checked_at", "data_version", "error")})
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
    return _decide(cfg, c, cal)


def _finish_approval(cfg: dict[str, Any], c: dict[str, Any], intent: dict[str, Any], rid: str) -> None:
    """Idempotent bookkeeping for a switch that is already committed under this exact acceptance."""
    gate = open_release(cfg, rid).meta.get("gate_report") or {}
    ver = intent.get("acceptance_version")
    if not ver or gate.get("version") != ver or gate.get("sha256") != intent.get("acceptance_sha256") \
            or gate.get("candidate_id") != c["candidate_id"] or c["state"].get("acceptance_version") != ver:
        raise PublishError(f"approval_recovery: release {rid} was not committed for acceptance {ver}")
    _json(Path(cfg["paths"]["state_dir"]) / "last_promotion.json",
          {"candidate_id": c["candidate_id"], "release_id": rid, "approver": intent["approver"],
           "note": intent["note"], "at": intent["at"], "previous_release": intent["previous_release"],
           "previous_model_version": intent["previous_model_version"], "acceptance_version": ver,
           "acceptance_sha256": intent["acceptance_sha256"]})
    _set_state(c, "activated", reason=f"approved_by:{intent['approver']}", release_id=rid, approved_at=intent["at"],
               approved_version=ver)


def _committed_approval(cfg: dict[str, Any], c: dict[str, Any]) -> str | None:
    from app.services.production.publication import releases_root

    intent = c["state"].get("approval_intent")
    if c["state"]["status"] != "awaiting_approval" or not intent:
        return None
    rid, seen = current_release_id(cfg), set()
    while rid and rid not in seen and rid != intent["previous_release"]:
        seen.add(rid)
        rel = open_release(cfg, rid)
        if rel.meta.get("producer", "").startswith("approve_") and rel.meta.get("candidate_id") == c["candidate_id"]:
            return rid
        parent = rel.manifest.get("parent")
        rid = parent if parent and (releases_root(cfg) / parent / "manifest.json").is_file() else None
    return None


def _pending_approval(cfg: dict[str, Any]) -> dict[str, Any] | None:
    if not root(cfg).is_dir():
        return None
    ptr = (_read(root(cfg) / ACTIVE) or {}).get("candidate_id")
    if not ptr:
        return None
    c = open_candidate(cfg, ptr)
    return c if c["state"].get("status") == "awaiting_approval" and c["state"].get("approval_intent") else None


def _abandon_approval(cfg: dict[str, Any], c: dict[str, Any]) -> None:
    """Undo an approval whose process died before the switch; the decision lock is held."""
    from app.services.production import evolve

    intent = c["state"]["approval_intent"]
    dst = Path(cfg["paths"]["signal_dir"]) / "models"
    with publish_lock(cfg):
        restored = evolve.settle_swap(dst, intent.get("previous_model_version"), what="approval_recovery") \
            if c["manifest"].get("owns_models") else False
    gone = {**{k: intent.get(k) for k in ("approver", "at", "previous_release", "acceptance_version")},
            "abandoned_at": _now(), "models_restored": restored}
    _set_state(c, "awaiting_approval", approval_intent=None,
               abandoned_approvals=[*(c["state"].get("abandoned_approvals") or []), gone])


def recover_approval(cfg: dict[str, Any], *, strict: bool = False) -> str | None:
    """Settle an interrupted approval: finish a committed switch, undo an uncommitted one.

    ``strict`` refuses to go on while another process is still inside the approval.
    """
    c = _pending_approval(cfg)
    if c is None:
        return None
    try:
        with _decision_lock(c):
            if c["state"].get("status") != "awaiting_approval" or not c["state"].get("approval_intent"):
                return None
            rid = _committed_approval(cfg, c)
            if rid is None:
                _abandon_approval(cfg, c)
                return None
            from app.services.production import evolve

            _finish_approval(cfg, c, c["state"]["approval_intent"], rid)
            dst = Path(cfg["paths"]["signal_dir"]) / "models"
            with publish_lock(cfg):
                live = open_current(cfg)
                want = (live.manifest.get("models") or {}).get("model_version") if live else None
                if evolve.swap_leftovers(dst) and want and model_version(dst) == want:
                    evolve.settle_swap(dst, want, what="approval_recovery")
            return rid
    except Busy:
        if strict:
            raise
        return None


def settle_interrupted(cfg: dict[str, Any]) -> None:
    """Before live models are read: no half-finished approval or model swap may remain."""
    from app.services.production import evolve

    recover_approval(cfg, strict=True)
    dst = Path(cfg["paths"]["signal_dir"]) / "models"
    if evolve.swap_leftovers(dst):
        with publish_lock(cfg):
            live = open_current(cfg)
            if evolve.swap_leftovers(dst):
                evolve.settle_swap(dst, (live.manifest.get("models") or {}).get("model_version") if live else None)


def approve(cfg: dict[str, Any], cid: str, *, approver: str, note: str = "",
            acceptance: str | None = None) -> dict[str, Any]:
    """The only path from a candidate to the live signal.

    ``acceptance`` is the acceptance version the approver reviewed and confirms.
    """
    approver = (approver or "").strip()
    if not approver:
        raise PublishError("approval needs a named approver")
    recover_approval(cfg)
    c = open_candidate(cfg, cid, verify=True)
    with _decision_lock(c):
        return _approve(cfg, c, approver, note, (acceptance or "").strip())


def _approve(cfg: dict[str, Any], c: dict[str, Any], approver: str, note: str, acceptance: str) -> dict[str, Any]:
    from app.services.production import evolve
    from app.services.production.time_contract import provider_calendar

    cid, st = c["candidate_id"], c["state"]
    ptr = (_read(root(cfg) / ACTIVE) or {}).get("candidate_id")
    if st["status"] != "awaiting_approval" or ptr != cid:
        raise PublishError(f"candidate is {st['status']}; only an accepted candidate can be approved")
    acc = c["path"] / "acceptance.json"
    rep = _stored_report(c)
    ver = st.get("acceptance_version")
    if ver:
        if not acceptance:
            raise PublishError("acceptance_version_required: confirm the acceptance version that was reviewed")
        if acceptance != ver:
            gone = any(x["version"] == acceptance for x in st.get("superseded") or [])
            raise PublishError(f"acceptance_version_mismatch: {acceptance} is "
                               f"{'superseded' if gone else 'unknown'}; review {ver}")
    base = current_release_id(cfg)
    cited = _validation_problem(cfg, st, c["meta"])
    if cited:
        raise PublishError(cited)
    why = _invalidate_reason(cfg, st, c["path"])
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
        pairs_now = pair_days(cfg, c, rel_now, rel_now.load(OFFICIAL))
        if rep.get("terms") != st["terms"] or rep.get("inputs_digest") != _pair_digest(pairs_now) \
                or _pair_digest(rep.get("pairs") or []) != rep.get("inputs_digest"):
            why = "evidence_changed"
    if not why:
        why = _version_problem(c, rep)
    if not why:
        why = coverage_problem(st, rep)
        if not why:
            try:
                why = coverage_problem(st, rep, inputs=_evidence_inputs(c, rep))
            except SliceError as e:
                why = str(e)
    wk = rep.get("weekly") or {}
    if not why:
        if wk.get("evidence_mode") != "strict":
            why = "weekly_evidence_not_strict"
        if not why:
            why = weekly_details_problem(c["path"] / "weekly_details", wk.get("details"))
    check: dict[str, Any] = {}
    if not why:
        try:
            check = forward_check(cfg, c, rep)
        except SliceError as e:
            why = str(e)
    if why:
        _invalidate(c, why)
        raise PublishError(f"candidate invalidated: {why}")
    if check["kind"] == "in_window_revision":
        out = _supersede(cfg, c, check)
        raise PublishError(f"evidence_revised:{','.join(check['changed'])}; {ver} is void, now "
                           f"{out.get('status')} {out.get('acceptance_version') or ''}".rstrip())
    _set_state(c, "awaiting_approval", last_check={k: check.get(k) for k in (
        "kind", "checked_at", "data_version", "error")})
    if check["kind"] == "unverifiable":
        raise PublishError(f"evidence_unverifiable: {check['error']}")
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

    from app.services.production import admission
    from app.services.production.config import ConfigError, coverage_floors

    try:
        coverage_floors(cfg)
    except ConfigError as e:
        raise PublishError(str(e)) from e
    used = data_version(cfg)
    if used != check["data_version"]:
        raise PublishError("provider data changed during approval; live signal left untouched")
    admitted = None
    if admission.required(cfg):
        from app.services.production.version_identity import promotion_problem

        unclear = promotion_problem(used, rel_now.meta)
        if unclear:
            raise PublishError(f"data_admission_refused:{unclear}")
        admitted = admission.summary(admission.admit(cfg, held=admission.holdings()))
        if admitted["status"] == "blocked":
            raise PublishError("data_admission_blocked:" + ",".join(sorted(admitted["blocked"])[:8]))
        try:
            admission.verify(cfg, admitted, purpose="approval", used=used)
        except admission.AdmissionError as e:
            raise PublishError(str(e)) from e
    pred = _predict(cfg, c, cal[-1])
    from app.services.production.publication import _normalize, check_scores

    hints = {"nonfinite_members": pred.attrs["nonfinite_members"]} if pred.attrs.get("nonfinite_members") else None
    check_scores(cfg, _normalize(pred), {"expected_session": cal[-1], "blend": hints,
                                         "execution_scope": ExecutionScope.from_cfg(cfg).describe()})
    snap = evolve.snapshot_champion(cfg)
    if snap.get("release_id") != base:
        raise PublishError("current release changed during approval; live signal left untouched")
    previous_models = model_version(evolve._champion_dir(cfg) / "models")
    models = c["path"] / "models" if c["manifest"]["owns_models"] else None
    dst = Path(cfg["paths"]["signal_dir"]) / "models"
    now = _now()
    intent = {"approver": approver, "note": note, "at": now, "previous_release": base,
              "previous_model_version": previous_models, "acceptance_version": ver,
              "acceptance_sha256": st["acceptance_sha256"], "evidence_check": check["kind"]}
    _set_state(c, "awaiting_approval", approval_intent=intent)
    meta = {**{k: v for k, v in c["meta"].items() if k not in (
                "input_data_version", "expected_session", "job_run_id", "data_admission", "execution_scope",
                "member_drift", "republished_from", "restored", "rollback")},
            "expected_session": cal[-1], "input_data_version": used, **({"blend": hints} if hints else {}),
            **({"data_admission": admitted} if admitted else {}),
            "execution_scope": ExecutionScope.from_cfg(cfg).describe(),
            "publish": True, "promoted_at": now, "approved_by": approver, "approved_at": now,
            "approval_note": note, "generated_at": now, "model_dir": str(dst), "calendar_end": cal[-1],
            "gate_report": {"candidate_id": cid, "path": str(_version_path(c, ver)),
                            "sha256": st["acceptance_sha256"], "version": ver,
                            "forward_evidence": rep["forward_evidence"]["sha256"],
                            "verdict": "awaiting_approval"}}

    def commit():
        # Under the publish lock: only cheap identity checks, no replay or training.
        now_st = _read(c["path"] / "state.json") or {}
        moved = None
        if now_st.get("status") != "awaiting_approval" or now_st.get("approval_intent") != intent \
                or now_st.get("acceptance_version") != ver:
            moved = "candidate state"
        elif (_read(root(cfg) / ACTIVE) or {}).get("candidate_id") != cid:
            moved = "active candidate"
        elif not acc.is_file() or _sha256(acc) != st["acceptance_sha256"] or _version_problem(c, rep):
            moved = "acceptance report"
        elif data_version(cfg) != used:
            moved = "provider data"
        elif trading_identity(cfg) != st.get("trading"):
            moved = "trading rules"
        elif weekly_details_problem(c["path"] / "weekly_details", wk.get("details")):
            moved = "weekly details"
        else:
            try:
                fw = _load_forward(c["path"], rep["forward_evidence"])
                _load_long_slice(c["path"], st["long_window"])
                again = weekly_inputs_now(cfg, fw["base"], fw["candidate"], st["window"]["start"],
                                          st["window"]["end"], frozen=st.get("trading_params"),
                                          prior=_load(c["path"] / "base_replay.pkl"), recorded=wk["inputs"])
                if again.get("digest") != wk["inputs"]["digest"]:
                    moved = "weekly inputs"
            except Exception as e:
                moved = f"evidence ({e})"
        if moved:
            raise PublishError(f"{moved} changed during approval; live signal left untouched")
        return evolve._swap_in_copy(models, dst) if models else None

    try:
        rel = publish_release(cfg, pred, meta, producer=f"approve_{c['manifest']['source']}", base=base,
                              pre_commit=commit, model_dir=models)
    except BaseException:
        c["state"] = _read(c["path"] / "state.json")
        if c["state"].get("approval_intent") == intent and not _committed_approval(cfg, c):
            _set_state(c, c["state"]["status"], approval_intent=None)
        raise
    if models:
        evolve._drop_swapped_out(dst)
    _finish_approval(cfg, c, intent, rel["release_id"])
    try:
        from app.services.board_cache import cache_clear

        cache_clear()
    except Exception:
        pass
    return {"ok": True, "candidate_id": cid, "release_id": rel["release_id"], "previous_release": base,
            "acceptance_version": ver,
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
    out = evolve.restore_champion(cfg, base=live.release_id, extra={"rollback": audit}, operator=by)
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
    with _decision_lock(c):
        if c["state"]["status"] not in HOLDING_STATES:
            raise PublishError(f"candidate is {c['state']['status']}")
        if _committed_approval(cfg, c):
            raise PublishError("candidate approval is already committed; run recover or advance")
        if c["state"]["status"] == "awaiting_approval" and c["state"].get("approval_intent"):
            _abandon_approval(cfg, c)
        _set_state(c, "dismissed", reason=f"dismissed_by:{by}", note=note)
    return {"ok": True, **_summary(c)}



def submit(cfg: dict[str, Any], cid: str, validation: str | None = None) -> dict[str, Any]:
    """Screen a manually trained candidate against the live release."""
    from app.services.production import evolve
    from app.services.production.publication import ensure_bootstrapped

    c = open_candidate(cfg, cid, verify=True)
    if c["state"]["status"] != "staged":
        raise PublishError(f"candidate is {c['state']['status']}")
    cited = {} if validation is None else {"validation_evidence": validation}
    why = _validation_problem(cfg, cited, c["meta"])
    if why:
        raise PublishError(why)
    base = ensure_bootstrapped(cfg)
    rel = open_current(cfg)
    evo = evolve._evo_cfg(cfg)
    g = evolve.gate_pair(cfg, rel.load(PRED), _load(c["path"] / PRED), evo)
    return offer(cfg, cid, {**g, **cited}, evo, base_bundle=bundle_id(cfg), base_release=base)
