"""Data admission for one batch: the frozen contract applied to a fixed provider version."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from app.core.config import _project_path
from app.services.production import provider_version as pv
from app.services.production.data_audit import contract_audit, load_contract
from app.services.production.time_contract import exchange_calendar
from app.services.production.universe import ExecutionScope, is_tradeable, scopes


def contract_file(cfg: dict[str, Any]) -> Path | None:
    f = (cfg.get("data") or {}).get("contract")
    return _project_path(f) if f else None


def required(cfg: dict[str, Any]) -> bool:
    if (cfg.get("data") or {}).get("require_admission", False):
        return True
    # The live signal directory of this installation cannot opt out.
    live = (cfg.get("paths") or {}).get("signal_dir")
    from app.core.config import PROJECT_ROOT

    return bool(live) and Path(live).resolve() == (Path(PROJECT_ROOT) / "storage/production/signals").resolve()


def target_session(cfg: dict[str, Any], now: datetime | None = None, *, ready: str = "16:00") -> dict[str, Any]:
    now = now or datetime.now()
    days, src = exchange_calendar(cfg)
    today = now.strftime("%Y-%m-%d")
    if not days or days[-1] < today:
        return {"target": None, "calendar_source": src, "reason": "unknown_calendar"}
    closed = [d for d in days if d < today or (d == today and now.strftime("%H:%M") >= ready)]
    return {"target": closed[-1] if closed else None, "previous": closed[-2] if len(closed) > 1 else None,
            "is_session": today in days, "calendar_source": src}


def holdings() -> list[str] | None:
    """Instruments in the paper account, read without creating anything."""
    try:
        from sqlalchemy import text

        from app.db.database import SessionLocal, engine

        if engine.url.get_backend_name() == "sqlite" and not Path(engine.url.database or "").is_file():
            return None
        with SessionLocal() as db:
            return [str(r[0]) for r in db.execute(text("SELECT DISTINCT instrument FROM portfolio_positions WHERE shares > 0 ORDER BY instrument"))]
    except Exception:
        return None


ADMISSION_PROTOCOL = "admission_cache_v2"
SESSION_PREFIXES = ("future_session:", "lag_session:", "unknown_calendar")


def _norm_codes(items: list[str] | None) -> list[str] | None:
    if items is None:
        return None
    return sorted({str(x).upper() for x in items})


def admission_key(cfg: dict[str, Any], version: str | None, contract: dict[str, Any] | None,
                  held: list[str] | None) -> dict[str, Any]:
    sc = ExecutionScope.from_cfg(cfg)
    s = scopes(cfg)
    d = cfg.get("data") or {}
    return {"protocol": ADMISSION_PROTOCOL, "version": version, "contract": (contract or {}).get("digest"),
            "held": _norm_codes(held), "benchmark": s["benchmark"] or "SH000300",
            "diagnostic_pool": s["diagnostic_pool"], "execution_pool": sc.pool,
            "membership_digest": sc.membership_digest, "boards": list(s["boards"]),
            "exclude_prefixes": sorted(s["exclude_prefixes"]),
            "admission_days": int(d.get("admission_days", 3)), "scope_id": sc.scope_id}


CACHE_FORMAT = "admission_static_v1"
_DYNAMIC = ("key", "protocol", "data_version", "checked_at", "target", "job_run_id", "static", "static_digest",
            "cache", "cache_format", "proof_id")


def _status(blocked: list[str], degraded: list[str]) -> str:
    return "blocked" if blocked else "degraded" if degraded else "ok"


def _digest(key: dict[str, Any], static: dict[str, Any]) -> str:
    body = json.dumps([CACHE_FORMAT, key, static], sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _reasons(v: Any) -> bool:
    return isinstance(v, list) and all(isinstance(x, str) and x for x in v)


def _static_problem(rep: Any, key: dict[str, Any]) -> str | None:
    if not isinstance(rep, dict):
        return "static_not_object"
    if not _reasons(rep.get("blocked")) or not _reasons(rep.get("degraded")):
        return "static_reasons"
    if rep.get("status") != _status(rep["blocked"], rep["degraded"]):
        return "static_status"
    if not isinstance(rep.get("sessions"), list):
        return "static_sessions"
    if "empty_calendar" in rep["blocked"]:
        return None
    if not isinstance(rep.get("calendar_end"), str) or not rep["calendar_end"]:
        return "static_calendar_end"
    if "contract_digest" not in rep or rep["contract_digest"] != key["contract"]:
        return "static_contract"
    if key["contract"] is None and "unknown_baseline" not in rep["blocked"]:
        return "static_contract"
    if (key["held"] is None) != ("holdings_unverified" in rep["degraded"]):
        return "static_holdings"
    return None


def _cached(prev: Any, key: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """The sealed static audit, or why the stored report cannot be reused."""
    if not isinstance(prev, dict):
        return None, "not_object"
    if prev.get("key") != key or prev.get("protocol") != ADMISSION_PROTOCOL:
        return None, None
    if prev.get("cache_format") != CACHE_FORMAT:
        return None, "cache_format"
    static = prev.get("static")
    why = _static_problem(static, key)
    if why:
        return None, why
    if static.get("scope_id") != key["scope_id"] or prev.get("data_version") != key["version"]:
        return None, "identity"
    if prev.get("static_digest") != _digest(key, static):
        return None, "digest"
    if not _reasons(prev.get("blocked")) or not _reasons(prev.get("degraded")):
        return None, "reasons"
    if prev.get("status") != _status(prev["blocked"], prev["degraded"]):
        return None, "status"
    for k in ("blocked", "degraded"):
        if [x for x in prev[k] if not x.startswith(SESSION_PREFIXES)] != static[k]:
            return None, f"{k}_mismatch"
    for k, v in static.items():
        if k not in ("status", "blocked", "degraded") and (k not in prev or prev[k] != v):
            return None, f"{k}_mismatch"
    return static, None


def _store(state: Path, rep: dict[str, Any]) -> None:
    fd, tmp = tempfile.mkstemp(prefix=f".{state.name}.tmp-", dir=state.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(rep, ensure_ascii=False))
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, state)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _now() -> datetime:
    from app.services.production import publication

    return datetime.strptime(publication.clock(), "%Y-%m-%d %H:%M:%S")


def _judge(static: dict[str, Any], tgt: dict[str, Any]) -> tuple[str, list[str], list[str]]:
    """Static audit plus the session checks that belong to this batch only."""
    blocked, degraded = list(static["blocked"]), list(static["degraded"])
    end = static.get("calendar_end")
    if not tgt.get("target"):
        blocked.append("unknown_calendar")
    elif end and end > tgt["target"]:
        blocked.append(f"future_session:{end}")
    elif end and end < tgt["target"]:
        degraded.append(f"lag_session:{end}")
    return _status(blocked, degraded), blocked, degraded


def admit(cfg: dict[str, Any], *, now: datetime | None = None, held: list[str] | None = None) -> dict[str, Any]:
    now = now or _now()
    d = cfg.get("data") or {}
    contract = load_contract(contract_file(cfg))
    tree = Path(cfg["paths"]["provider_uri"]).resolve()
    version = pv.content_version(tree, cfg["paths"].get("state_dir"))
    state = Path(cfg["paths"]["state_dir"]) / "data_admission.json"
    sc = ExecutionScope.from_cfg(cfg)
    pools = tuple(dict.fromkeys(p for p in (scopes(cfg)["diagnostic_pool"], sc.pool) if p))
    tgt = target_session(cfg, now)
    key = admission_key(cfg, version, contract, held)
    static, rejected = None, None
    if version and state.exists():
        try:
            static, rejected = _cached(json.loads(state.read_text(encoding="utf-8")), key)
        except (OSError, ValueError, TypeError):
            static, rejected = None, "unreadable"
    hit = static is not None
    sealed_ok = True
    if static is None:
        try:
            sealed = pv.summary(tree) or {}
            src = sealed.get("source") or {"kind": "unsealed"}
            held_arg = None if held is None else _norm_codes(held)
            static = contract_audit(tree, contract=contract, days=int(d.get("admission_days", 3)), pools=pools,
                                    execution=(sc.pool, lambda c: is_tradeable(c, cfg)) if sc.pool else None,
                                    holdings=held_arg, benchmark=scopes(cfg)["benchmark"] or "SH000300",
                                    source=f"{src.get('kind')}:{src.get('tag')}")
            why = _static_problem(static, key)
            if why:
                raise ValueError(why)
            if src.get("kind") == "interim_patch":
                static["blocked"] = [*static["blocked"], "interim_patch_source"]
                static["status"] = "blocked"
            static.update(provider_source=src, scope_id=sc.scope_id)
            # Round-trip so the digest matches what a later reader parses.
            static = json.loads(json.dumps({k: v for k, v in static.items() if k not in _DYNAMIC}))
        except Exception as e:
            sealed_ok = False
            static = {"status": "blocked", "blocked": [f"audit_failed:{type(e).__name__}:{e}"[:200]],
                      "degraded": [], "sessions": [], "contract_digest": key["contract"], "scope_id": sc.scope_id}
    rep = {**static, "key": key, "protocol": ADMISSION_PROTOCOL, "data_version": version,
           "blocked": list(static["blocked"]), "degraded": list(static["degraded"]), "status": static["status"],
           "checked_at": now.strftime("%Y-%m-%d %H:%M:%S"),
           "target": tgt, "job_run_id": os.environ.get("QLIB_JOB_RUN_ID"),
           "cache": {"hit": hit, "rejected": rejected}}
    if sealed_ok:
        rep.update(cache_format=CACHE_FORMAT, static=static, static_digest=_digest(key, static))
    rep["status"], rep["blocked"], rep["degraded"] = _judge(static, tgt)
    if sealed_ok and required(cfg) and rep["status"] != "blocked":
        rep["proof_id"] = uuid.uuid4().hex
        _keep_proof(cfg, rep)
    _store(state, rep)
    return rep


PROOF_PROTOCOL = "admission_proof_v1"
PROOF_MAX_AGE_S = 6 * 3600
KEEP_PROOFS = 60
_SUMMARY = ("status", "blocked", "degraded", "data_version", "contract_digest", "calendar_end", "target",
            "checked_at", "scope_id")
_PROOF = ("protocol", "proof_id", "proof_sha256", "static_digest", "rules_digest", "membership_digest",
          "execution_pool", "job_run_id", "holdings_check", "cache")

# Degraded reasons a formal release may carry. Anything absent here is refused.
DEGRADED_POLICY: dict[str, dict[str, Any]] = {
    # One held name without a close, typically a suspension; the pool itself passed.
    "holdings_without_close": {"purposes": ("daily", "approval"), "forward_eligible": True},
    # Data one session behind schedule may still be served, but is no forward evidence.
    "lag_session": {"purposes": ("daily",), "forward_eligible": False},
    # A non-core field below its floor.
    "low_coverage": {"purposes": ("daily",), "forward_eligible": False},
}


class AdmissionError(RuntimeError):
    def __init__(self, code: str):
        super().__init__(f"data_admission_refused:{code}")
        self.code = code


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def proof_path(cfg: dict[str, Any], proof_id: str) -> Path:
    return Path(cfg["paths"]["state_dir"]) / "admission_proofs" / f"{proof_id}.json"


def _keep_proof(cfg: dict[str, Any], rep: dict[str, Any]) -> None:
    p = proof_path(cfg, rep["proof_id"])
    p.parent.mkdir(parents=True, exist_ok=True)
    _store(p, rep)
    old = sorted(p.parent.glob("*.json"), key=lambda x: x.stat().st_mtime)
    for x in old[:-KEEP_PROOFS]:
        if time.time() - x.stat().st_mtime > PROOF_MAX_AGE_S:
            x.unlink(missing_ok=True)


def summary(rep: dict[str, Any]) -> dict[str, Any]:
    out = {k: rep.get(k) for k in _SUMMARY}
    if rep.get("proof_id"):
        key = rep["key"]
        out.update(protocol=PROOF_PROTOCOL, proof_id=rep["proof_id"], proof_sha256=_sha(rep),
                   static_digest=rep["static_digest"], rules_digest=_sha(rep["static"].get("rules")),
                   membership_digest=key["membership_digest"], execution_pool=key["execution_pool"],
                   job_run_id=rep.get("job_run_id"),
                   holdings_check="unverified" if key["held"] is None else "verified", cache=rep.get("cache"))
    return out


def purpose_of(producer: str) -> str | None:
    if producer == "online_update":
        return "daily"
    if isinstance(producer, str) and producer.startswith("approve_") and len(producer) > 8:
        return "approval"
    return None


def _degraded(cfg: dict[str, Any], rep: dict[str, Any], purpose: str) -> tuple[list[str], bool]:
    accepted, eligible = [], True
    for why in rep["degraded"]:
        kind = why.split(":", 1)[0]
        rule = DEGRADED_POLICY.get(kind)
        if rule is None or purpose not in rule["purposes"]:
            raise AdmissionError(f"degraded_not_accepted:{why}")
        if kind == "lag_session":
            limit = int(((cfg.get("ops") or {}).get("freshness") or {}).get("allowed_lag_sessions", 1))
            lag = sum(rep["calendar_end"] < d <= rep["target"]["target"] for d in exchange_calendar(cfg)[0])
            if lag > limit:
                raise AdmissionError(f"degraded_not_accepted:{why}")
        accepted.append(kind)
        eligible = eligible and rule["forward_eligible"]
    return sorted(set(accepted)), eligible


def verify(cfg: dict[str, Any], given: Any, *, purpose: str, used: str | None) -> dict[str, Any]:
    """Check a proof against its stored audit and the provider as it is now."""
    if not isinstance(given, dict) or not given:
        raise AdmissionError("missing")
    if given.get("status") == "blocked" or given.get("blocked"):
        raise AdmissionError("blocked:" + ",".join(map(str, given.get("blocked") or [])))
    absent = [k for k in (*_SUMMARY, *_PROOF) if k not in given or (given[k] is None and k != "job_run_id")]
    if absent:
        raise AdmissionError("incomplete:" + ",".join(absent))
    if given["protocol"] != PROOF_PROTOCOL:
        raise AdmissionError("protocol")
    if given["status"] not in ("ok", "degraded"):
        raise AdmissionError(f"status:{given['status']}")
    pid = given["proof_id"]
    if not isinstance(pid, str) or not re.fullmatch(r"[0-9a-f]{32}", pid):
        raise AdmissionError("proof_id")
    try:
        rep = json.loads(proof_path(cfg, pid).read_text(encoding="utf-8"))
        if not isinstance(rep, dict) or rep.get("proof_id") != pid:
            raise AdmissionError("proof_unreadable")
        if summary(rep) != given:
            raise AdmissionError("proof_mismatch")
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise AdmissionError("proof_unreadable") from e
    if not used or rep.get("data_version") != used:
        raise AdmissionError(f"provider_version:{rep.get('data_version')}!={used}")
    try:
        contract = load_contract(contract_file(cfg))
    except (OSError, ValueError, AttributeError) as e:
        raise AdmissionError("contract_unreadable") from e
    if contract is None:
        raise AdmissionError("contract_unknown")
    key = admission_key(cfg, used, contract, holdings())
    static, why = _cached(rep, key)
    if static is None:
        raise AdmissionError(f"identity:{why or 'changed'}")
    if not static.get("rules") or not static.get("sessions") or not key["membership_digest"]:
        raise AdmissionError("audit_incomplete")
    if rep.get("job_run_id") != os.environ.get("QLIB_JOB_RUN_ID"):
        raise AdmissionError(f"other_batch:{rep.get('job_run_id')}")
    now = _now()
    try:
        age = (now - datetime.strptime(rep["checked_at"], "%Y-%m-%d %H:%M:%S")).total_seconds()
    except (TypeError, ValueError) as e:
        raise AdmissionError("checked_at") from e
    if not 0 <= age <= PROOF_MAX_AGE_S:
        raise AdmissionError(f"expired:{rep['checked_at']}")
    tgt = target_session(cfg, now)
    if tgt != rep.get("target"):
        raise AdmissionError(f"target_moved:{(rep.get('target') or {}).get('target')}->{tgt.get('target')}")
    if _judge(static, tgt) != (rep["status"], rep["blocked"], rep["degraded"]):
        raise AdmissionError("verdict_mismatch")
    accepted, eligible = _degraded(cfg, rep, purpose)
    return {**given, "purpose": purpose, "accepted_degraded": accepted, "forward_eligible": eligible,
            "verified_at": now.strftime("%Y-%m-%d %H:%M:%S")}


def verify_for(cfg: dict[str, Any], meta: dict[str, Any], *, producer: str, used: str | None,
               session: str) -> dict[str, Any]:
    """The admission record a formal release of ``session`` carries."""
    given = meta.get("data_admission")
    if not isinstance(given, dict) or not given:
        raise AdmissionError("missing")
    if meta.get("republished_from") or meta.get("restored"):
        raise AdmissionError("restore_outside_republish")
    purpose = purpose_of(producer)
    if purpose is None:
        raise AdmissionError(f"unknown_purpose:{producer}")
    adm = verify(cfg, given, purpose=purpose, used=used)
    if meta.get("input_data_version") != used:
        raise AdmissionError("input_data_version")
    if meta.get("expected_session") != adm["calendar_end"] or session != adm["calendar_end"]:
        raise AdmissionError(f"session:{session}!={adm['calendar_end']}")
    scope = meta.get("execution_scope")
    if not isinstance(scope, dict) or any(scope.get(a) != adm[b] for a, b in (
            ("scope_id", "scope_id"), ("pool", "execution_pool"), ("membership_digest", "membership_digest"))):
        raise AdmissionError("execution_scope")
    return adm
