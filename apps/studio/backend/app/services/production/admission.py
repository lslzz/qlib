"""Data admission for one batch: the frozen contract applied to a fixed provider version."""

from __future__ import annotations

import json
import os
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
    return bool((cfg.get("data") or {}).get("require_admission", False))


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


def admit(cfg: dict[str, Any], *, now: datetime | None = None, held: list[str] | None = None) -> dict[str, Any]:
    d = cfg.get("data") or {}
    contract = load_contract(contract_file(cfg))
    tree = Path(cfg["paths"]["provider_uri"]).resolve()
    version = pv.content_version(tree, cfg["paths"].get("state_dir"))
    state = Path(cfg["paths"]["state_dir"]) / "data_admission.json"
    sc = ExecutionScope.from_cfg(cfg)
    pools = tuple(dict.fromkeys(p for p in (scopes(cfg)["diagnostic_pool"], sc.pool) if p))
    tgt = target_session(cfg, now)
    try:
        prev = json.loads(state.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        prev = {}
    key = [version, (contract or {}).get("digest"), held]
    if version and prev.get("key") == key:
        blocked = [b for b in prev["blocked"] if not b.startswith("future_session:")]
        rep = {**prev, "blocked": blocked,
               "status": "blocked" if blocked else "degraded" if prev.get("degraded") else "ok"}
    else:
        sealed = pv.summary(tree) or {}
        src = sealed.get("source") or {"kind": "unsealed"}
        rep = contract_audit(tree, contract=contract, days=int(d.get("admission_days", 3)), pools=pools,
                             execution=(sc.pool, lambda c: is_tradeable(c, cfg)) if sc.pool else None,
                             holdings=held, benchmark=scopes(cfg)["benchmark"] or "SH000300",
                             source=f"{src.get('kind')}:{src.get('tag')}")
        rep.update(key=key, data_version=version, provider_source=src, scope_id=sc.scope_id)
        if src.get("kind") == "interim_patch":
            rep["blocked"].append("interim_patch_source")
            rep["status"] = "blocked"
    rep = {**rep, "blocked": list(rep["blocked"]), "checked_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
           "target": tgt, "job_run_id": os.environ.get("QLIB_JOB_RUN_ID")}
    end = rep.get("calendar_end")
    if tgt["target"] and end and end > tgt["target"]:
        why = f"future_session:{end}"
        if why not in rep["blocked"]:
            rep["blocked"].append(why)
        rep["status"] = "blocked"
    tmp = state.with_name(f".{state.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(rep, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, state)
    return rep


def summary(rep: dict[str, Any]) -> dict[str, Any]:
    return {k: rep.get(k) for k in ("status", "blocked", "degraded", "data_version", "contract_digest",
                                    "calendar_end", "target", "checked_at", "scope_id")}
