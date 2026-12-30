"""Fill the shared page caches from a separate process without touching business data."""

from __future__ import annotations

import fcntl
import os
import subprocess
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any, Callable

from app.services.production import alerts, ops_state
from app.services.production.publication import current_release_id

STUDIO = Path(__file__).resolve().parents[4]
SCRIPT = STUDIO / "scripts" / "prewarm_pages.sh"
LOCK = "prewarm.lock"


def _page(name: str, session, build: Callable[[Any], dict[str, Any]], key: Callable[[Any], str],
          release_id: str | None, *, versioned: bool = True, since: float | None = None,
          check: Callable[[Any, dict[str, Any]], tuple[str | None, dict[str, Any]]] | None = None) -> dict[str, Any]:
    from app.services import board_cache as bc

    started = time.time()
    try:
        with session() as db:
            view = build(db)
            db.rollback()
            k = key(db)
            hit = bc.cache_get(k)
            why, seen = check(db, hit) if check and isinstance(hit, dict) else (None, {})
        age = bc.cache_age(k)
        took = time.time() - started
        out: dict[str, Any] = {"page": name, "seconds": round(took, 2), "release_id": release_id,
                               "cache_key": bc.fingerprint(k), "pid": os.getpid(), **seen}
        window = time.time() - since if since is not None else took
        if hit is None or age is None or age > window + 1:
            return {**out, "ok": False, "reason": "not_cached"}
        if versioned and view.get("release_id") != release_id:
            return {**out, "ok": False, "reason": "release_mismatch", "page_release_id": view.get("release_id")}
        if why:
            return {**out, "ok": False, "reason": why}
        return {**out, "ok": True, "computed_at": bc.cache_meta(k, hit=True)["computed_at"]}
    except Exception as e:
        return {"page": name, "ok": False, "reason": "failed", "detail": alerts.scrub(f"{type(e).__name__}: {e}"),
                "seconds": round(time.time() - started, 2)}


def _owner(cfg: dict[str, Any], release_id: str | None, asof: str | None) -> str | None:
    from app.services.production.publication import open_release

    if not release_id or not asof:
        return None
    return open_release(cfg, release_id).ledger().get(str(asof)[:10])


def _dashboard_check(cfg, release_id):
    from app.services import rebalance_service as rs

    def check(db, hit):
        plan = hit.get("plan") or {}
        acct = rs.get_config(db)
        version = rs.account_version(db, acct) if acct else None
        owner = (plan.get("provenance") or {}).get("scores_release_id")
        seen = {"account_version": version, "scores_release_id": owner, "asof": plan.get("signal_asof")}
        if hit.get("account_version") != version:
            return "account_mismatch", seen
        if release_id and owner != _owner(cfg, release_id, plan.get("signal_asof")):
            return "owner_mismatch", seen
        return None, seen
    return check


def _focus_check(cfg, release_id):
    from app.services import board_cache as bc
    from app.services import focus_service as fs

    def check(db, hit):
        owner = (hit.get("provenance") or {}).get("scores_release_id")
        want = [w["instrument"] for w in fs.list_watchlist(None) if fs._tradeable_for_user(w.get("instrument") or "")]
        have = [r["instrument"] for r in hit.get("watchlist_items") or []]
        seen = {"scores_release_id": owner, "watchlist_version": bc.fingerprint(want), "asof": hit.get("asof")}
        if have != want:
            return "watchlist_mismatch", seen
        if release_id and owner != _owner(cfg, release_id, hit.get("asof")):
            return "owner_mismatch", seen
        return None, seen
    return check


def _leaders_check(cfg, release_id):
    def check(db, hit):
        prov = hit.get("provenance") or {}
        seen = {"asof": hit.get("asof"), "scores_release_id": prov.get("scores_release_id"),
                "data_version": prov.get("data_version")}
        if release_id and "provenance" in hit and hit.get("release_id") != release_id:
            return "release_mismatch", seen
        return None, seen
    return check


def business_digest(session) -> str:
    """Digest of the ledger, watchlist and prediction log that prewarming must leave alone."""
    from app.db import models as m
    from app.services import board_cache as bc
    from app.services import prediction_tracker as pt
    from app.services import watchlist_store as ws

    with session() as db:
        rows = [[[getattr(r, c.name) for c in t.__table__.columns] for r in db.query(t).order_by(t.id)]
                for t in (m.PortfolioConfig, m.PortfolioPosition, m.PortfolioTrade, m.PortfolioNavSnapshot,
                          m.PortfolioLedgerEvent, m.PortfolioOrderRequest, m.PortfolioNavRevision, m.PortfolioDecisionEvent)]
    files = [bc.file_stamp(f) for f in (pt._PATH, ws._PATH)]
    return bc.fingerprint(rows, files)


def _written_since(key: str, since: float) -> bool:
    from app.services import board_cache as bc

    age = bc.cache_age(key)
    return age is not None and age <= time.time() - since + 1


def prewarm_pages(cfg: dict[str, Any], *, session=None) -> dict[str, Any]:
    from app.db.database import SessionLocal, engine
    from app.services import focus_service as fs
    from app.services import leader_service as ls
    from app.services import rebalance_service as rs
    from app.services.settings_store import get_mlflow_tracking_uri

    state = cfg["paths"]["state_dir"]
    d = ops_state.ops_dir(state)
    with (d / LOCK).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"ok": False, "skipped": True, "status": "busy"}
        release_id = current_release_id(cfg)
        run_start = time.time()
        report: dict[str, Any] = {"started_at": ops_state.now_s(), "release_id": release_id, "pages": []}
        if session is None:
            db_file = engine.url.database
            if engine.url.get_backend_name() == "sqlite" and db_file and not Path(db_file).is_file():
                return {**report, "ok": False, "skipped": True, "reason": "database_missing"}
            session = SessionLocal
        with session() as db:
            uri = get_mlflow_tracking_uri(db)
        before = business_digest(session)
        plans = (
            _page("dashboard", session, lambda db: rs.cached_dashboard(db, refresh=True), rs.dashboard_key,
                  release_id, check=_dashboard_check(cfg, release_id)),
            _page("focus", session, lambda db: fs.get_focus_board(uri, refresh=True),
                  lambda db: fs.focus_key(uri, None), release_id, check=_focus_check(cfg, release_id)),
            # Focus has usually just rebuilt the leader board.
            _page("leaders", session, lambda db: ls.get_leader_board(uri, refresh=not _written_since(
                ls.leader_key(uri), run_start)), lambda db: ls.leader_key(uri),
                  release_id, versioned=False, since=run_start, check=_leaders_check(cfg, release_id)),
        )
        report["pages"] = list(plans)
        failed = [p for p in plans if not p["ok"]]
        if current_release_id(cfg) != release_id:
            failed.append({"page": "all", "reason": "release_changed"})
        report["business_unchanged"] = business_digest(session) == before
        if not report["business_unchanged"]:
            failed.append({"page": "all", "reason": "business_data_changed"})
        report["failures"] = [f"{p['page']}:{p['reason']}" for p in failed]
        report.update(ok=not failed, finished_at=ops_state.now_s())
        ops_state.write(d / "prewarm.json", report)
        if failed:
            alerts.raise_alert(state, target=date.today().isoformat(), stage="prewarm", reason="prewarm_failed",
                               severity="warn", detail="; ".join(f"{p['page']}:{p['reason']}" for p in failed))
        else:
            alerts.resolve(state, "prewarm")
        return report


def measure_latency(call: Callable[[], dict[str, Any]], prepare: Callable[[], None], *, n: int,
                    release_id: str | None, expect: str, boundary: str = "service") -> dict[str, Any]:
    """Time ``n`` reads; failures stay in the sample and only the expected state counts as a hit."""
    import resource

    import numpy as np

    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    took, errors, hits = [], 0, 0
    for _ in range(n):
        prepare()
        t0 = time.perf_counter()
        try:
            view = call()
            state = (view.get("cache") or {}).get("state")
            hits += state == expect and view.get("release_id") == release_id
        except Exception:
            errors += 1
        took.append(time.perf_counter() - t0)
    x = np.array(took)
    return {"n": n, "p50": float(np.percentile(x, 50)), "p95": float(np.percentile(x, 95)), "max": float(x.max()),
            "errors": errors, "correct_version_rate": hits / n, "boundary": boundary,
            "rss_delta_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - rss0}


def launch_prewarm(cfg: dict[str, Any]) -> dict[str, Any]:
    """Detached so the finished job and its lock are not held up."""
    if os.environ.get("QLIB_NO_PREWARM"):
        return {"ok": True, "skipped": True, "reason": "disabled"}
    from app.services.production.config import DEFAULT_CONFIG

    d = ops_state.ops_dir(cfg)
    if ops_state.lock_held(d / LOCK):
        return {"ok": True, "skipped": True, "reason": "busy"}
    env = {k: v for k, v in os.environ.items() if k not in ("QLIB_JOB_RUN_ID", "QLIB_JOB_LANE", "TMPDIR",
                                                            "JOBLIB_TEMP_FOLDER")}
    env.update(QLIB_PYTHON=sys.executable, QLIB_STUDIO_PIPELINE_CONFIG=str(DEFAULT_CONFIG))
    with (d / "prewarm.log").open("a") as log:
        p = subprocess.Popen([str(SCRIPT)], cwd=str(STUDIO), env=env, stdout=log, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True, close_fds=True)
    return {"ok": True, "status": "launched", "pid": p.pid}


if __name__ == "__main__":
    import json

    from app.services.production.config import load_pipeline_config

    result = prewarm_pages(load_pipeline_config())
    print(json.dumps(result, ensure_ascii=False, indent=2))
    sys.exit(0 if result.get("ok") or result.get("status") == "busy" else 1)
