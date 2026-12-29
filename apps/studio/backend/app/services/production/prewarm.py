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
          release_id: str | None, *, versioned: bool = True, since: float | None = None) -> dict[str, Any]:
    from app.services import board_cache as bc

    started = time.time()
    try:
        with session() as db:
            view = build(db)
            db.rollback()
            k = key(db)
        hit = bc.cache_get(k)
        age = bc.cache_age(k)
        took = time.time() - started
        out: dict[str, Any] = {"page": name, "seconds": round(took, 2), "release_id": release_id}
        window = time.time() - since if since is not None else took
        if hit is None or age is None or age > window + 1:
            return {**out, "ok": False, "reason": "not_cached"}
        if versioned and view.get("release_id") != release_id:
            return {**out, "ok": False, "reason": "release_mismatch", "page_release_id": view.get("release_id")}
        return {**out, "ok": True, "computed_at": bc.cache_meta(k, hit=True)["computed_at"]}
    except Exception as e:
        return {"page": name, "ok": False, "reason": "failed", "detail": alerts.scrub(f"{type(e).__name__}: {e}"),
                "seconds": round(time.time() - started, 2)}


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
        plans = (
            _page("dashboard", session, lambda db: rs.cached_dashboard(db, refresh=True), rs.dashboard_key,
                  release_id),
            _page("focus", session, lambda db: fs.get_focus_board(uri, refresh=True),
                  lambda db: fs.focus_key(uri, None), release_id),
            # Focus has usually just rebuilt the leader board.
            _page("leaders", session, lambda db: ls.get_leader_board(uri, refresh=not _written_since(
                ls.leader_key(uri), run_start)), lambda db: ls.leader_key(uri),
                  release_id, versioned=False, since=run_start),
        )
        report["pages"] = list(plans)
        failed = [p for p in plans if not p["ok"]]
        if current_release_id(cfg) != release_id:
            failed.append({"page": "all", "reason": "release_changed"})
        report.update(ok=not failed, finished_at=ops_state.now_s())
        ops_state.write(d / "prewarm.json", report)
        if failed:
            alerts.raise_alert(state, target=date.today().isoformat(), stage="prewarm", reason="prewarm_failed",
                               severity="warn", detail="; ".join(f"{p['page']}:{p['reason']}" for p in failed))
        else:
            alerts.resolve(state, "prewarm")
        return report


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
