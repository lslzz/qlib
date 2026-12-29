"""Read-only operational view of the pipeline for the status panel."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from app.services.production import ops_state
from app.services.production.research_store import root

JOB_FIELDS = ("run_id", "task", "lane", "status", "started_at", "finished_at", "stage", "stage_at", "exit_code",
              "reason", "target", "release_id", "failed_stages")
STAGE_FIELDS = ("stage", "run_id", "status", "ok", "started_at", "finished_at", "exit_code", "timed_out",
                "memory_limit", "memory_peak", "cgroup_events", "daemon_reason", "reason", "scope", "timeout_sec",
                "decision")


def _pick(rec: dict[str, Any] | None, fields: tuple[str, ...]) -> dict[str, Any] | None:
    return {k: rec.get(k) for k in fields if k in rec} if rec else None


def _elapsed(start: str | None, now: datetime) -> int | None:
    try:
        return max(0, int((now - datetime.strptime(str(start), "%Y-%m-%d %H:%M:%S")).total_seconds()))
    except ValueError:
        return None


def lock_owner(path: Path) -> int | None:
    import os

    try:
        st = path.stat()
        lines = Path("/proc/locks").read_text().splitlines()
    except OSError:
        return None
    want = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
    for ln in lines:
        parts = ln.split()
        if "->" not in parts and len(parts) > 5 and parts[5] == want:
            return int(parts[4])
    return None


def lane_status(lock: Path, job: dict[str, Any] | None, now: datetime) -> dict[str, Any]:
    held = ops_state.lock_held(lock)
    out: dict[str, Any] = {"held": held, "state": "idle", "job": None, "last": None}
    running = bool(job and job.get("status") == "running")
    if held:
        owner = lock_owner(lock)
        if running and ops_state.alive(job) and owner in (None, -1, job.get("pid")):
            out.update(state="running", job={**_pick(job, JOB_FIELDS), "elapsed_sec": _elapsed(job["started_at"], now)})
        else:
            out.update(state="unknown", holder="unidentified")
        return out
    if running:
        out["last"] = {**_pick(job, JOB_FIELDS), "status": "interrupted", "reason": "lock_released_without_result"}
    elif job:
        out["last"] = _pick(job, JOB_FIELDS)
    return out


def scopes() -> list[dict[str, Any]]:
    """Live cgroup scopes of stage jobs and legacy ``run-p*`` scopes."""
    import os

    base = Path(f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service")
    found: list[dict[str, Any]] = []
    try:
        candidates = list(base.glob("*/*.scope")) + list(base.glob("*.scope"))
    except OSError:
        return found
    for d in candidates:
        if not d.name.startswith(("qlib-stage-", "run-p", "run-r", "run-u")):
            continue
        row: dict[str, Any] = {"name": d.name}
        for k in ("current", "peak", "max"):
            try:
                v = (d / f"memory.{k}").read_text().strip()
                row[f"memory_{k}"] = int(v) if v.isdigit() else None
            except OSError:
                row[f"memory_{k}"] = None
        found.append(row)
    return sorted(found, key=lambda r: r["name"])


def _stage(rec: dict[str, Any], now: datetime) -> dict[str, Any]:
    row = _pick(rec, STAGE_FIELDS) or {}
    if rec.get("status") == "running":
        if ops_state.alive(rec):
            row["elapsed_sec"] = _elapsed(rec.get("started_at"), now)
        else:
            row.update(status="interrupted", ok=False, reason="supervisor_gone")
    return row


def pipeline_status(cfg: dict[str, Any], *, now: datetime | None = None, live_scopes=scopes) -> dict[str, Any]:
    from app.services.production import publication as pub
    from app.services.production.alerts import active_alerts, scrub

    now = now or datetime.now()
    paths = cfg["paths"]
    state = Path(paths["state_dir"])
    d = ops_state.peek_dir(cfg)
    core = lane_status(state / ops_state.CORE_LOCK, ops_state.read(d / "job_core.json"), now)
    research = lane_status(root(cfg) / ops_state.RESEARCH_LOCK, ops_state.read(d / "job_research.json"), now)

    root_q = Path(paths.get("qlib_root") or ".")
    upd = ops_state.read(root_q / ".qlib" / "update_state" / "data_update_status.json")
    try:
        release = pub.publication_status(cfg, verify=False)
    except Exception as e:
        release = {"ok": False, "release_id": None, "reason": scrub(e)}
    daily = ops_state.read(d / "results" / "daily.json")
    daily_state = "unknown"
    if daily:
        current = daily.get("release_id") and daily.get("release_id") == release.get("release_id")
        daily_state = ("ok" if current and daily.get("core_ok") and not daily.get("failures")
                       else "degraded" if current and daily.get("core_ok")
                       else "superseded" if daily.get("core_ok") else "failed")
        if core["state"] == "running" and daily.get("job_run_id") != core["job"]["run_id"]:
            daily_state = "previous_batch"
    stages_dir = d / "stages"
    stages = [_stage(r, now) for p in sorted(stages_dir.glob("*.json")) if (r := ops_state.read(p))] \
        if stages_dir.is_dir() else []
    fail = ops_state.read(d / "last_failure.json")
    failure = None
    if fail:
        failure = {"stage": fail.get("stage") or fail.get("task") or "unknown",
                   "reason": scrub(fail.get("reason") or "unknown"), "status": fail.get("status") or "unknown",
                   "at": fail.get("finished_at"), "run_id": fail.get("run_id"), "exit_code": fail.get("exit_code"),
                   "cgroup_events": fail.get("cgroup_events"), "daemon_reason": fail.get("daemon_reason"),
                   "memory_peak": fail.get("memory_peak")}
    fresh = ops_state.read(state / "freshness_check.json")
    return {
        "generated_at": now.strftime("%Y-%m-%d %H:%M:%S"),
        "core": core,
        "research": research,
        "research_queue": ops_state.read(d / "research_queue.json") or {},
        "scopes": live_scopes(),
        "data": _pick(upd, ("status", "calendar_end", "tag", "reason", "updated_at")),
        "publication": _pick(release, ("ok", "release_id", "asof", "published_at", "effective_from", "data_version",
                                       "model_version", "reason")),
        "daily": {"state": daily_state, **(_pick(daily, ("job_run_id", "target", "release_id", "started_at",
                                                          "finished_at", "failures")) or {})},
        "stages": stages,
        "prewarm": ({**_pick(pw, ("ok", "release_id", "finished_at")),
                     "pages": [_pick(p, ("page", "ok", "reason", "seconds")) for p in pw.get("pages") or []]}
                    if (pw := ops_state.read(d / "prewarm.json")) else None),
        "last_failure": failure,
        "freshness": ({"status": fresh.get("status"), "checked_at": fresh.get("checked_at"),
                       "problems": [c for c in fresh.get("checks") or [] if not c.get("ok")]} if fresh else None),
        "alerts": [_pick(a, ("stage", "reason", "target", "delivery", "first_seen", "count", "detail"))
                   for a in active_alerts(state)],
    }
