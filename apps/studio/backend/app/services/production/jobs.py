"""Supervises a scheduled job: one core lock, bounded waits, recorded outcome."""

from __future__ import annotations

import fcntl
import json
import os
import re
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from app.services.production import alerts, ops_state
from app.services.production.isolation import _group_members, _signal_group

RESEARCH_COMMANDS = ("capabilities", "research", "research-rolling", "rolling-online", "verify-all",
                     "train", "train-alpha360", "alpha360", "portfolio", "dynamic-bench", "ddgda", "nested",
                     "hyperparam", "optuna", "apply-hyperparam", "apply_hyperparam", "label-ab", "label_ab",
                     "interpret", "official-report", "report")
CORE_FAIL_EXIT = 3


def _log(msg: str) -> None:
    print(f"[{ops_state.now_s()}] [wait-idle] {msg}", flush=True)


def describe(cmd: list[str]) -> tuple[str, str]:
    """(task name, lane) without exposing the command line."""
    text = " ".join(cmd)
    m = re.search(r"production_pipeline\.py\s+([A-Za-z0-9_-]+)", text)
    if m:
        return m.group(1), "research" if m.group(1) in RESEARCH_COMMANDS else "core"
    name = Path(cmd[0]).stem if cmd else "job"
    if name == "daily_cn_data_update":
        return ("daily-retry" if "--retry-release" in cmd else "daily"), "core"
    return ops_state.safe_name(name), "core"


def busy_pipelines() -> list[int]:
    """Manually started core ``production_pipeline.py`` processes."""
    out = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == os.getpid():
            continue
        try:
            argv = (d / "cmdline").read_bytes().decode("utf-8", "ignore").split("\0")
            if not argv[0] or not Path(argv[0]).name.startswith("python"):
                continue
            hit = next((i for i, a in enumerate(argv[1:], 1) if a.endswith("production_pipeline.py")), None)
            if hit is None:
                continue
            cmd = argv[hit + 1] if hit + 1 < len(argv) else ""
            if cmd in RESEARCH_COMMANDS or cmd in ("status", "candidates", "publication", ""):
                continue
            env = (d / "environ").read_bytes().split(b"\0")
            if any(e.startswith(b"QLIB_RESEARCH_STAGE=") for e in env):
                continue
            out.append(int(d.name))
        except (OSError, ValueError):
            continue
    return out


def _acquire(fh: Any, deadline: float, poll: float) -> bool:
    while True:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            if time.monotonic() >= deadline:
                return False
            time.sleep(min(poll, max(0.01, deadline - time.monotonic())))


def _supervise(cmd: list[str], env: dict[str, str], *, timeout: float, grace: float) -> tuple[int, str | None]:
    proc = subprocess.Popen(cmd, env=env, start_new_session=True, close_fds=True)
    caught: list[int] = []

    def forward(sig: int, _frame: Any) -> None:
        caught.append(sig)
        _signal_group(proc.pid, signal.Signals(sig))

    prev = {s: signal.signal(s, forward) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    reason = None
    try:
        end = time.monotonic() + timeout if timeout > 0 else None
        stop_at = None
        while proc.poll() is None:
            now = time.monotonic()
            if stop_at is None and caught:
                reason, stop_at = "terminated", now + grace
            elif stop_at is None and end is not None and now >= end:
                reason, stop_at = "timeout", now + grace
                _signal_group(proc.pid, signal.SIGTERM)
            elif stop_at is not None and now >= stop_at:
                _signal_group(proc.pid, signal.SIGKILL)
                stop_at = now + 5
            time.sleep(0.2)
        # Background leftovers must not outlive the job or keep its lock semantics.
        if _group_members(proc.pid):
            _signal_group(proc.pid, signal.SIGTERM)
            limit = time.monotonic() + grace
            while _group_members(proc.pid) and time.monotonic() < limit:
                time.sleep(0.1)
            _signal_group(proc.pid, signal.SIGKILL)
    finally:
        for s, h in prev.items():
            signal.signal(s, h)
    code = proc.returncode if proc.returncode >= 0 else 128 - proc.returncode
    if reason == "timeout":
        code = 124
    elif reason == "terminated":
        code = 128 + caught[0]
    return code, reason


def supervise(cmd: list[str], *, lock_file: Path, max_wait: float = 21600, run_timeout: float = 14400,
              poll: float = 30, grace: float = 30, task: str | None = None, lane: str | None = None,
              busy=busy_pipelines, after: Any = None) -> int:
    name, auto = describe(cmd)
    task, lane = ops_state.safe_name(task or name), lane or auto
    state = lock_file.parent
    today = datetime.now().strftime("%Y-%m-%d")
    env = dict(os.environ)

    def alert(reason: str, detail: str) -> None:
        try:
            alerts.raise_alert(state, target=today, stage=f"job.{task}", reason=reason, detail=detail)
        except Exception as e:
            _log(f"alert failed: {type(e).__name__}")

    if env.get("QLIB_JOB_RUN_ID") and env.get("QLIB_JOB_LANE", "core") == "core" and lane == "core":
        _log(f"refusing nested lock request from {task}")
        return 75

    deadline = time.monotonic() + max_wait
    state.mkdir(parents=True, exist_ok=True)
    with lock_file.open("a+") as fh:
        if not _acquire(fh, deadline, min(poll, 5)):
            _log(f"ERROR: lock wait for {task} exceeded {max_wait:.0f}s")
            alert("lock_timeout", f"{task} did not start within {max_wait:.0f}s")
            return 75
        while True:
            pids = busy()
            if not pids:
                break
            if time.monotonic() >= deadline:
                _log(f"ERROR: pipeline still busy after {max_wait:.0f}s; {task} not started")
                alert("lock_timeout", f"{task} waited {max_wait:.0f}s for another pipeline")
                return 75
            _log(f"pipeline busy (pids {pids}); waiting")
            time.sleep(min(poll, max(0.01, deadline - time.monotonic())))
        if lane == "research":
            # Research waits for the core job it reads from, then releases the core lock.
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            code, reason = _supervise(cmd, env, timeout=0, grace=grace)
            if code:
                alert(reason or "exit_nonzero", f"{task} exited with {code}")
            else:
                alerts.resolve(state, f"job.{task}")
            return code
        job = ops_state.begin_job(state, task, lane="core")
        env.update(QLIB_JOB_RUN_ID=job["run_id"], QLIB_JOB_LANE="core")
        try:
            code, reason = _supervise(cmd, env, timeout=run_timeout, grace=grace)
        except OSError as e:
            code, reason = 127, f"spawn_failed:{type(e).__name__}"
        cur = ops_state.read(ops_state.peek_dir(state) / "job_core.json") or job
        degraded = cur.get("failed_stages") if cur.get("run_id") == job["run_id"] else None
        status = reason or ("failed" if code else "degraded" if degraded else "ok")
        ops_state.end_job(state, job, status=status, exit_code=code,
                          reason=reason or (f"exit_{code}" if code else ",".join(degraded or []) or None))
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    if code:
        alert(reason or "exit_nonzero", f"{task} exited with {code}")
    else:
        try:
            alerts.resolve(state, f"job.{task}")
        except Exception as e:
            _log(f"alert failed: {type(e).__name__}")
    if after is not None and code == 0:
        try:
            after()
        except Exception as e:
            _log(f"follow-up failed: {type(e).__name__}")
    return code


def assess_daily(cfg: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Decide whether a daily result really published, independent of the exit code."""
    from app.services.production import publication as pub

    failures = alerts.stage_failures(result)
    online = result.get("online") or {}
    receipt = None
    log = pub.releases_root(cfg) / pub.RECEIPTS
    rid = online.get("release_id")
    if rid and log.is_file():
        for line in reversed(log.read_text(encoding="utf-8").splitlines()):
            row = json.loads(line)
            if row.get("release_id") == rid:
                receipt = {k: row.get(k) for k in ("release_id", "producer", "published_at")}
                break
    status = pub.publication_status(cfg, verify=False)
    core_ok = bool(online.get("ok")) and receipt is not None and bool(status.get("ok"))
    if online.get("ok") and receipt is None:
        failures.append(("publication", "missing_receipt", "online result has no publication receipt"))
    elif online.get("ok") and not status.get("ok"):
        failures.append(("publication", "publication_unhealthy", str(status.get("reason"))))
    return {"core_ok": core_ok, "receipt": receipt, "release_id": status.get("release_id"),
            "target": online.get("calendar_end") or online.get("asof"), "failed_stages": [f[0] for f in failures],
            "failures": failures}


def report_result(cfg: dict[str, Any], task: str, result: dict[str, Any], *, daily: bool) -> int:
    """Record and alert stage failures; only a missing publication fails the CLI."""
    state = cfg["paths"]["state_dir"]
    if daily:
        verdict = assess_daily(cfg, result)
        failures = verdict["failures"]
    else:
        failures = alerts.stage_failures(result)
        verdict = {"core_ok": True, "failures": failures, "failed_stages": [f[0] for f in failures]}
    target = str(verdict.get("target") or datetime.now().strftime("%Y-%m-%d"))
    run_id = os.environ.get("QLIB_JOB_RUN_ID")
    ops_state.write(ops_state.ops_dir(state) / "results" / f"{ops_state.safe_name(task)}.json", {
        "job_run_id": run_id, "at": ops_state.now_s(), "started_at": result.get("started_at") or result.get("generated_at"),
        "finished_at": result.get("finished_at"), "target": target, "core_ok": verdict["core_ok"],
        "release_id": verdict.get("release_id"), "receipt": verdict.get("receipt"),
        "failures": [{"stage": s, "reason": r, "detail": d} for s, r, d in failures]})
    if run_id:
        ops_state.set_stage(cfg, "finished", failed_stages=verdict["failed_stages"], target=target,
                            **({"release_id": verdict["release_id"]} if verdict.get("release_id") else {}))
    bad = {f"{task}.{s}" for s, _, _ in failures}
    for s, r, d in failures:
        alerts.raise_alert(state, target=target, stage=f"{task}.{s}", reason=r, detail=d)
    for a in {x["stage"] for x in alerts.active_alerts(state) if x["stage"].startswith(f"{task}.")} - bad:
        alerts.resolve(state, a)
    return 0 if verdict["core_ok"] else CORE_FAIL_EXIT
