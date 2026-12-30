"""Supervises a scheduled job: one core lock, bounded waits, recorded outcome."""

from __future__ import annotations

import fcntl
import json
import os
import re
import signal
import subprocess
import time
from contextlib import contextmanager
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


TARGET_ENV = "QLIB_TARGET_SESSION"


@contextmanager
def batch(cfg: dict[str, Any], task: str = "daily"):
    """Bind one run id, target session and provider version to everything inside."""
    from app.services.production import admission
    from app.services.production import provider_version as pv
    from app.services.production.publication import current_release_id

    own = not os.environ.get("QLIB_JOB_RUN_ID")
    pinned_before = bool(os.environ.get(pv.PIN_ENV))
    entry = cfg["paths"].get("provider_uri")
    if own:
        os.environ["QLIB_JOB_RUN_ID"] = ops_state.new_run_id(f"manual-{task}")
    try:
        run_id = os.environ["QLIB_JOB_RUN_ID"]
        tgt = admission.target_session(cfg)
        if tgt.get("target"):
            os.environ[TARGET_ENV] = tgt["target"]
        pin = pv.pin(cfg)
        rec = {"run_id": run_id, "task": task, "started_at": ops_state.now_s(), "target_session": tgt.get("target"),
               "calendar_source": tgt.get("calendar_source"), "target_reason": tgt.get("reason"),
               "data_version": pin.get("data_version"), "provider_immutable": pin.get("immutable", False),
               "base_release_id": current_release_id(cfg)}
        lag = ((cfg.get("ops") or {}).get("freshness") or {}).get("allowed_lag_sessions", 1)
        rec["allowed_lag_sessions"] = int(lag)
        ops_state.write(_batch_file(cfg, run_id), rec)
        ops_state.set_stage(cfg, "batch", target_session=rec["target_session"], data_version=rec["data_version"])
        yield rec
    finally:
        os.environ.pop(TARGET_ENV, None)
        if not pinned_before:
            pv.unpin()
            if entry:
                cfg["paths"]["provider_uri"] = entry
        if own:
            os.environ.pop("QLIB_JOB_RUN_ID", None)


def _batch_file(cfg: dict[str, Any], run_id: str) -> Path:
    return Path(cfg["paths"]["state_dir"]) / "ops" / "batches" / f"{ops_state.safe_name(run_id)}.json"


def _verdict(core_ok: bool, publication: str, failures: list, **kw: Any) -> dict[str, Any]:
    return {"core_ok": core_ok, "publication": publication, "failed_stages": [f[0] for f in failures],
            "failures": failures, **kw}


def assess_daily(cfg: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Prove that this very run committed the release it reports."""
    from app.services.production import publication as pub
    from app.services.production.time_contract import exchange_calendar

    failures = alerts.stage_failures(result)
    online = result.get("online") or {}
    run_id = result.get("job_run_id") or os.environ.get("QLIB_JOB_RUN_ID")
    b = (ops_state.read(_batch_file(cfg, run_id)) or {}) if run_id else {}
    current = pub.current_release_id(cfg)
    rid = online.get("release_id")
    target = b.get("target_session") or online.get("calendar_end") or online.get("asof")
    chain = {"run_id": run_id, "target_session": b.get("target_session"), "data_version": b.get("data_version"),
             "online_release_id": rid, "current_release_id": current}

    def refuse(reason: str, detail: str, state: str = "unpublished") -> dict[str, Any]:
        failures.append(("publication", reason, detail))
        return _verdict(False, state, failures, receipt=None, release_id=rid, target=target, chain=chain)

    if not online.get("ok"):
        return _verdict(False, "unpublished", failures, receipt=None, release_id=None, target=target, chain=chain)
    log = pub.releases_root(cfg) / pub.RECEIPTS
    receipt = None
    if rid and log.is_file():
        for line in reversed(log.read_text(encoding="utf-8").splitlines()):
            row = json.loads(line)
            if row.get("release_id") == rid:
                receipt = {k: row.get(k) for k in ("release_id", "producer", "published_at", "job_run_id",
                                                    "data_version", "asof", "release_asof", "mirror_error")}
                break
    if receipt is None:
        return refuse("missing_receipt", "online result has no publication receipt")
    try:
        rel = pub.open_release(cfg, rid)
    except Exception as e:
        return refuse("missing_manifest", str(e))
    man = rel.manifest
    for k in ("job_run_id", "data_version"):
        if receipt.get(k) != man.get(k):
            return refuse("receipt_mismatch", f"receipt and manifest disagree on {k}")
    chain.update(asof=rel.meta.get("asof"), release_asof=rel.meta.get("release_asof"),
                 receipt_data_version=receipt.get("data_version"), committed_at=receipt.get("published_at"))
    if run_id and receipt.get("job_run_id") != run_id:
        return refuse("previous_batch", f"receipt {rid} belongs to {receipt.get('job_run_id')}, not {run_id}",
                      "previous_batch")
    started = b.get("started_at") or result.get("started_at")
    if not run_id:
        if receipt.get("job_run_id"):
            return refuse("previous_batch", f"receipt {rid} belongs to job {receipt['job_run_id']}", "previous_batch")
        if not started or str(receipt.get("published_at") or "") < str(started):
            return refuse("unbound_receipt", f"receipt {rid} is not tied to this run", "unknown")
    if online.get("asof") and online["asof"] != rel.meta.get("asof"):
        return refuse("asof_mismatch", f"online {online['asof']} != committed {rel.meta.get('asof')}")
    expected = b.get("data_version") or pub.data_version(cfg)
    if expected and receipt.get("data_version") != expected:
        return refuse("data_version_mismatch", f"release {receipt.get('data_version')}, batch {expected}")
    asof = str(rel.meta.get("release_asof") or rel.meta.get("asof") or "")
    tgt = b.get("target_session")
    if tgt:
        if asof > tgt:
            return refuse("future_asof", f"asof {asof} after target {tgt}")
        days, _ = exchange_calendar(cfg)
        lag = sum(1 for d in days if asof < d <= tgt)
        chain["lag_sessions"] = lag
        if lag > int(b.get("allowed_lag_sessions", 1)):
            return refuse("stale_signal", f"asof {asof} is {lag} sessions behind {tgt}")
        if lag:
            failures.append(("target_session", "data_lagging", f"target {tgt} not reached; signal asof {asof}"))
    elif b and b.get("target_reason"):
        failures.append(("target_session", "unknown_calendar", "target session unknown"))
    if current != rid:
        failures.append(("publication", "superseded", f"{rid} was replaced by {current}"))
        return _verdict(False, "superseded", failures, receipt=receipt, release_id=rid, target=target, chain=chain)
    status = pub.publication_status(cfg, verify=False)
    if not status.get("ok"):
        failures.append(("publication", "publication_unhealthy", str(status.get("reason"))))
        return _verdict(False, "degraded", failures, receipt=receipt, release_id=rid, target=target, chain=chain)
    return _verdict(True, "published", failures, receipt=receipt, release_id=rid, target=target, chain=chain)


def batch_receipt(cfg: dict[str, Any], run_id: str) -> dict[str, Any]:
    """Outcome recorded for exactly ``run_id``, rechecked against the live pointer."""
    from app.services.production import publication as pub

    b = ops_state.read(_batch_file(cfg, run_id))
    if not b:
        return {"core_ok": False, "run_id": run_id, "publication": "unknown", "reason": "no_batch_record"}
    out = {k: b.get(k) for k in ("run_id", "target_session", "data_version", "release_id", "publication",
                                 "finished_at")}
    if not b.get("core_ok"):
        return {**out, "core_ok": False, "reason": b.get("reason") or b.get("publication") or "unfinished"}
    cur = pub.current_release_id(cfg)
    if cur != b.get("release_id"):
        return {**out, "core_ok": False, "publication": "superseded", "reason": f"current is {cur}"}
    return {**out, "core_ok": True}


def _stale_writer(prev: dict[str, Any] | None, run_id: str | None, started: str | None) -> bool:
    if not prev or prev.get("job_run_id") == run_id and run_id:
        return False
    before = prev.get("started_at")
    return bool(before and started and str(started) < str(before))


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
    run_id = os.environ.get("QLIB_JOB_RUN_ID") or result.get("job_run_id")
    started = result.get("started_at") or result.get("generated_at")
    rows = [{"stage": s, "reason": r, "detail": d} for s, r, d in failures]
    rec = {"job_run_id": run_id, "at": ops_state.now_s(), "started_at": started,
           "finished_at": result.get("finished_at"), "target": target, "core_ok": verdict["core_ok"],
           "publication": verdict.get("publication"), "release_id": verdict.get("release_id"),
           "receipt": verdict.get("receipt"), "chain": verdict.get("chain"), "failures": rows}
    if daily and run_id:
        bf = _batch_file(cfg, run_id)
        b = ops_state.read(bf)
        if b:
            why = next((r["reason"] for r in rows), None)
            ops_state.write(bf, {**b, "finished_at": rec["at"], "core_ok": verdict["core_ok"],
                                 "publication": verdict["publication"], "release_id": verdict["release_id"],
                                 "reason": why, "chain": verdict["chain"]})
    out = ops_state.ops_dir(state) / "results" / f"{ops_state.safe_name(task)}.json"
    if _stale_writer(ops_state.read(out), run_id, started) or verdict.get("publication") == "superseded":
        ops_state.write(out.with_name(f"{out.stem}.late.json"), rec)
    else:
        ops_state.write(out, rec)
    if run_id:
        ops_state.set_stage(cfg, "finished", failed_stages=verdict["failed_stages"], target=target,
                            publication=verdict.get("publication"),
                            **({"release_id": verdict["release_id"]} if verdict.get("release_id") else {}))
    bad = {ops_state.safe_name(f"{task}.{s}") for s, _, _ in failures}
    for s, r, d in failures:
        alerts.raise_alert(state, target=target, stage=f"{task}.{s}", reason=r, detail=d,
                           severity="warn" if r == "data_lagging" else "fail")
    if verdict["core_ok"]:
        for a in {x["stage"] for x in alerts.active_alerts(state) if x["stage"].startswith(f"{task}.")} - bad:
            alerts.resolve(state, a, target=target)
    return 0 if verdict["core_ok"] else CORE_FAIL_EXIT
