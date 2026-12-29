"""Job and stage records for operators; holds no command lines or secrets."""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

CORE_LOCK = ".pipeline_cron.lock"
RESEARCH_LOCK = ".research.lock"


def now_s() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def new_run_id(task: str) -> str:
    return f"{datetime.now():%Y%m%dT%H%M%S}-{safe_name(task)}-{uuid.uuid4().hex[:6]}"


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(name)).strip("-")[:48] or "job"


def ops_dir(cfg_or_state: dict[str, Any] | Path | str) -> Path:
    state = Path(cfg_or_state["paths"]["state_dir"] if isinstance(cfg_or_state, dict) else cfg_or_state)
    d = state / "ops"
    d.mkdir(parents=True, exist_ok=True)
    return d


def peek_dir(cfg_or_state: dict[str, Any] | Path | str) -> Path:
    state = Path(cfg_or_state["paths"]["state_dir"] if isinstance(cfg_or_state, dict) else cfg_or_state)
    return state / "ops"


def read(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def proc_start(pid: int) -> str | None:
    """Kernel start tick of ``pid``; differs when the number is reused."""
    try:
        stat = Path(f"/proc/{int(pid)}/stat").read_text()
    except (OSError, ValueError):
        return None
    rest = stat[stat.rindex(")") + 2:].split()
    if rest[0] == "Z":
        return None
    return rest[19]


def alive(rec: dict[str, Any] | None) -> bool:
    if not rec or not rec.get("pid") or rec.get("proc_start") is None:
        return False
    return proc_start(rec["pid"]) == str(rec["proc_start"])


def identity(pid: int | None = None) -> dict[str, Any]:
    pid = pid or os.getpid()
    return {"pid": pid, "proc_start": proc_start(pid)}


def lock_held(path: Path) -> bool:
    """Ask the kernel whether anyone flocks ``path`` without taking the lock."""
    try:
        st = path.stat()
    except OSError:
        return False
    want = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
    try:
        lines = Path("/proc/locks").read_text().splitlines()
    except OSError:
        return False
    for ln in lines:
        parts = ln.split()
        if "->" in parts:
            continue
        if len(parts) > 5 and parts[5] == want:
            return True
    return False


def begin_job(state: Path | str, task: str, *, lane: str = "core", pid: int | None = None) -> dict[str, Any]:
    rec = {"run_id": new_run_id(task), "task": safe_name(task), "lane": lane, "status": "running",
           "started_at": now_s(), "stage": None, **identity(pid)}
    d = ops_dir(state)
    write(d / f"job_{lane}.json", rec)
    return rec


def set_stage(cfg: dict[str, Any], stage: str, **fields: Any) -> None:
    run_id = os.environ.get("QLIB_JOB_RUN_ID")
    lane = os.environ.get("QLIB_JOB_LANE", "core")
    path = peek_dir(cfg) / f"job_{lane}.json"
    rec = read(path)
    if run_id and rec and rec.get("run_id") == run_id:
        rec.update(stage=stage, stage_at=now_s(), **fields)
        write(path, rec)


def end_job(state: Path | str, rec: dict[str, Any], *, status: str, exit_code: int | None,
            reason: str | None = None, **fields: Any) -> dict[str, Any]:
    d = ops_dir(state)
    cur = read(d / f"job_{rec['lane']}.json") or rec
    if cur.get("run_id") != rec["run_id"]:
        cur = rec
    done = {**cur, **fields, "status": status, "exit_code": exit_code, "reason": reason, "finished_at": now_s()}
    write(d / f"job_{rec['lane']}.json", done)
    write(d / "jobs" / f"{rec['task']}.json", done)
    with (d / "jobs.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(done, ensure_ascii=False, default=str) + "\n")
    if status not in ("ok", "skipped"):
        write(d / "last_failure.json", done)
    return done


def record_stage(state: Path | str, rec: dict[str, Any]) -> None:
    d = ops_dir(state)
    write(d / "stages" / f"{safe_name(rec['stage'])}.json", rec)
    if rec.get("status") not in ("ok", "running", "busy"):
        write(d / "last_failure.json", rec)
