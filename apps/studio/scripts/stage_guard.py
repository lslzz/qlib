#!/usr/bin/env python3
"""Runs inside a stage's cgroup: confirms the limits, then reports their effect.

stage_guard.py <report.json> <memory_max_bytes> <unit> -- <command...>
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

CGROUP = Path("/sys/fs/cgroup")


def cgroup() -> Path:
    rel = Path("/proc/self/cgroup").read_text().strip().splitlines()[-1].split(":", 2)[2]
    return CGROUP / rel.lstrip("/")


def _int(p: Path) -> int | None:
    try:
        return int(p.read_text().strip())
    except (OSError, ValueError):
        return None


def snapshot(cg: Path) -> dict:
    try:
        events = {k: int(v) for k, v in (ln.split() for ln in (cg / "memory.events").read_text().splitlines())}
    except OSError:
        events = {}
    return {"cgroup": str(cg), "memory_max": _int(cg / "memory.max"), "memory_high": _int(cg / "memory.high"),
            "memory_peak": _int(cg / "memory.peak"), "events": events}


def _write(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


def main(argv: list[str]) -> int:
    report, limit, unit = Path(argv[0]), int(argv[1]), argv[2]
    cmd = argv[argv.index("--") + 1:]
    cg = cgroup()
    info = snapshot(cg)
    page = os.sysconf("SC_PAGE_SIZE")
    confirmed = (cg.name == unit and info["memory_max"] is not None and abs(info["memory_max"] - limit) < page
                 and info["memory_high"] is not None and info["memory_high"] < limit)
    if not confirmed:
        _write(report, {**info, "confirmed": False})
        print("stage_guard: cgroup limit not in effect", file=sys.stderr)
        return 125
    _write(report, {**info, "confirmed": True, "guard_pid": os.getpid()})
    supervisor = os.getppid()
    proc = subprocess.Popen(cmd)

    def watch() -> None:
        # An orphaned stage would escape supervision; end it with its supervisor.
        while proc.poll() is None:
            if os.getppid() != supervisor or not report.exists():
                proc.kill()
                for pid in (cg / "cgroup.procs").read_text().split():
                    if int(pid) != os.getpid():
                        try:
                            os.kill(int(pid), signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                return
            time.sleep(2)

    threading.Thread(target=watch, daemon=True).start()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda s, _f: proc.send_signal(s))
    code = proc.wait()
    _write(report, {**snapshot(cg), "confirmed": True, "child_exit": code})
    return code if code >= 0 else 128 - code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
