"""Run one heavy stage inside a verified memory cgroup with a hard time limit."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.services.production import ops_state

GB = 1024 ** 3
STUDIO = Path(__file__).resolve().parents[4]


def meminfo() -> dict[str, int]:
    out = {}
    for ln in Path("/proc/meminfo").read_text().splitlines():
        k, v = ln.split(":", 1)
        out[k] = int(v.split()[0]) * 1024
    return out


def memory_budget(cfg: dict[str, Any], stage: str, info: dict[str, int] | None = None) -> dict[str, Any]:
    """Smaller of the configured cap and what the host can spare right now."""
    evo = cfg.get("evolution") or {}
    iso = {**(evo.get("isolation") or {}), **((evo.get("isolation") or {}).get("stages") or {}).get(stage, {})}
    info = info or meminfo()
    total, avail = info["MemTotal"], info["MemAvailable"]
    cap_gb = iso.get("memory_max_gb", evo.get("capabilities_memory_max_gb"))
    if cap_gb is not None:
        cap, source = float(cap_gb) * GB, "memory_max_gb"
        ratio = float(iso.get("memory_high_ratio", 0.9))
    else:
        mx = min(95.0, float(evo.get("capabilities_memory_max_pct", 85)))
        hi = min(mx, float(evo.get("capabilities_memory_high_pct", 80)))
        cap, source = total * mx / 100, "legacy_percent"
        ratio = min(0.95, hi / mx)
    reserve = float(iso.get("reserve_gb", 3)) * GB
    floor = float(iso.get("min_memory_gb", 4)) * GB
    usable = avail - reserve
    limit = int(min(cap, usable)) // (1024 ** 2) * (1024 ** 2)
    ratio = max(0.5, min(0.95, ratio))
    return {"limit": limit, "high": int(limit * ratio), "floor": int(floor), "source": source,
            "available": avail, "sufficient": limit >= floor,
            "timeout": int(iso.get("timeout_sec", 7200)), "grace": float(iso.get("grace_sec", 20)),
            "stall": float(iso.get("memory_stall_sec", 300)),
            "swap": int(float(iso.get("swap_max_gb", 2)) * GB)}


def systemd_env(env: dict[str, str]) -> dict[str, str]:
    env = dict(env)
    rt = env.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    if Path(rt).exists():
        env.setdefault("XDG_RUNTIME_DIR", rt)
        if (Path(rt) / "bus").exists():
            env.setdefault("DBUS_SESSION_BUS_ADDRESS", f"unix:path={rt}/bus")
    return env


@dataclass
class SystemdScope:
    """Launch backend; tests substitute their own."""

    def available(self, env: dict[str, str]) -> str | None:
        exe = shutil.which("systemd-run")
        if not exe:
            return "systemd_run_missing"
        try:
            r = subprocess.run([exe, "--user", "--scope", "--quiet", "--collect", "--", "/bin/true"], env=env,
                               capture_output=True, text=True, timeout=15)
        except (OSError, subprocess.TimeoutExpired) as e:
            return f"systemd_probe_failed:{type(e).__name__}"
        return None if r.returncode == 0 else "systemd_user_session_unavailable"

    def command(self, unit: str, budget: dict[str, Any], report: Path, cmd: list[str]) -> list[str]:
        import sys

        return ["systemd-run", "--user", "--scope", "--quiet", "--collect", f"--unit={unit}",
                "-p", f"MemoryHigh={budget['high']}", "-p", f"MemoryMax={budget['limit']}",
                "-p", f"MemorySwapMax={budget['swap']}", "-p", "OOMPolicy=continue",
                "-p", "CPUWeight=50",
                "-p", f"RuntimeMaxSec={int(budget['timeout'] + budget['grace'] + 60)}",
                "--", sys.executable, str(STUDIO / "scripts" / "stage_guard.py"), str(report),
                str(budget["limit"]), f"{unit}.scope", "--", *cmd]

    def members(self, report: Path) -> list[int]:
        cg = (ops_state.read(report) or {}).get("cgroup")
        if not cg:
            return []
        try:
            return [int(x) for x in (Path(cg) / "cgroup.procs").read_text().split()]
        except OSError:
            return []

    def kill(self, unit: str, sig: signal.Signals, env: dict[str, str]) -> None:
        subprocess.run(["systemctl", "--user", "kill", f"--signal={sig.name}", f"{unit}.scope"], env=env,
                       capture_output=True, timeout=15, check=False)

    def daemon_reason(self, unit: str, env: dict[str, str]) -> str | None:
        try:
            r = subprocess.run(["journalctl", "--user", "-u", f"{unit}.scope", "--no-pager", "-o", "cat", "-n", "20"],
                               env=env, capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            return None
        text = r.stdout.lower()
        if "oom" in text or "out of memory" in text:
            return "systemd_oom"
        if "timeout" in text or "runtime max" in text:
            return "systemd_runtime_limit"
        return None


def _sample(report: Path, seen: dict[str, Any]) -> None:
    cg = (ops_state.read(report) or {}).get("cgroup")
    if not cg:
        return
    try:
        seen["peak"] = max(seen.get("peak", 0), int((Path(cg) / "memory.peak").read_text()))
        seen["events"] = {k: int(v) for k, v in (ln.split() for ln in (Path(cg) / "memory.events").read_text().splitlines())}
        seen["current"] = int((Path(cg) / "memory.current").read_text())
        for ln in (Path(cg) / "memory.pressure").read_text().splitlines():
            if ln.startswith("full"):
                seen["psi_full"] = float(ln.split()[1].split("=")[1])
    except (OSError, ValueError):
        pass


def _group_members(pgid: int) -> list[int]:
    out = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            s = (d / "stat").read_text()
            f = s[s.rindex(")") + 2:].split()
        except OSError:
            continue
        if int(f[2]) == pgid and f[0] != "Z":
            out.append(int(d.name))
    return out


def _signal_group(pgid: int, sig: signal.Signals) -> None:
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass


def classify(code: int, *, timed_out: bool, guard: dict[str, Any] | None, events: dict[str, int],
             daemon: str | None) -> str:
    if guard is not None and not guard.get("confirmed"):
        return "isolation_unconfirmed"
    if timed_out or daemon == "systemd_runtime_limit":
        return "timeout"
    if guard is None:
        return "isolation_unavailable"
    if events.get("oom_kill") or events.get("oom_group_kill"):
        return "oom"
    if code == 0:
        return "ok"
    if daemon == "systemd_oom":
        return "oom"
    if code in (-9, 137):
        return "killed"
    if code in (-15, 143, -2, 130):
        return "terminated"
    return "failed"


def _interrupted(*_: Any) -> None:
    raise SystemExit(143)


def run_isolated(cmd: list[str], cfg: dict[str, Any], *, stage: str, run_id: str, workdir: Path, cwd: Path,
                 env: dict[str, str], state: Path | str, launcher: Any = None,
                 info: dict[str, int] | None = None, poll: float = 0.5,
                 timeout_sec: int | None = None) -> dict[str, Any]:
    launcher = launcher or SystemdScope()
    budget = memory_budget(cfg, stage, info)
    if timeout_sec is not None:
        budget["timeout"] = timeout_sec
    rec: dict[str, Any] = {"stage": stage, "run_id": run_id, "started_at": ops_state.now_s(), "status": "running",
                           "memory_limit": budget["limit"], "memory_high": budget["high"],
                           "budget_source": budget["source"], "timeout_sec": budget["timeout"],
                           **ops_state.identity()}

    def finish(status: str, **fields: Any) -> dict[str, Any]:
        rec.update(status=status, ok=status == "ok", finished_at=ops_state.now_s(), **fields)
        ops_state.record_stage(state, rec)
        return rec

    env = systemd_env(env)
    if not budget["sufficient"]:
        return finish("insufficient_memory", reason=f"budget {budget['limit'] / GB:.1f}G < "
                                                    f"{budget['floor'] / GB:.1f}G")
    why = launcher.available(env)
    if why:
        return finish("isolation_unavailable", reason=why)

    unit = "qlib-stage-" + ops_state.safe_name(run_id)[-40:] + "-" + ops_state.safe_name(stage)[:20]
    workdir.mkdir(parents=True, exist_ok=True)
    report, log = workdir / f"{ops_state.safe_name(stage)}.cgroup.json", workdir / f"{ops_state.safe_name(stage)}.log"
    rec.update(scope=f"{unit}.scope", log=str(log))
    seen: dict[str, Any] = {}
    timed_out = stalled = False
    pressed_since: float | None = None
    with log.open("w") as out:
        proc = subprocess.Popen(launcher.command(unit, budget, report, cmd), cwd=str(cwd), env=env, stdout=out,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
                                close_fds=True)
        rec["stage_pid"] = proc.pid
        ops_state.record_stage(state, rec)

        def leftover() -> list[int]:
            return sorted(set(launcher.members(report)) | set(_group_members(proc.pid)))

        def stop(sig: signal.Signals) -> None:
            _signal_group(proc.pid, sig)
            launcher.kill(unit, sig, env)

        def reap() -> list[int]:
            if proc.poll() is None or leftover():
                stop(signal.SIGTERM)
                end = time.monotonic() + budget["grace"]
                while time.monotonic() < end and (proc.poll() is None or leftover()):
                    time.sleep(0.05)
            if proc.poll() is None or leftover():
                stop(signal.SIGKILL)
                for pid in leftover():
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
            end = time.monotonic() + 10
            while leftover() and time.monotonic() < end:
                time.sleep(0.05)
            return leftover()

        deadline = time.monotonic() + budget["timeout"]
        main_thread = threading.current_thread() is threading.main_thread()
        old = signal.signal(signal.SIGTERM, _interrupted) if main_thread else None
        try:
            while proc.poll() is None:
                _sample(report, seen)
                # MemoryHigh throttles instead of killing; a stalled stage is ended explicitly.
                if seen.get("psi_full", 0.0) >= 50 and seen.get("current", 0) >= budget["high"] * 0.95:
                    pressed_since = pressed_since or time.monotonic()
                    if time.monotonic() - pressed_since >= budget["stall"]:
                        stalled = True
                        break
                else:
                    pressed_since = None
                if time.monotonic() >= deadline:
                    timed_out = True
                    break
                time.sleep(min(poll, max(0.01, deadline - time.monotonic())))
        except BaseException:
            reap()
            finish("terminated", reason="supervisor_interrupted", exit_code=proc.returncode)
            raise
        finally:
            if main_thread:
                signal.signal(signal.SIGTERM, old)
        rest = reap()
    guard = ops_state.read(report)
    events = (guard or {}).get("events") if guard and "child_exit" in guard else seen.get("events", {})
    events = events or seen.get("events", {})
    code = proc.returncode if proc.returncode is not None else -9
    daemon = launcher.daemon_reason(unit, env) if code != 0 else None
    status = classify(code, timed_out=timed_out, guard=guard, events=events, daemon=daemon)
    if stalled:
        status = "memory_pressure"
    if rest:
        status = "leaked_processes"
    peak = max(seen.get("peak", 0), (guard or {}).get("memory_peak") or 0) or None
    return finish(status, exit_code=code, timed_out=timed_out, memory_peak=peak, cgroup_events=events,
                  daemon_reason=daemon, leftover_pids=rest, reason=None if status == "ok" else status)
