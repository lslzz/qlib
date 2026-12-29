#!/usr/bin/env python3
"""Ops entry points used by the shell wrappers.

  ops.py supervise -- <command...>
  ops.py alert <stage> <reason> [detail] [--target YYYY-MM-DD] [--title T] [--dry-run]
  ops.py resolve <stage> [--dry-run]
  ops.py stage <name>
  ops.py alerts
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.services.production import alerts, jobs, ops_state  # noqa: E402
from app.services.production.config import load_pipeline_config  # noqa: E402


def _num(name: str, default: float) -> float:
    return float(os.environ.get(name) or default)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["supervise"]:
        cmd = argv[1:]
        cmd = cmd[1:] if cmd[:1] == ["--"] else cmd
        if not cmd:
            print(__doc__, file=sys.stderr)
            return 2
        cfg = load_pipeline_config()
        ops = cfg.get("ops") or {}
        lock = Path(os.environ.get("LOCK_FILE") or Path(cfg["paths"]["state_dir"]) / ops_state.CORE_LOCK)

        def follow_up() -> None:
            if str(lock.parent) == str(Path(cfg["paths"]["state_dir"])):
                from app.services.production.research import launch_detached

                res = launch_detached(cfg)
                if res.get("status") == "launched":
                    print(f"[wait-idle] research lane started (pid {res['pid']})", flush=True)
                task = os.environ.get("JOB_NAME") or jobs.describe(cmd)[0]
                if task in ("daily", "daily-retry", "evolve-daily") and ops.get("prewarm_after_daily", False):
                    from app.services.production.prewarm import launch_prewarm

                    res = launch_prewarm(cfg)
                    if res.get("status") == "launched":
                        print(f"[wait-idle] page prewarm started (pid {res['pid']})", flush=True)

        return jobs.supervise(
            cmd, lock_file=lock, max_wait=_num("MAX_WAIT_SEC", ops.get("lock_wait_sec", 21600)),
            run_timeout=_num("RUN_TIMEOUT_SEC", ops.get("run_timeout_sec", 14400)),
            poll=_num("POLL_SEC", 30), grace=_num("STOP_GRACE_SEC", 30), task=os.environ.get("JOB_NAME"),
            lane=os.environ.get("JOB_LANE"), after=follow_up)

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("alert")
    a.add_argument("stage")
    a.add_argument("reason")
    a.add_argument("detail", nargs="?", default="")
    a.add_argument("--target", default=datetime.now().strftime("%Y-%m-%d"))
    a.add_argument("--title")
    a.add_argument("--dry-run", action="store_true")
    r = sub.add_parser("resolve")
    r.add_argument("stage")
    r.add_argument("--dry-run", action="store_true")
    s = sub.add_parser("stage")
    s.add_argument("name")
    sub.add_parser("alerts")
    args = ap.parse_args(argv)
    cfg = load_pipeline_config()
    state = os.environ.get("QLIB_OPS_STATE_DIR") or cfg["paths"]["state_dir"]
    if args.cmd == "alert":
        out = alerts.raise_alert(state, target=args.target, stage=args.stage, reason=args.reason,
                                 detail=args.detail, title=args.title, dry_run=args.dry_run)
    elif args.cmd == "resolve":
        out = alerts.resolve(state, args.stage, dry_run=args.dry_run)
    elif args.cmd == "stage":
        ops_state.set_stage(cfg, args.name)
        return 0
    else:
        out = alerts.active_alerts(state)
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
