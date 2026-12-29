#!/usr/bin/env python3
"""Independent freshness / fake-success check (from 21:30 on trading days; no pipeline lock).

Writes ``state_dir/freshness_check.json``; non-ok reports are appended to
``state_dir/alerts.log``. Each failure is alerted once per day and reason and
announced recovered once; ``--no-webhook`` records locally only.
Exit code: 0 ok/warn, 2 fail.

  python scripts/check_data_freshness.py [--now 2026-12-28T21:30] [--no-webhook]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.services.production.config import load_pipeline_config  # noqa: E402
from app.services.production.freshness import check_freshness, notify, persist_report  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--now", default=None, help="ISO timestamp override (for replaying a past check)")
    ap.add_argument("--no-webhook", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_pipeline_config()
    now = datetime.fromisoformat(args.now) if args.now else None
    report = check_freshness(cfg, now=now)
    persist_report(report, Path(cfg["paths"]["state_dir"]))
    local = (lambda *_a, **_k: {"ok": True, "sent": False, "reason": "webhook_not_configured"})
    report["alerts"] = notify(report, Path(cfg["paths"]["state_dir"]), send=local if args.no_webhook else None)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 2 if report["status"] == "fail" else 0


if __name__ == "__main__":
    raise SystemExit(main())
