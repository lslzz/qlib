#!/usr/bin/env python3
"""Install a downloaded cn_data release after out-of-place validation.

  install --tar X.tar.gz --cn-data DIR [--keep 2]   prints JSON; exit 3 when rejected
  status  --file F key=value ...                    atomic JSON status for freshness checks
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.services.production.release_sync import (  # noqa: E402
    ReleaseRejected,
    install_release,
    write_status,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("install")
    p.add_argument("--tar", required=True)
    p.add_argument("--cn-data", required=True)
    p.add_argument("--keep", type=int, default=2)
    p.add_argument("--audit-days", type=int, default=10)
    p.add_argument("--min-calendar-end", default=None, help="freshness floor (default: live calendar end)")
    p.add_argument("--min-codes", type=int, default=1000, help="minimum feature dirs in a release")
    s = sub.add_parser("status")
    s.add_argument("--file", required=True)
    s.add_argument("fields", nargs="*")
    args = ap.parse_args()

    if args.cmd == "status":
        fields = dict(f.split("=", 1) for f in args.fields)
        print(json.dumps(write_status(args.file, **fields), ensure_ascii=False))
        return 0
    try:
        out = install_release(
            args.tar,
            args.cn_data,
            keep_backups=args.keep,
            audit_days=args.audit_days,
            min_codes=args.min_codes,
            min_calendar_end=args.min_calendar_end,
        )
    except ReleaseRejected as e:
        print(json.dumps({"ok": False, "rejected": str(e)}, ensure_ascii=False))
        return 3
    print(json.dumps({"ok": True, **out}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
