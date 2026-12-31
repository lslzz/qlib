#!/usr/bin/env python3
"""Project-wide validation usage ledger."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

from app.services.production.experiments import usage_cli  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(usage_cli())
