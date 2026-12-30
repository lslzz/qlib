#!/usr/bin/env python3
"""Isolated factor_ab research run. Needs a registration plan and --authorized-by."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

from app.services.production.experiments import cli  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(cli("factor_ab"))
