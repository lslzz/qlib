"""Keep instrument list end dates aligned with calendar when only slightly lagging.

Official dumps / same-day patches sometimes leave csi* ends a day behind.
Only bump rows whose end is within ``max_lag_days`` of calendar_end and that
still have feature bins — never rewrite historical delist ends.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from app.services.production.common import dump_json, state_path


_INDEX_LISTS = (
    "csi300.txt",
    "csi500.txt",
    "csi800.txt",
    "csi1000.txt",
    "csiall.txt",
)


def _fname(code: str) -> str:
    c = code.strip().upper()
    if c.startswith(("SH", "SZ", "BJ")):
        return c.lower()
    digits = "".join(ch for ch in c if ch.isdigit())
    if digits.startswith(("5", "6", "9")):
        return f"sh{digits}"
    if digits.startswith(("4", "8")):
        return f"bj{digits}"
    return f"sz{digits}"


def sync_instrument_ends(
    cfg: dict[str, Any] | None = None,
    *,
    max_lag_days: int = 10,
) -> dict[str, Any]:
    """Bump near-current instrument ends up to calendar_end when features exist."""
    from app.services.production.config import load_pipeline_config

    cfg = cfg or load_pipeline_config()
    root = Path(cfg["paths"]["provider_uri"])
    cal_path = root / "calendars" / "day.txt"
    if not cal_path.exists():
        return {"ok": False, "error": "missing calendar"}
    cal_end = cal_path.read_text(encoding="utf-8").strip().splitlines()[-1].strip()
    cal_ts = pd.Timestamp(cal_end)
    inst_dir = root / "instruments"
    features = root / "features"
    updated_files: dict[str, int] = {}

    targets = ["all.txt", *_INDEX_LISTS]
    for name in targets:
        path = inst_dir / name
        if not path.exists():
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        out: list[str] = []
        bumped = 0
        for line in lines:
            parts = line.split()
            if len(parts) < 3:
                out.append(line)
                continue
            code, start, end = parts[0], parts[1], parts[2]
            try:
                end_ts = pd.Timestamp(end)
            except Exception:
                out.append("\t".join(parts[:3]))
                continue
            if end_ts >= cal_ts:
                out.append("\t".join(parts[:3]))
                continue
            lag = int((cal_ts - end_ts).days)
            if lag > int(max_lag_days):
                # Historical / delisted — leave untouched
                out.append("\t".join(parts[:3]))
                continue
            feat = features / _fname(code)
            if feat.exists() and any(feat.glob("*.day.bin")):
                out.append(f"{code}\t{start}\t{cal_end}")
                bumped += 1
            else:
                out.append("\t".join(parts[:3]))
        if bumped:
            path.write_text("\n".join(out) + "\n", encoding="utf-8")
        updated_files[name] = bumped

    result = {
        "ok": True,
        "calendar_end": cal_end,
        "max_lag_days": int(max_lag_days),
        "bumped": updated_files,
        "n_bumped": int(sum(updated_files.values())),
    }
    dump_json(state_path(cfg, "last_instruments_sync.json"), result)
    return result
