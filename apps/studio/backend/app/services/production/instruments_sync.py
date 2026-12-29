"""Extend instrument list ends only on evidence from the current cohort.

``all.txt`` follows observed closes: a row moves forward only as far as its own
later valid close. Index membership is separate from price availability: an
index rows are carried forward only when the whole list stops short of the
calendar and at least one member of that last cohort has a later close. The
whole cohort moves together, suspended members included. Members that left the
index earlier are never revived.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.services.production.common import dump_json, state_path
from app.services.production.data_audit import read_field_window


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


def _last_close_after(root: Path, cal: list[str], code: str, end: str) -> str | None:
    lo = int(np.searchsorted(cal, end, side="right"))
    if lo >= len(cal):
        return None
    vals = read_field_window(root, _fname(code), "close", lo, len(cal) - 1)
    hits = np.flatnonzero(np.isfinite(vals) & (vals > 0))
    return cal[lo + int(hits[-1])] if len(hits) else None


def sync_instrument_ends(
    cfg: dict[str, Any] | None = None,
    *,
    max_lag_days: int = 10,
) -> dict[str, Any]:
    from app.services.production.config import load_pipeline_config

    cfg = cfg or load_pipeline_config()
    root = Path(cfg["paths"]["provider_uri"])
    cal_path = root / "calendars" / "day.txt"
    if not cal_path.exists():
        return {"ok": False, "error": "missing calendar"}
    cal = [x.strip() for x in cal_path.read_text(encoding="utf-8").split() if x.strip()]
    cal_end = cal[-1]
    cal_ts = pd.Timestamp(cal_end)
    inst_dir = root / "instruments"
    updated_files: dict[str, int] = {}
    carried: dict[str, str] = {}
    kept: dict[str, int] = {}

    for name in ["all.txt", *_INDEX_LISTS]:
        path = inst_dir / name
        if not path.exists():
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        rows = [ln.split() for ln in lines]
        ends = [r[2] for r in rows if len(r) >= 3]
        cohort = max(ends) if ends else cal_end
        if name != "all.txt" and cal_end > cohort and (cal_ts - pd.Timestamp(cohort)).days <= int(max_lag_days):
            if not any(_last_close_after(root, cal, r[0], cohort) for r in rows if len(r) >= 3 and r[2] == cohort):
                updated_files[name] = 0
                kept[name] = sum(1 for e in ends if e == cohort)
                continue
        bumped = skipped = 0
        out: list[str] = []
        for line, r in zip(lines, rows):
            if len(r) < 3 or r[2] >= cal_end:
                out.append(line)
                continue
            code, start, end = r[:3]
            try:
                lag = int((cal_ts - pd.Timestamp(end)).days)
            except Exception:
                out.append(line)
                continue
            if lag > int(max_lag_days) or (name != "all.txt" and end != cohort):
                out.append(line)
                continue
            new_end = _last_close_after(root, cal, code, end) if name == "all.txt" else cal_end
            if new_end is None:
                skipped += 1
                out.append(line)
                continue
            out.append("\t".join([code, start, new_end, *r[3:]]))
            bumped += 1
        if bumped:
            tmp = path.with_name(f".{name}.tmp-{os.getpid()}")
            tmp.write_text("\n".join(out) + "\n", encoding="utf-8")
            os.replace(tmp, path)
            if name != "all.txt":
                carried[name] = cohort
        updated_files[name] = bumped
        if skipped:
            kept[name] = skipped

    result = {
        "ok": True,
        "calendar_end": cal_end,
        "max_lag_days": int(max_lag_days),
        "bumped": updated_files,
        "n_bumped": int(sum(updated_files.values())),
        "membership_carried_forward_from": carried,
        "unchanged_without_new_close": kept,
    }
    dump_json(state_path(cfg, "last_instruments_sync.json"), result)
    return result
