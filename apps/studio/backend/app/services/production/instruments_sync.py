"""Extend instrument lists only on evidence.

``all.txt`` follows observed closes: a row moves forward only as far as its own
later valid close. Index membership is not price availability, so an index list
moves only when an independent membership record for that pool confirms the
members; without one the lag is reported and the list stays as published.
"""

from __future__ import annotations

import json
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
    membership: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """``membership[pool] = {"as_of": day, "members": [...], "source": text}``."""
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
    if membership is None:
        src = (cfg.get("data") or {}).get("membership_evidence")
        membership = json.loads(Path(src).read_text(encoding="utf-8")) if src and Path(src).is_file() else {}
    sealed = root.resolve().parent.name.endswith(".versions") or bool(os.environ.get("QLIB_PROVIDER_PIN"))
    updated_files: dict[str, int] = {}
    carried: dict[str, str] = {}
    kept: dict[str, int] = {}
    unverified: dict[str, str] = {}
    evidence: dict[str, str] = {}
    pending: dict[str, str] = {}

    for name in ["all.txt", *_INDEX_LISTS]:
        path = inst_dir / name
        if not path.exists():
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        rows = [ln.split() for ln in lines]
        ends = [r[2] for r in rows if len(r) >= 3]
        cohort = max(ends) if ends else None
        pool = name[:-4]
        if name != "all.txt":
            updated_files[name] = 0
            if cohort is None:
                unverified[name] = "empty_list"
                continue
            if cohort >= cal_end:
                continue
            ev = membership.get(pool) or {}
            members = {_fname(str(c)) for c in ev.get("members") or ()}
            as_of = str(ev.get("as_of") or "")
            if not members or not ev.get("source") or as_of <= cohort:
                unverified[name] = f"no_membership_evidence_after:{cohort}"
                continue
            new_end = min(as_of, cal_end)
            bumped = 0
            out = []
            current = set()
            for line, r in zip(lines, rows):
                if len(r) >= 3 and r[2] == cohort:
                    current.add(_fname(r[0]))
                    if _fname(r[0]) in members:
                        out.append("\t".join([r[0], r[1], new_end, *r[3:]]))
                        bumped += 1
                        continue
                out.append(line)
            added = sorted(members - current)
            if added:
                # New entrants need their own effective date; never backfill them here.
                unverified[name] = f"unrecorded_entrants:{len(added)}"
                continue
            if bumped:
                pending[name] = "\n".join(out) + "\n"
                carried[name] = cohort
                evidence[name] = str(ev["source"])
            updated_files[name] = bumped
            continue
        bumped = skipped = 0
        out = []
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
            if lag > int(max_lag_days):
                out.append(line)
                continue
            new_end = _last_close_after(root, cal, code, end)
            if new_end is None:
                skipped += 1
                out.append(line)
                continue
            out.append("\t".join([code, start, new_end, *r[3:]]))
            bumped += 1
        if bumped:
            pending[name] = "\n".join(out) + "\n"
        updated_files[name] = bumped
        if skipped:
            kept[name] = skipped

    if sealed and pending:
        # A sealed provider is immutable; changes go through a new staged version.
        bumped_report = {k: v for k, v in updated_files.items() if v}
        result = {"ok": True, "status": "skipped", "reason": "sealed_provider", "calendar_end": cal_end,
                  "would_bump": bumped_report, "bumped": {}, "n_bumped": 0,
                  "membership_unverified": unverified}
        dump_json(state_path(cfg, "last_instruments_sync.json"), result)
        return result
    for name, text in pending.items():
        path = inst_dir / name
        tmp = path.with_name(f".{name}.tmp-{os.getpid()}")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)

    result = {
        "ok": True,
        "calendar_end": cal_end,
        "max_lag_days": int(max_lag_days),
        "bumped": updated_files,
        "n_bumped": int(sum(updated_files.values())),
        "membership_carried_forward_from": carried,
        "membership_evidence": evidence,
        "membership_unverified": unverified,
        "unchanged_without_new_close": kept,
    }
    dump_json(state_path(cfg, "last_instruments_sync.json"), result)
    return result
