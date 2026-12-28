"""Validate a cn_data release tarball out-of-place, then swap it in atomically.

The live provider is only touched by two ``os.replace`` calls, after the new tree
has been extracted next to it and passed the field-contract audit.
"""

from __future__ import annotations

import json
import os
import shutil
import tarfile
from datetime import datetime
from pathlib import Path
from typing import Any

from app.services.production.data_audit import audit_provider, read_calendar

REQUIRED_POOLS = ("all", "csi300", "csi800")


class ReleaseRejected(RuntimeError):
    pass


def _members(tar: tarfile.TarFile):
    for m in tar.getmembers():
        parts = Path(m.name).parts
        if len(parts) <= 1:
            continue
        if m.issym() or m.islnk() or m.isdev():
            raise ReleaseRejected(f"unexpected link/device member: {m.name}")
        rel = Path(*parts[1:])
        if rel.is_absolute() or ".." in rel.parts:
            raise ReleaseRejected(f"unsafe member path: {m.name}")
        m.name = str(rel)
        yield m


def extract_release(tar_path: Path, dest: Path) -> None:
    """Extract ``qlib_bin/...`` into ``dest`` (top-level dir stripped)."""
    dest.mkdir(parents=True, exist_ok=False)
    try:
        extra = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        with tarfile.open(tar_path, "r:gz") as tar:
            tar.extractall(dest, members=_members(tar), **extra)
    except (tarfile.TarError, OSError, EOFError) as e:
        raise ReleaseRejected(f"corrupt archive: {e}") from e


def validate_tree(
    root: Path,
    *,
    current_calendar_end: str | None,
    audit_days: int = 10,
    min_codes: int = 1000,
) -> dict[str, Any]:
    cal = read_calendar(root) if (root / "calendars" / "day.txt").exists() else []
    if not cal:
        raise ReleaseRejected("missing or empty calendars/day.txt")
    for pool in REQUIRED_POOLS:
        if not (root / "instruments" / f"{pool}.txt").exists():
            raise ReleaseRejected(f"missing instruments/{pool}.txt")
    features = root / "features"
    n_codes = sum(1 for _ in features.iterdir()) if features.is_dir() else 0
    if n_codes < min_codes:
        raise ReleaseRejected(f"too few feature dirs: {n_codes} < {min_codes}")
    if current_calendar_end and cal[-1] < current_calendar_end:
        raise ReleaseRejected(f"release calendar_end {cal[-1]} older than live {current_calendar_end}")
    report = audit_provider(root, days=audit_days, holdings=())
    if not report.get("ok", True):
        raise ReleaseRejected(f"audit failed: {report.get('error')}")
    if report.get("flagged_days"):
        raise ReleaseRejected(f"field-contract flags on {report['flagged_days']}")
    return {"calendar_end": cal[-1], "n_codes": n_codes, "audit_days": len(report.get("days") or [])}


def swap_in(staged: Path, cn_data: Path, *, keep_backups: int, stamp: str) -> Path | None:
    backup = None
    if cn_data.exists():
        backup = cn_data.with_name(f"{cn_data.name}.bak_{stamp}")
        os.replace(cn_data, backup)
    try:
        os.replace(staged, cn_data)
    except OSError:
        if backup is not None:
            os.replace(backup, cn_data)
        raise
    olds = sorted(
        (p for p in cn_data.parent.glob(f"{cn_data.name}.bak_*") if p.is_dir() and p != backup),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for p in olds[max(0, keep_backups - 1):]:
        shutil.rmtree(p, ignore_errors=True)
    return backup


def install_release(
    tar_path: str | Path,
    cn_data: str | Path,
    *,
    keep_backups: int = 2,
    audit_days: int = 10,
    min_codes: int = 1000,
    min_calendar_end: str | None = None,
) -> dict[str, Any]:
    """``min_calendar_end`` overrides the live calendar end as the freshness floor
    (live may hold interim-patched days newer than any trusted release)."""
    tar_path, cn_data = Path(tar_path), Path(cn_data)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    staged = cn_data.with_name(f"{cn_data.name}.incoming_{stamp}_{os.getpid()}")
    live_end = None
    if (cn_data / "calendars" / "day.txt").exists():
        live_cal = read_calendar(cn_data)
        live_end = live_cal[-1] if live_cal else None
    try:
        extract_release(tar_path, staged)
        info = validate_tree(
            staged,
            current_calendar_end=min_calendar_end or live_end,
            audit_days=audit_days,
            min_codes=min_codes,
        )
        backup = swap_in(staged, cn_data, keep_backups=keep_backups, stamp=stamp)
    finally:
        if staged.exists():
            shutil.rmtree(staged, ignore_errors=True)
    return {**info, "backup": str(backup) if backup else None, "previous_calendar_end": live_end}


def write_status(path: str | Path, **fields: Any) -> dict[str, Any]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"updated_at": datetime.now().isoformat(timespec="seconds"), **fields}
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return data
