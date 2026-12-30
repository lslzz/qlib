"""Validate a cn_data release tarball out-of-place, then swap it in atomically.

The staged tree is sealed under its content version and the public entry is
switched in one atomic rename, after the field-contract audit passed.
"""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import tarfile
from datetime import datetime
from pathlib import Path
from typing import Any

from app.services.production import provider_version as pv
from app.services.production.data_audit import audit_provider, contract_audit, load_contract, read_calendar, read_pool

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
    contract: dict[str, Any] | None = None,
    require_contract: bool = False,
) -> dict[str, Any]:
    cal = read_calendar(root) if (root / "calendars" / "day.txt").exists() else []
    if not cal:
        raise ReleaseRejected("missing or empty calendars/day.txt")
    if cal != sorted(set(cal)):
        raise ReleaseRejected("calendar is not strictly increasing")
    for pool in REQUIRED_POOLS:
        if not (root / "instruments" / f"{pool}.txt").exists():
            raise ReleaseRejected(f"missing instruments/{pool}.txt")
        if not read_pool(root, pool):
            raise ReleaseRejected(f"empty instruments/{pool}.txt")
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
    info = {"calendar_end": cal[-1], "n_codes": n_codes, "audit_days": len(report.get("days") or []),
            "admission": "unverified"}
    if contract is not None or require_contract:
        adm = contract_audit(root, contract=contract, days=min(audit_days, 3), source="release")
        if adm["status"] == "blocked":
            raise ReleaseRejected(f"field-contract admission blocked: {adm['blocked'][:8]}")
        info["admission"] = adm["status"]
        info["admission_degraded"] = adm["degraded"]
        info["contract_digest"] = adm["contract_digest"]
    return info


def _exchange(a: Path, b: Path) -> None:
    """Atomically swap two paths (renameat2 RENAME_EXCHANGE)."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.renameat2(-100, os.fsencode(a), -100, os.fsencode(b), 2) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), str(a))


def _drop(path: Path) -> None:
    if path.is_symlink():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path, ignore_errors=True)


def swap_in(staged: Path, cn_data: Path, *, keep_backups: int, stamp: str,
            manifest: dict[str, Any] | None = None) -> Path | None:
    """Seal ``staged`` and switch the entry atomically; readers of the old tree keep reading it."""
    cn_data = pv.resolve_entry(cn_data)
    manifest = manifest or pv.build_manifest(staged)
    tree = pv.seal(Path(staged), cn_data, manifest)
    link_target = os.path.relpath(tree, cn_data.parent)
    backup = None
    if cn_data.is_symlink() or cn_data.exists():
        old = cn_data.resolve()
        if old == tree.resolve():
            return None
        backup = cn_data.with_name(f"{cn_data.name}.bak_{stamp}")
        n = 0
        while backup.exists() or backup.is_symlink():
            n += 1
            backup = cn_data.with_name(f"{cn_data.name}.bak_{stamp}_{n}")
        if cn_data.is_symlink():
            backup.symlink_to(os.readlink(cn_data))
            tmp = cn_data.with_name(f".{cn_data.name}.next-{os.getpid()}")
            _drop(tmp)
            tmp.symlink_to(link_target)
            try:
                os.replace(tmp, cn_data)
            except OSError:
                _drop(tmp)
                _drop(backup)
                raise
        else:
            backup.symlink_to(link_target)
            try:
                _exchange(backup, cn_data)
            except OSError:
                _drop(backup)
                raise
    else:
        tmp = cn_data.with_name(f".{cn_data.name}.next-{os.getpid()}")
        _drop(tmp)
        tmp.symlink_to(link_target)
        os.replace(tmp, cn_data)
    olds = sorted(
        (p for p in cn_data.parent.glob(f"{cn_data.name}.bak_*") if (p.is_dir() or p.is_symlink()) and p != backup),
        key=lambda p: p.lstat().st_mtime_ns,
        reverse=True,
    )
    for p in olds[max(0, keep_backups - 1):]:
        if p.is_symlink() and pv.leased(p.resolve()):
            continue
        _drop(p)
    kept = {cn_data.resolve(), *(p.resolve() for p in cn_data.parent.glob(f"{cn_data.name}.bak_*"))}
    for t in pv.versions_dir(cn_data).iterdir():
        if t.is_dir() and not t.name.startswith(".") and t.resolve() not in kept and not pv.leased(t):
            shutil.rmtree(t)
            pv.manifest_path(t).unlink(missing_ok=True)
            t.with_name(f"{t.name}.id").unlink(missing_ok=True)
    return backup


def install_release(
    tar_path: str | Path,
    cn_data: str | Path,
    *,
    keep_backups: int = 2,
    audit_days: int = 10,
    min_codes: int = 1000,
    min_calendar_end: str | None = None,
    contract_file: str | Path | None = None,
    require_contract: bool = False,
    tag: str | None = None,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """``min_calendar_end`` overrides the live calendar end as the freshness floor
    (live may hold interim-patched days newer than any trusted release)."""
    tar_path, cn_data = Path(tar_path), pv.resolve_entry(cn_data)
    archive_sha = pv._file_sha(str(tar_path))
    if expected_sha256 and archive_sha != expected_sha256.removeprefix("sha256:"):
        raise ReleaseRejected("archive digest mismatch")
    contract = load_contract(contract_file)
    if contract_file and contract is None:
        require_contract = True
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
            contract=contract,
            require_contract=require_contract,
        )
        parent = pv.content_version(cn_data) if cn_data.resolve().parent.name.endswith(".versions") else None
        man = pv.build_manifest(staged, parent=parent, source={
            "kind": "release", "tag": tag, "archive_sha256": archive_sha, "admission": info["admission"],
            "contract_digest": info.get("contract_digest")})
        backup = swap_in(staged, cn_data, keep_backups=keep_backups, stamp=stamp, manifest=man)
    finally:
        if staged.exists():
            shutil.rmtree(staged, ignore_errors=True)
    return {**info, "data_version": man["data_version"], "archive_sha256": archive_sha,
            "backup": str(backup) if backup else None, "previous_calendar_end": live_end}


def write_status(path: str | Path, **fields: Any) -> dict[str, Any]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"updated_at": datetime.now().isoformat(timespec="seconds"), **fields}
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return data
