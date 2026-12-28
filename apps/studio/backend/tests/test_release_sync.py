from __future__ import annotations

import io
import shutil
import tarfile
from pathlib import Path

import pytest
from test_data_audit import _make_provider

from app.services.production import release_sync as rs


def _provider(root: Path, *, patched: int = 0) -> list[str]:
    days = _make_provider(root, patched=patched)
    shutil.copy(root / "instruments" / "csi300.txt", root / "instruments" / "csi800.txt")
    return days


def _tarball(src: Path, out: Path) -> Path:
    with tarfile.open(out, "w:gz") as tar:
        tar.add(src, arcname="qlib_bin")
    return out


def _install(tar: Path, live: Path, **kw):
    return rs.install_release(tar, live, min_codes=1, **kw)


@pytest.fixture()
def live(tmp_path):
    root = tmp_path / "data" / "cn_data"
    _provider(root)
    (root / "LIVE_MARKER").write_text("old", encoding="utf-8")
    return root


def test_good_release_swaps_in_and_keeps_backup(tmp_path, live):
    src = tmp_path / "src"
    days = _provider(src)
    out = _install(_tarball(src, tmp_path / "r.tar.gz"), live)
    assert out["calendar_end"] == days[-1]
    assert not (live / "LIVE_MARKER").exists()
    assert (Path(out["backup"]) / "LIVE_MARKER").read_text() == "old"
    assert not list(live.parent.glob("cn_data.incoming_*"))


def test_contract_violation_is_rejected_and_live_untouched(tmp_path, live):
    src = tmp_path / "src"
    _provider(src, patched=3)
    with pytest.raises(rs.ReleaseRejected, match="field-contract"):
        _install(_tarball(src, tmp_path / "r.tar.gz"), live)
    assert (live / "LIVE_MARKER").exists()
    assert not list(live.parent.glob("cn_data.incoming_*"))
    assert not list(live.parent.glob("cn_data.bak_*"))


def test_older_release_is_rejected(tmp_path, live):
    src = tmp_path / "src"
    _provider(src)
    cal = src / "calendars" / "day.txt"
    cal.write_text("".join(cal.read_text().splitlines(keepends=True)[:-1]), encoding="utf-8")
    with pytest.raises(rs.ReleaseRejected, match="older than live"):
        _install(_tarball(src, tmp_path / "r.tar.gz"), live)
    assert (live / "LIVE_MARKER").exists()


def test_min_calendar_end_overrides_interim_patched_live(tmp_path, live):
    src = tmp_path / "src"
    days = _provider(src)
    cal = src / "calendars" / "day.txt"
    cal.write_text("".join(cal.read_text().splitlines(keepends=True)[:-1]), encoding="utf-8")
    out = _install(_tarball(src, tmp_path / "r.tar.gz"), live, min_calendar_end=days[-3])
    assert out["calendar_end"] == days[-2]
    assert not (live / "LIVE_MARKER").exists()


def test_truncated_archive_is_rejected(tmp_path, live):
    src = tmp_path / "src"
    _provider(src)
    tar = _tarball(src, tmp_path / "r.tar.gz")
    tar.write_bytes(tar.read_bytes()[: tar.stat().st_size // 2])
    with pytest.raises(rs.ReleaseRejected):
        _install(tar, live)
    assert (live / "LIVE_MARKER").exists()


def test_path_traversal_member_is_rejected(tmp_path, live):
    tar_path = tmp_path / "evil.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        info = tarfile.TarInfo("qlib_bin/../../escape.txt")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(rs.ReleaseRejected, match="unsafe"):
        _install(tar_path, live)
    assert not (tmp_path / "escape.txt").exists()
    assert (live / "LIVE_MARKER").exists()


def test_backups_are_pruned_to_keep(tmp_path, live):
    src = tmp_path / "src"
    _provider(src)
    tar = _tarball(src, tmp_path / "r.tar.gz")
    for i in range(3):
        old = live.parent / f"cn_data.bak_2026010{i}_000000"
        old.mkdir()
    out = _install(tar, live, keep_backups=2)
    baks = sorted(p.name for p in live.parent.glob("cn_data.bak_*"))
    assert len(baks) == 2
    assert Path(out["backup"]).name in baks


def test_write_status_is_atomic_json(tmp_path):
    p = tmp_path / "s" / "status.json"
    rs.write_status(p, status="stale", reason="download_failed")
    data = __import__("json").loads(p.read_text())
    assert data["status"] == "stale" and "updated_at" in data
    assert not list(p.parent.glob(".*tmp*"))
