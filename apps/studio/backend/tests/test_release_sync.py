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


def _revised(tmp_path, name):
    src = tmp_path / f"src_{name}"
    _provider(src)
    (src / "REV").write_text(name)
    return _tarball(src, tmp_path / f"{name}.tar.gz")


def test_same_day_same_tag_revision_changes_version(tmp_path, live):
    from app.services.production import provider_version as pv

    a = _install(_revised(tmp_path, "a"), live, tag="2026-12-11")
    old_tree = live.resolve()
    assert live.is_symlink() and old_tree.name == a["data_version"] and pv.verify(old_tree)
    b = _install(_revised(tmp_path, "b"), live, tag="2026-12-11")
    assert a["calendar_end"] == b["calendar_end"] and a["data_version"] != b["data_version"]
    assert pv.read_manifest(live.resolve())["parent"] == a["data_version"]
    assert (old_tree / "REV").read_text() == "a" and (live / "REV").read_text() == "b"


def test_pinned_reader_keeps_its_tree_across_swaps(tmp_path, live):
    from app.services.production import provider_version as pv

    _install(_revised(tmp_path, "a"), live)
    cfg = {"paths": {"provider_uri": str(live)}}
    pin = pv.pin(cfg)
    try:
        for n in ("b", "c"):
            _install(_revised(tmp_path, n), live, keep_backups=1)
        assert (Path(cfg["paths"]["provider_uri"]) / "REV").read_text() == "a"
        pv.check_pin(cfg)
        other = pv.apply_pin({"paths": {"provider_uri": str(live)}})
        assert other["paths"]["provider_uri"] == pin["path"]
    finally:
        pv.unpin()
    _install(_revised(tmp_path, "d"), live, keep_backups=1)
    assert not Path(pin["path"]).exists()


def test_interrupted_switch_leaves_entry_intact(tmp_path, live, monkeypatch):
    import os

    from app.services.production import provider_version as pv

    monkeypatch.setattr(rs, "_exchange", lambda *a: (_ for _ in ()).throw(OSError("boom")))
    with pytest.raises(OSError):
        _install(_revised(tmp_path, "a"), live)
    assert (live / "LIVE_MARKER").read_text() == "old" and not list(live.parent.glob("cn_data.bak_*"))
    monkeypatch.undo()
    a = _install(_revised(tmp_path, "b"), live)
    real = os.replace

    def fail(src, dst):
        if Path(dst) == live:
            raise OSError("crash")
        return real(src, dst)

    monkeypatch.setattr(rs.os, "replace", fail)
    with pytest.raises(OSError):
        _install(_revised(tmp_path, "c"), live)
    assert live.resolve().name == a["data_version"] == pv.content_version(live)
    assert not list(live.parent.glob(".cn_data.next-*"))


def test_in_place_edit_is_detected_by_content(tmp_path, live):
    from app.services.production import provider_version as pv

    cfg = {"paths": {"provider_uri": str(live), "state_dir": str(tmp_path / "s")}}
    v1 = pv.pin(cfg)["data_version"]
    try:
        f = live / "features/sh600000/close.day.bin"
        st = f.stat()
        data = bytearray(f.read_bytes())
        data[-1] ^= 1
        f.write_bytes(bytes(data))
        import os

        os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
        with pytest.raises(RuntimeError, match="content changed"):
            pv.check_pin(cfg)
    finally:
        pv.unpin()
    assert pv.content_version(live) != v1


def test_required_contract_and_digest_guard_install(tmp_path, live):
    tar = _revised(tmp_path, "a")
    with pytest.raises(rs.ReleaseRejected, match="digest"):
        _install(tar, live, expected_sha256="0" * 64)
    with pytest.raises(rs.ReleaseRejected, match="unknown_baseline"):
        _install(tar, live, contract_file=tmp_path / "missing.json")
    assert (live / "LIVE_MARKER").exists()
