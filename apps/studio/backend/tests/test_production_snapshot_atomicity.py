"""Concurrent readers and failed writers never expose a mixed or partial snapshot."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pandas as pd
import pytest

from app.services.production import publication as pub
from app.services.production import snapshot_export as sx
from app.services.production import universe

DAYS = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-03-02", periods=20)]


@pytest.fixture()
def cfg(tmp_path, monkeypatch):
    monkeypatch.setattr(universe, "filter_pred_tradeable", lambda pred, cfg: pred)
    paths = {k: str(tmp_path / k) for k in ("signal_dir", "report_dir", "state_dir")}
    for p in paths.values():
        Path(p).mkdir()
    return {"paths": {**paths, "qlib_root": str(tmp_path), "provider_uri": str(tmp_path / "none")}}


def _publish(cfg, n: int) -> str:
    idx = pd.MultiIndex.from_product([pd.to_datetime(DAYS[:n]), ["SH600000", "SZ000001"]],
                                     names=["datetime", "instrument"])
    return pub.publish_release(cfg, pd.DataFrame({"score": float(n)}, index=idx), {}, producer="t")["release_id"]


def _bind_eval(cfg, rid: str) -> None:
    from app.services.production.evaluate import report_identity

    pub._atomic_bytes(Path(cfg["paths"]["report_dir"]) / "latest_eval.json",
                      json.dumps({"identity": report_identity(cfg, {"release_id": rid})}).encode())


def _export(cfg, n: int) -> dict:
    _bind_eval(cfg, _publish(cfg, n))
    return sx.export_snapshot(cfg)


def _leftovers(cfg) -> list[Path]:
    return list(sx.export_root(cfg).glob(".tmp-*"))


@pytest.mark.parametrize("where", ["file", "rename", "pointer"])
def test_failed_export_keeps_the_previous_snapshot(cfg, monkeypatch, where):
    first = _export(cfg, 3)
    _bind_eval(cfg, _publish(cfg, 4))

    def boom(*a, **k):
        raise OSError("disk full")

    target = {"file": "_write", "rename": "_fsync_dir", "pointer": "_atomic_bytes"}[where]
    with monkeypatch.context() as m:
        m.setattr(sx, target, boom)
        with pytest.raises(OSError):
            sx.export_snapshot(cfg)
    path, manifest = sx.read_current_snapshot(cfg)
    assert path.name == first["snapshot_id"] and manifest["release_id"] == first["release_id"]
    assert not _leftovers(cfg)
    again = sx.export_snapshot(cfg)
    assert sx.read_current_snapshot(cfg)[1]["release_id"] == pub.current_release_id(cfg) == again["release_id"]


def test_late_exporter_cannot_move_the_pointer_back(cfg, monkeypatch):
    _bind_eval(cfg, _publish(cfg, 3))
    real = sx._day_scores
    newer = {}

    def slow(cfg_, rel):
        monkeypatch.setattr(sx, "_day_scores", real)
        newer.update(_export(cfg, 4))
        return real(cfg_, rel)

    monkeypatch.setattr(sx, "_day_scores", slow)
    with pytest.raises(pub.StaleBase):
        sx.export_snapshot(cfg)
    assert sx.read_current_snapshot(cfg)[0].name == newer["snapshot_id"]


def test_tampering_is_detected_and_repaired_by_the_next_export(cfg):
    out = _export(cfg, 3)
    f = Path(out["path"]) / "latest_eval.json"
    good = f.read_bytes()
    f.write_bytes(good + b" ")
    with pytest.raises(pub.PublishError, match="does not match"):
        sx.read_current_snapshot(cfg)
    assert sx.export_snapshot(cfg)["snapshot_id"] == out["snapshot_id"]
    assert f.read_bytes() == good and sx.read_current_snapshot(cfg)[1]["status"] == "complete"


def test_export_is_json_only_and_refuses_corrupt_releases(cfg):
    assert sx.read_current_snapshot(cfg) is None
    out = _export(cfg, 3)
    names = {p.name for p in Path(out["path"]).iterdir()}
    assert names and all(n.endswith(".json") for n in names)
    meta = json.loads((Path(out["path"]) / "pred_latest.meta.json").read_text())
    assert "signal_path" not in meta and cfg["paths"]["signal_dir"] not in json.dumps(meta)
    rel = pub.open_current(cfg)
    (rel.path / pub.OFFICIAL).write_bytes(b"broken")
    with pytest.raises(pub.PublishError, match="does not match"):
        sx.export_snapshot(cfg)
    assert sx.read_current_snapshot(cfg)[0].name == out["snapshot_id"]


def test_concurrent_exports_and_readers_see_whole_versions(cfg):
    _export(cfg, 2)
    stop, errors, seen = threading.Event(), [], set()

    def reader():
        try:
            while not stop.is_set():
                path, man = sx.read_current_snapshot(cfg)
                meta = json.loads((path / "pred_latest.meta.json").read_text())
                day = json.loads((path / "pred_latest_day.json").read_text())
                assert meta["release_id"] == day["release_id"] == man["release_id"]
                assert day["asof"] == man["asof"] == meta["asof"]
                paths = pub.current_signal_paths(cfg)
                live = json.loads(paths["meta"].read_text())
                rows = pd.read_pickle(paths["tradeable"])
                assert live["release_id"] == paths["release_id"] and len(rows) == live["n_tradeable_rows"]
                seen.add(man["snapshot_id"])
        except BaseException as e:  # surfaced by the main thread
            errors.append(e)

    t = threading.Thread(target=reader)
    t.start()
    try:
        last = None
        for n in range(3, 9):
            _bind_eval(cfg, _publish(cfg, n))
            outs: list[dict] = []
            writers = [threading.Thread(target=lambda: outs.append(sx.export_snapshot(cfg))) for _ in range(3)]
            for w in writers:
                w.start()
            for w in writers:
                w.join()
            assert len(outs) == 3 and len({o["snapshot_id"] for o in outs}) == 1
            last = outs[0]
    finally:
        stop.set()
        t.join()
    assert not errors and seen
    assert sx.read_current_snapshot(cfg)[0].name == last["snapshot_id"] and not _leftovers(cfg)


def test_retention_keeps_current_and_drops_abandoned_temp_dirs(cfg):
    cfg["publication"] = {"keep_snapshots": 2}
    _export(cfg, 2)
    root = sx.export_root(cfg)
    (root / ".tmp-abandoned").mkdir()
    _export(cfg, 3)
    last = _export(cfg, 4)
    kept = [p.name for p in root.iterdir() if p.is_dir()]
    assert len(kept) == 2 and last["snapshot_id"] in kept and not _leftovers(cfg)
