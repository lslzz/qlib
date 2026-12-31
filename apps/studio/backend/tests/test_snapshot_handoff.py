"""R3-07: the committed export exposes the full identity consumers reconcile against."""

from __future__ import annotations

from app.services.production import pipeline_status as ps
from app.services.production import snapshot_export as sx
from test_production_snapshot_atomicity import _export, cfg  # noqa: F401


def test_status_carries_the_handoff_identity(cfg):
    (cfg_models := sx.export_root(cfg).parent / "signal_dir" / "models").mkdir()
    (cfg_models / "m.pkl").write_bytes(b"m")
    _export(cfg, 3)
    out = _export(cfg, 4)
    man = sx.read_current_snapshot(cfg)[1]
    st = ps._snapshot(cfg, {"release_id": out["release_id"]})
    assert st["state"] == "ok" and man["model_version"]
    assert (st["snapshot_id"], st["release_id"], st["asof"], st["model_version"]) == (
        man["snapshot_id"], man["release_id"], man["asof"], man["model_version"])
    assert st["export_seq"] == 2 and st["export_epoch"]


def test_status_without_order_record(cfg):
    out = _export(cfg, 3)
    (sx.export_root(cfg) / sx.ORDER).write_text("{")
    st = ps._snapshot(cfg, {"release_id": "other"})
    assert st["state"] == "lagging" and st["snapshot_id"] == out["snapshot_id"] and st["export_seq"] is None
