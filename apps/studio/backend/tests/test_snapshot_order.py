"""R3-08: every committed export carries a verifiable order for consumers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.services.production import publication as pub
from app.services.production import snapshot_export as sx
from test_production_snapshot_atomicity import _bind_eval, _export, _publish, cfg  # noqa: F401


def _order(cfg):
    return json.loads((sx.export_root(cfg) / sx.ORDER).read_text())


def _revise(cfg, rid, n):
    f = Path(cfg["paths"]["report_dir"]) / "latest_eval.json"
    ev = json.loads(f.read_text())
    assert ev["identity"]["release_id"] == rid
    f.write_text(json.dumps({**ev, "revision": n}))
    return sx.export_snapshot(cfg)


def test_commits_are_numbered_and_bound(cfg):
    a, b = _export(cfg, 3), _export(cfg, 4)
    o = _order(cfg)
    assert o["protocol"] == sx.ORDER_PROTOCOL and o["epoch"]
    assert [(c["seq"], c["snapshot_id"]) for c in o["commits"]] == [(1, a["snapshot_id"]), (2, b["snapshot_id"])]
    path, man = sx.read_current_snapshot(cfg)
    last = o["commits"][-1]
    assert last["release_id"] == man["release_id"] and last["asof"] == man["asof"]
    assert last["manifest_sha256"] == sx.manifest_digest(man)
    assert last["lineage"] == [a["release_id"]]


def test_repeat_export_keeps_its_number(cfg):
    _export(cfg, 3)
    before = (sx.export_root(cfg) / sx.ORDER).read_bytes()
    sx.export_snapshot(cfg)
    assert (sx.export_root(cfg) / sx.ORDER).read_bytes() == before


def test_revisions_and_skipped_releases(cfg):
    a = _export(cfg, 3)
    skipped = _publish(cfg, 4)
    b = _export(cfg, 4)
    c = _revise(cfg, b["release_id"], 1)
    d = _revise(cfg, b["release_id"], 2)
    e = _revise(cfg, b["release_id"], 1)
    rows = _order(cfg)["commits"]
    assert [r["snapshot_id"] for r in rows] == [x["snapshot_id"] for x in (a, b, c, d, e)]
    assert e["snapshot_id"] == c["snapshot_id"] and [r["seq"] for r in rows] == [1, 2, 3, 4, 5]
    assert rows[1]["lineage"] == [skipped, a["release_id"]]


def test_abandoned_commit_is_dropped(cfg, monkeypatch):
    a = _export(cfg, 3)
    _bind_eval(cfg, _publish(cfg, 4))
    real = sx._atomic_bytes

    def fail(path, data):
        if path.name == "CURRENT.json":
            raise OSError("power lost")
        real(path, data)

    with monkeypatch.context() as m:
        m.setattr(sx, "_atomic_bytes", fail)
        with pytest.raises(OSError):
            sx.export_snapshot(cfg)
    lost = _order(cfg)["commits"][-1]["snapshot_id"]
    assert sx.read_current_snapshot(cfg)[0].name == a["snapshot_id"]
    c = _export(cfg, 5)
    assert [r["snapshot_id"] for r in _order(cfg)["commits"]] == [a["snapshot_id"], c["snapshot_id"]]
    assert lost != c["snapshot_id"]


def test_existing_export_is_seeded(cfg):
    a = _export(cfg, 3)
    (sx.export_root(cfg) / sx.ORDER).unlink()
    b = _export(cfg, 4)
    assert [r["snapshot_id"] for r in _order(cfg)["commits"]] == [a["snapshot_id"], b["snapshot_id"]]


def test_corrupt_order_starts_a_new_epoch(cfg):
    _export(cfg, 3)
    old = _order(cfg)["epoch"]
    (sx.export_root(cfg) / sx.ORDER).write_text("{")
    b = _export(cfg, 4)
    o = _order(cfg)
    assert o["epoch"] != old and o["commits"][-1]["snapshot_id"] == b["snapshot_id"]


def test_history_is_bounded(cfg, monkeypatch):
    monkeypatch.setattr(sx, "ORDER_KEEP", 3)
    for n in range(2, 7):
        _export(cfg, n)
    assert [r["seq"] for r in _order(cfg)["commits"]] == [3, 4, 5]


def test_digest_ignores_only_creation_time(cfg):
    _export(cfg, 3)
    man = sx.read_current_snapshot(cfg)[1]
    assert sx.manifest_digest({**man, "created_at": "x"}) == sx.manifest_digest(man)
    assert sx.manifest_digest({**man, "model_version": "x"}) != sx.manifest_digest(man)
