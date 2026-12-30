from __future__ import annotations

import hashlib
import json
import pickle
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.services.production import publication as pub
from app.services.production import universe

INSTS = ["SH600000", "SH600001", "SZ000001"]


def _pred(days, seed: int = 0) -> pd.DataFrame:
    idx = pd.MultiIndex.from_product([pd.to_datetime(list(days)), INSTS], names=["datetime", "instrument"])
    return pd.DataFrame({"score": np.random.default_rng(seed).normal(size=len(idx))}, index=idx)


def _on(pred: pd.DataFrame, day: str) -> pd.DataFrame:
    return pred.xs(pd.Timestamp(day), level="datetime")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture()
def cfg(tmp_path, monkeypatch):
    monkeypatch.setattr(universe, "filter_pred_tradeable", lambda pred, cfg: pred.iloc[: max(1, len(pred) - 1)])
    sd = tmp_path / "signals"
    sd.mkdir()
    return {"paths": {"signal_dir": str(sd), "state_dir": str(tmp_path / "state")}}


def _sd(cfg) -> Path:
    return Path(cfg["paths"]["signal_dir"])


def _legacy(cfg, days=("2026-12-21", "2026-12-22")) -> pd.DataFrame:
    sd = _sd(cfg)
    old = _pred(days, seed=1)
    (sd / "pred_latest.pkl").write_bytes(pickle.dumps(old))
    (sd / "pred_tradeable.pkl").write_bytes(pickle.dumps(old.iloc[:2]))
    (sd / "pred_latest.meta.json").write_text(json.dumps({"asof": days[-1], "ensemble_weights": {"a": 1.0}}))
    return old


def test_bootstrap_adopts_legacy_files_byte_for_byte(cfg):
    _legacy(cfg)
    sd = _sd(cfg)
    before = {n: _sha(sd / n) for n in pub.MIRRORS.values() if n != "pred_latest.meta.json"}
    rid = pub.ensure_bootstrapped(cfg)
    rel = pub.open_release(cfg, rid, verify=True)
    assert rel.meta["legacy_replay"] is True and rel.manifest["producer"] == "legacy_import"
    assert _sha(rel.path / pub.OFFICIAL) == before["pred_latest.pkl"]
    assert _sha(rel.path / pub.OFFICIAL_TRADEABLE) == before["pred_tradeable.pkl"]
    assert {n: _sha(sd / n) for n in before} == before
    assert pub.mirrors_in_sync(cfg) == (True, [])
    assert json.loads((sd / "pred_latest.meta.json").read_text())["release_id"] == rid
    assert set(rel.ledger().values()) == {rid}
    assert pub.ensure_bootstrapped(cfg) == rid


def test_published_dates_are_frozen_and_only_later_dates_are_appended(cfg):
    old = _legacy(cfg)
    first = pub.publish_release(cfg, _pred(["2026-12-21", "2026-12-22", "2026-12-23"], seed=2), {"w": 1},
                                producer="online_update")
    assert first["official"]["new_dates"] == 1 and first["official"]["conflicting_dates"] == 2
    official = pub.open_current(cfg).load()
    pd.testing.assert_frame_equal(_on(official, "2026-12-21"), _on(old, "2026-12-21"))
    day23 = _on(official, "2026-12-23").copy()

    reweighted = pub.publish_release(cfg, _pred(["2026-12-22", "2026-12-23"], seed=3), {"w": 2},
                                     producer="adapt_weights")
    assert reweighted["official"]["new_dates"] == 0 and reweighted["asof"] == "2026-12-23"
    cur = pub.open_current(cfg)
    assert cur.release_id == reweighted["release_id"] and cur.meta["w"] == 2
    pd.testing.assert_frame_equal(_on(cur.load(), "2026-12-23"), day23)
    assert cur.ledger()["2026-12-23"] == first["release_id"]
    pd.testing.assert_frame_equal(cur.load(pub.PRED), _pred(["2026-12-22", "2026-12-23"], seed=3))

    same = pub.publish_release(cfg, cur.load(), {"w": 2}, producer="online_update")
    assert same["official"]["conflicting_dates"] == 0 and same["official"]["identical_dates"] == 3


def test_older_replay_never_moves_the_official_asof_backwards(cfg):
    pub.publish_release(cfg, _pred(["2026-12-22", "2026-12-23"]), {}, producer="online_update")
    rel = pub.publish_release(cfg, _pred(["2026-12-18", "2026-12-21"], seed=4), {}, producer="restore_champion")
    assert rel["asof"] == "2026-12-23" and rel["release_asof"] == "2026-12-21"
    assert rel["official"]["replay_only_dates"] == 2 and rel["official"]["new_dates"] == 0
    assert sorted(pub.open_current(cfg).ledger()) == ["2026-12-22", "2026-12-23"]


def test_mirrors_follow_the_current_release(cfg):
    rel = pub.publish_release(cfg, _pred(["2026-12-22"]), {"x": 1}, producer="online_update")
    sd = _sd(cfg)
    files = pub.open_current(cfg).manifest["files"]
    assert _sha(sd / "pred_latest.pkl") == files[pub.OFFICIAL]["sha256"]
    assert _sha(sd / "pred_tradeable.pkl") == files[pub.OFFICIAL_TRADEABLE]["sha256"]
    assert json.loads((sd / "pred_latest.meta.json").read_text())["release_id"] == rel["release_id"]
    assert pub.mirrors_in_sync(cfg) == (True, [])


def test_stale_base_is_refused_and_live_is_unchanged(cfg):
    pub.publish_release(cfg, _pred(["2026-12-22"]), {}, producer="online_update")
    base = pub.current_release_id(cfg)
    newer = pub.publish_release(cfg, _pred(["2026-12-22", "2026-12-23"]), {}, producer="online_update")
    with pytest.raises(pub.StaleBase):
        pub.publish_release(cfg, _pred(["2026-12-22", "2026-12-23", "2026-12-24"]), {}, producer="train_publish",
                            base=base, pre_commit=lambda: pytest.fail("must not swap models"))
    assert pub.current_release_id(cfg) == newer["release_id"]
    assert pub.publication_status(cfg)["ok"]


def test_failure_before_pointer_switch_keeps_the_old_release(cfg, monkeypatch):
    pub.publish_release(cfg, _pred(["2026-12-22"]), {}, producer="online_update")
    sd = _sd(cfg)
    rid = pub.current_release_id(cfg)
    mirror = _sha(sd / "pred_latest.pkl")

    def _boom():
        raise RuntimeError("model swap failed")

    with pytest.raises(RuntimeError, match="model swap failed"):
        pub.publish_release(cfg, _pred(["2026-12-22", "2026-12-23"]), {}, producer="train_publish", pre_commit=_boom)
    assert pub.current_release_id(cfg) == rid and _sha(sd / "pred_latest.pkl") == mirror

    undone = []
    monkeypatch.setattr(pub, "_set_current", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        pub.publish_release(cfg, _pred(["2026-12-22", "2026-12-23"]), {}, producer="train_publish",
                            pre_commit=lambda: (lambda: undone.append(1)))
    assert undone == [1] and pub.current_release_id(cfg) == rid
    assert pub.publication_status(cfg)["ok"]


def test_tampered_release_or_mirror_is_detected(cfg):
    pub.publish_release(cfg, _pred(["2026-12-22"]), {}, producer="online_update")
    rel = pub.open_current(cfg)
    (_sd(cfg) / "pred_latest.pkl").write_bytes(b"x")
    st = pub.publication_status(cfg)
    assert not st["ok"] and st["stale_mirrors"] == ["pred_latest.pkl"]
    pub.refresh_mirrors(cfg)
    assert pub.publication_status(cfg)["ok"]
    (rel.path / pub.OFFICIAL).write_bytes(b"y")
    st = pub.publication_status(cfg)
    assert not st["ok"] and "does not match manifest" in st["reason"]


def test_reader_pinned_to_one_release_survives_a_switch(cfg):
    pub.publish_release(cfg, _pred(["2026-12-22"]), {"gen": 1}, producer="online_update")
    paths = pub.current_signal_paths(cfg)
    pub.publish_release(cfg, _pred(["2026-12-22", "2026-12-23"]), {"gen": 2}, producer="online_update")
    assert json.loads(paths["meta"].read_text())["gen"] == 1
    with paths["pred"].open("rb") as f:
        assert sorted({str(d.date()) for d in pickle.load(f).index.get_level_values("datetime")}) == ["2026-12-22"]
    assert pub.read_current_meta(cfg)["gen"] == 2


def test_publish_lock_serializes_writers(cfg):
    held, release = threading.Event(), threading.Event()

    def _holder():
        with pub.publish_lock(cfg):
            held.set()
            release.wait(5)

    t = threading.Thread(target=_holder)
    t.start()
    held.wait(5)
    try:
        with pytest.raises(pub.PublishError, match="lock busy"):
            with pub.publish_lock(cfg, timeout=0.3):
                pass
    finally:
        release.set()
        t.join()
    with pub.publish_lock(cfg, timeout=1):
        pass


def test_bad_pred_is_refused_before_anything_is_written(cfg):
    p = _pred(["2026-12-22"])
    with pytest.raises(pub.PublishError, match="duplicate"):
        pub.publish_release(cfg, pd.concat([p, p]), {}, producer="online_update")
    with pytest.raises(pub.PublishError, match="MultiIndex"):
        pub.publish_release(cfg, p.reset_index(drop=True), {}, producer="online_update")
    assert pub.current_release_id(cfg) is None and not (_sd(cfg) / "pred_latest.pkl").exists()


def test_republish_and_prune_keep_audit_and_pins(cfg):
    first = pub.publish_release(cfg, _pred(["2026-12-21"], seed=5), {"tag": "champ"}, producer="online_update")
    pub.pin_release(cfg, first["release_id"], role="champion")
    for i, day in enumerate(["2026-12-22", "2026-12-23", "2026-12-24"]):
        pub.publish_release(cfg, _pred(["2026-12-21", day], seed=10 + i), {}, producer="online_update")
    again = pub.republish(cfg, first["release_id"], producer="restore_champion")
    assert again["republished_from"] == first["release_id"] and again["tag"] == "champ"
    assert again["asof"] == "2026-12-24"

    rels = sorted(p.name for p in pub.releases_root(cfg).iterdir() if p.is_dir())
    pruned = pub.prune_releases(cfg, keep=1)
    assert first["release_id"] not in pruned and again["release_id"] not in pruned
    assert set(pruned) == set(rels) - {first["release_id"], again["release_id"]}
    for rid in pruned:
        p = pub.releases_root(cfg) / rid
        assert (p / pub.MANIFEST).is_file() and (p / pub.LEDGER).is_file() and not (p / pub.PRED).exists()
    assert pub.publication_status(cfg)["ok"]


def test_rolling_output_never_goes_live(cfg, tmp_path, monkeypatch):
    from app.services.production import rolling_online as ro

    cfg = {**cfg, "paths": {**cfg["paths"], "report_dir": str(tmp_path / "reports")}}
    monkeypatch.setattr(ro, "filter_pred_tradeable", lambda pred, cfg: pred)
    out = ro._publish_signals(cfg, _pred(["2026-12-22"])["score"], source="test")
    assert out["published_live"] is False
    assert not (_sd(cfg) / "pred_latest.pkl").exists() and pub.current_release_id(cfg) is None
    assert ro.signal_path(cfg).exists() and not (_sd(cfg) / "pred_rolling.pkl").exists()


def test_champion_snapshot_pins_release_and_restore_republishes(cfg, monkeypatch):
    from app.services.production import evolve

    sd = _sd(cfg)
    (sd / "models").mkdir()
    (sd / "models" / "m.pkl").write_bytes(b"champion-model")
    champ = pub.publish_release(cfg, _pred(["2026-12-21", "2026-12-22"], seed=6), {"gen": "champ"},
                                producer="train_publish")
    snap = evolve.snapshot_champion(cfg)
    assert snap["release_id"] == champ["release_id"]
    assert champ["release_id"] in pub.pinned_ids(cfg)

    (sd / "models" / "m.pkl").write_bytes(b"newer-model")
    pub.publish_release(cfg, _pred(["2026-12-22", "2026-12-23"], seed=7), {"gen": "live"}, producer="online_update")
    official_before = pub.open_current(cfg).load()

    out = evolve.restore_champion(cfg)
    assert out["ok"] and out["from_release"] == champ["release_id"]
    cur = pub.open_current(cfg)
    assert cur.meta["gen"] == "champ" and cur.meta["producer"] == "restore_champion"
    pd.testing.assert_frame_equal(cur.load(), official_before)
    assert (sd / "models" / "m.pkl").read_bytes() == b"champion-model"
    pd.testing.assert_frame_equal(evolve._champion_pred(cfg), _pred(["2026-12-21", "2026-12-22"], seed=6))
    assert not list(sd.glob(".models.old-*"))


def test_signal_from_other_models_is_refused(cfg):
    sd = _sd(cfg)
    (sd / "models").mkdir()
    (sd / "models" / "manifest.json").write_text(json.dumps({"members_digest": "A"}))
    meta = {"fitted_state": {"mode": "pinned", "members_digest": "B"}}
    with pytest.raises(pub.PublishError, match="do not match"):
        pub.publish_release(cfg, _pred(["2026-12-22"]), meta, producer="online_update")
    assert pub.current_release_id(cfg) is None


def test_failed_model_swap_leaves_no_orphan_release(cfg):
    pub.publish_release(cfg, _pred(["2026-12-22"]), {}, producer="online_update")
    before = sorted(p.name for p in pub.releases_root(cfg).iterdir())

    def _boom():
        raise RuntimeError("swap")

    with pytest.raises(RuntimeError):
        pub.publish_release(cfg, _pred(["2026-12-23"]), {}, producer="train_publish", pre_commit=_boom)
    assert sorted(p.name for p in pub.releases_root(cfg).iterdir()) == before


@pytest.mark.parametrize("start", ["empty", "legacy", "current"])
def test_migration_rehearsal_only_counts_days_after_the_boundary(cfg, monkeypatch, start):
    days = ["2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24"]
    if start == "legacy":
        _legacy(cfg, tuple(days[:2]))
    elif start == "current":
        monkeypatch.setattr(pub, "clock", lambda: f"{days[1]} 21:00:00")
        pub.publish_release(cfg, _pred(days[:2], 1), {}, producer="online_update")
    first = 2 if start != "empty" else 0
    for k in range(max(first, 1), 4):
        monkeypatch.setattr(pub, "clock", lambda k=k: f"{days[k]} 21:00:00")
        pub.publish_release(cfg, _pred(days[:k + 1], 1), {}, producer="online_update")
    rel = pub.open_current(cfg)
    rows = pub.official_days(cfg, rel, days)
    genesis = "legacy_unverified" if start == "legacy" else "genesis_unverified"
    assert rows[days[0]].get("problem") == genesis and rows[days[1]].get("problem") == genesis
    assert not rows[days[2]].get("problem") and not rows[days[3]].get("problem")
    if start == "legacy":
        assert rows[days[0]]["effective_from"] is None


def test_backfilled_days_and_lost_receipts(cfg, monkeypatch):
    days = ["2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24"]
    monkeypatch.setattr(pub, "clock", lambda: f"{days[0]} 21:00:00")
    pub.publish_release(cfg, _pred(days[:1]), {}, producer="online_update")
    monkeypatch.setattr(pub, "clock", lambda: f"{days[2]} 21:00:00")
    with monkeypatch.context() as m:
        m.setattr(pub, "_append_receipt", lambda *a: (_ for _ in ()).throw(OSError("full")))
        out = pub.publish_release(cfg, _pred(days[:3]), {}, producer="online_update")
    assert out["receipt"]["receipt_error"] == "full"
    rel = pub.open_current(cfg)
    rows = pub.official_days(cfg, rel, days[1:3])
    assert rows[days[1]]["problem"] == "backfilled" and "problem" not in rows[days[2]]
    monkeypatch.setattr(pub, "clock", lambda: f"{days[3]} 21:00:00")
    pub.publish_release(cfg, _pred(days), {}, producer="online_update")
    log = [json.loads(x) for x in (pub.releases_root(cfg) / pub.RECEIPTS).read_text().splitlines()]
    assert [r["release_id"] for r in log if r.get("recovered")] == [out["release_id"]]


def test_pruning_keeps_referenced_releases_and_historical_owners(cfg):
    days = ["2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-25"]
    ids = [pub.publish_release(cfg, _pred(days[:i + 1], seed=i), {}, producer="online_update")["release_id"]
           for i in range(len(days))]
    state = Path(cfg["paths"]["state_dir"])
    (state / "ops").mkdir(parents=True, exist_ok=True)
    (state / "last_promotion.json").write_text(json.dumps({"previous_release": ids[0], "release_id": ids[1]}))
    (state / "ops" / "research_queue.json").write_text(json.dumps({"weekly_replay": {"expected_release_id": ids[2]}}))
    refs = pub.release_references(cfg)
    assert refs[ids[0]] == ["rollback_chain"] and refs[ids[2]] == ["research_queue"]
    assert pub.prune_releases(cfg, keep=1) == [ids[3]]
    pub.open_release(cfg, ids[0], verify=True)
    owners = pub.official_days(cfg, pub.open_current(cfg), days)
    assert owners[days[3]]["owner"] == ids[3] and not owners[days[3]].get("problem")

    (state / "last_promotion.json").write_text("{broken")
    with pytest.raises(ValueError):
        pub.prune_releases(cfg, keep=1)
    assert (pub.releases_root(cfg) / ids[0] / pub.PRED).is_file()
