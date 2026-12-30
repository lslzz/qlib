"""Only unreferenced, inactive and expired artifacts are listed; quarantine is reversible."""

from __future__ import annotations

import fcntl
import importlib.util
import json
import os
import pickle
import sqlite3
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

from app.services.production import publication as pub

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "storage_retention.py"
spec = importlib.util.spec_from_file_location("storage_retention", SCRIPT)
sr = importlib.util.module_from_spec(spec)
sys.modules["storage_retention"] = sr
spec.loader.exec_module(sr)

OLD = time.time() - 100 * sr.DAY
H1, H2 = "Alpha158.0123456789.pkl", "Alpha158.abcdef0123.pkl"


def _file(p: Path, data: bytes | str = b"x", mtime: float = OLD) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data.encode() if isinstance(data, str) else data)
    os.utime(p, (mtime, mtime))
    return p


def _old_tree(p: Path) -> Path:
    for f in sorted(p.rglob("*"), reverse=True) + [p]:
        os.utime(f, (OLD, OLD))
    return p


def _exp(ml: Path, eid: str, name: str, run: str, task: bytes = b"t") -> Path:
    d = ml / eid
    _file(d / "meta.yaml", f"name: {name}\n")
    _file(d / run / "artifacts" / "task", task)
    return _old_tree(d)


@pytest.fixture
def lay(tmp_path, monkeypatch):
    from app.services.production import universe

    monkeypatch.setattr(universe, "filter_pred_tradeable", lambda pred, cfg: pred)
    studio = tmp_path / "studio"
    prod = studio / "storage" / "production"
    ml = tmp_path / "mlruns"
    paths = {k: str(prod / n) for k, n in (("signal_dir", "signals"), ("report_dir", "reports"),
                                           ("state_dir", "state"))}
    for p in (*paths.values(), ml):
        Path(p).mkdir(parents=True)
    cfg = {"paths": {**paths, "qlib_root": str(tmp_path), "provider_uri": str(tmp_path / "none"),
                     "mlflow_uri": f"file:{ml}"}}
    return sr.Layout(cfg, studio=studio)


def _plan(lay):
    plan = sr.inventory(lay)
    rows = {r["path"]: r for r in plan["eligible"] + plan["retained"]}
    return plan, rows


def _why(lay, p):
    return _plan(lay)[1][str(p)]["retain"]


def test_old_champion_and_transitive_references_are_protected(lay):
    run_id = "a" * 32
    champ_exp = _exp(lay.mlflow, "11", "studio_ddgda_20260101000000", run_id, f"file://{lay.state / H1}".encode())
    tasks = _exp(lay.mlflow, "12", "studio_ddgda_20260101000000_tasks", "b" * 32)
    _exp(lay.mlflow, "13", "studio_ddgda_20260201000000", "c" * 32)
    os.utime(lay.mlflow / "13", (OLD + 10, OLD + 10))
    _file(lay.state / H1)
    _file(lay.state / H2)
    _file(lay.champion / "pred_latest.meta.json", json.dumps({"run_id": run_id}))
    plan, rows = _plan(lay)
    assert plan["blockers"] == []
    assert rows[str(champ_exp)]["retain"] == rows[str(tasks)]["retain"] == "referenced"
    assert rows[str(lay.state / H1)]["retain"] == "referenced"
    assert [r["path"] for r in plan["eligible"]] == [str(lay.state / H2)]
    assert str(lay.champion) in {k["path"] for k in plan["protected"] if k["role"] == "champion_rollback"}


def test_rolling_manager_pickles_count_as_references(lay):
    exp = _exp(lay.mlflow, "21", "data_sim_s40_20260101000000", "d" * 32)
    _exp(lay.mlflow, "22", "data_sim_s40_20260201000000", "e" * 32)
    os.utime(lay.mlflow / "22", (OLD + 10, OLD + 10))
    _file(lay.state / "rolling_online_manager.pkl", pickle.dumps({"rid": "d" * 32}))
    assert _why(lay, exp) == "referenced"


def test_unfinished_jobs_corrupt_manifests_and_held_locks_block(lay):
    idx = pd.MultiIndex.from_tuples([(pd.Timestamp("2026-12-01"), "SH600000")], names=["datetime", "instrument"])
    rid = pub.publish_release(lay.cfg, pd.DataFrame({"score": [1.0]}, index=idx), {}, producer="t")["release_id"]
    _file(lay.state / H1)
    run = lay.research / "runs" / "r1"
    _file(run / "inputs.json", "{}")
    _old_tree(run)
    assert _why(lay, lay.state / H1) is None and _why(lay, run) == "unfinished_research_run"

    job = _file(lay.state / "ops" / "job_core.json", json.dumps({"task": "daily", "status": "running"}))
    plan, rows = _plan(lay)
    assert "unfinished_job:daily" in plan["blockers"] and rows[str(lay.state / H1)]["retain"] == "blocked_inventory"
    job.unlink()

    with (lay.state / ".pipeline_cron.lock").open("a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        assert "lock_held:.pipeline_cron.lock" in _plan(lay)[0]["blockers"]

    db = lay.storage / "qlib_studio.db"
    con = sqlite3.connect(db)
    con.execute("create table jobs (id int, status text, pid int)")
    con.execute("insert into jobs values (1, 'running', 999999999), (2, 'pending', null)")
    con.commit()
    con.close()
    plan = _plan(lay)[0]
    assert plan["warnings"] == ["stale_studio_job:1"] and plan["blockers"] == ["unfinished_studio_job:2"]
    db.unlink()

    (lay.signals / "releases" / rid / "manifest.json").write_text("{broken")
    assert any("manifest.json" in b for b in _plan(lay)[0]["blockers"])


def test_links_and_open_logs_are_skipped(lay, tmp_path):
    outside = _file(tmp_path / "elsewhere.pkl", "keep")
    (lay.state / H1).symlink_to(outside)
    _file(lay.state / H2)
    os.link(lay.state / H2, tmp_path / "hard")
    d = lay.state / "ddgda_csi300_h4_s40_20260101000000"
    d.mkdir()
    (d / "x").symlink_to(outside)
    logs = lay.studio / "logs"
    a = _file(logs / "job_20260101_010101.log")
    b = _file(logs / "job_20260102_010101.log", mtime=OLD + 5)
    c = _file(logs / "job_20251201_010101.log")
    _file(logs / "cron_daily.log")
    with a.open("a"):
        _, rows = _plan(lay)
    assert rows[str(lay.state / H1)]["retain"] == "symlink"
    assert rows[str(lay.state / H2)]["retain"] == "hard_link"
    assert rows[str(d)]["retain"] == "contains_symlink"
    assert rows[str(a)]["retain"] == "open_by_process" and rows[str(b)]["retain"] == "newest_of_family"
    assert rows[str(c)]["retain"] is None and str(logs / "cron_daily.log") not in rows


def test_quarantine_rechecks_references_and_is_reversible(lay):
    _file(lay.state / H1, "one")
    _file(lay.state / H2, "two")
    plan = sr.inventory(lay)
    assert len(plan["eligible"]) == 2 and not lay.quarantine.exists()
    _file(lay.state / "last_x.json", json.dumps({"h": H1}))
    with pytest.raises(sr.RetentionError):
        sr.quarantine(lay, plan, approver=" ")
    rec = sr.quarantine(lay, plan, approver="op")
    assert [m["from"] for m in rec["moved"]] == [str(lay.state / H2)]
    assert rec["skipped"][0]["path"] == str(lay.state / H1)
    assert not (lay.state / H2).exists()
    with pytest.raises(sr.RetentionError, match="observation"):
        sr.purge(lay, rec["batch"], approver="op")
    assert sr.restore(lay, rec["batch"])["restored"] == [str(lay.state / H2)]
    assert (lay.state / H2).read_bytes() == b"two"

    rec = sr.quarantine(lay, sr.inventory(lay), approver="op")
    later = time.time() + 8 * sr.DAY
    ref = _file(lay.reports / "r.json", json.dumps({"h": H2}))
    with pytest.raises(sr.RetentionError, match="referenced again"):
        sr.purge(lay, rec["batch"], approver="op", now=later)
    ref.unlink()
    assert sr.purge(lay, rec["batch"], approver="op", now=later)["freed_bytes"] == 3


def test_cli_inventory_is_read_only(lay, capsys, tmp_path):
    import yaml

    conf = tmp_path / "pipeline.yaml"
    conf.write_text(yaml.safe_dump(lay.cfg))
    before = sorted(map(str, lay.studio.rglob("*")))
    assert sr.main(["--config", str(conf), "--studio", str(lay.studio)]) == 0
    assert sorted(map(str, lay.studio.rglob("*"))) == before
    assert "0 items" in capsys.readouterr().out
    assert sr.main(["--config", str(conf), "--studio", str(lay.studio), "restore", "--batch", "../x"]) == 1


def test_research_store_experiments_are_tracked_per_store(lay):
    lane = lay.research / "mlruns"
    prod = _exp(lay.mlflow, "1000001", "studio_ddgda_20260101000000", "a" * 32)
    old = _exp(lane, "1000001", "studio_ddgda_20260102000000", "b" * 32)
    tasks = _exp(lane, "1000002", "studio_ddgda_20260102000000_tasks", "c" * 32)
    _exp(lane, "1000003", "studio_ddgda_20260201000000", "d" * 32)
    os.utime(lane / "1000003", (OLD + 10, OLD + 10))
    plan, rows = _plan(lay)
    assert plan["blockers"] == []
    assert rows[str(prod)]["retain"] == "newest_of_family"
    assert rows[str(old)]["retain"] is None and rows[str(tasks)]["retain"] is None
    _file(lay.research / "rolling" / "manager.pkl", pickle.dumps({"rid": "c" * 32}))
    _, rows = _plan(lay)
    assert rows[str(tasks)]["retain"] == rows[str(old)]["retain"] == "referenced"


def _release(lay, day: str) -> str:
    idx = pd.MultiIndex.from_tuples([(pd.Timestamp(day), "SH600000")], names=["datetime", "instrument"])
    return pub.publish_release(lay.cfg, pd.DataFrame({"score": [1.0]}, index=idx), {}, producer="t")["release_id"]


def test_evidence_chain_is_listed_and_verified(lay, tmp_path):
    import hashlib

    base = _release(lay, "2026-12-01")
    _release(lay, "2026-12-02")
    _release(lay, "2026-12-03")
    c = lay.signals / "candidates" / "c1"
    _file(c / "manifest.json", json.dumps({"format": "studio_candidate_v1", "candidate_id": "c1"}))
    _file(c / "meta.json", "{}")
    replay = _file(c / "base_replay.pkl", b"base")
    _file(c / "state.json", json.dumps({"status": "shadow", "base_release": base, "long_window": {
        "base_release": base, "base_sha256": hashlib.sha256(b"base").hexdigest()}}))
    day = _file(c / "shadow" / "days" / "d.pkl", b"day")
    _file(c / "shadow" / "manifest.json", json.dumps({"days": {"2026-12-02": {
        "file": "d.pkl", "sha256": hashlib.sha256(b"day").hexdigest()}}}))
    snap = lay.prod / "snapshots"
    _file(snap / "CURRENT.json", json.dumps({"snapshot_id": "s1", "release_id": base}))
    _file(snap / "s1" / "manifest.json", json.dumps({"release_id": base, "files": [{"name": "a.json"}]}))
    _file(snap / "s1" / "a.json", "{}")
    tree = tmp_path / "cn.versions" / "v1"
    _file(tree / "x")
    _file(lay.research / "runs" / "r1" / "inputs.json", json.dumps({"release_id": base, "provider_path": str(tree)}))
    _file(lay.reports / "weekly_replay" / "nav_dynamic.csv", "a")
    old = _file(lay.reports / "weekly_replay" / "w_20260101.json", "{}")
    _file(lay.reports / "weekly_replay" / "w_20260102.json", "{}", mtime=OLD + 5)
    _exp(lay.mlflow, "9", "Default", "f" * 32)

    pruned = pub.prune_releases(lay.cfg, keep=1)
    assert base not in pruned and len(pruned) == 1
    plan, rows = _plan(lay)
    assert plan["blockers"] == []
    why = {e["reason"]: e for e in plan["evidence"]}
    assert {"historical_owners", "candidate_base:c1", "shadow_ledger", "exported_snapshot", "research_input",
            "unfinished_report"} <= set(why)
    assert why["historical_owners"]["metadata_only"] == pruned
    assert rows[str(old)]["retain"] == "unfinished_report"
    assert {"path": str(lay.mlflow / "9"), "reason": "unrecognized_experiment"} in plan["unknown"]
    assert str(tree) in {k["path"] for k in plan["protected"]}

    day.write_bytes(b"changed")
    replay.write_bytes(b"other")
    (snap / "s1" / "a.json").unlink()
    blockers = _plan(lay)[0]["blockers"]
    assert {"shadow_mismatch:c1:2026-12-02", "candidate_base_replay_mismatch:c1",
            "snapshot_file_missing:s1/a.json"} <= set(blockers)


def test_shared_files_are_counted_once_and_new_evidence_stops_quarantine(lay):
    a = _file(lay.state / H1, b"z" * 8192)
    one = sr._allocated([a])
    assert one > 0 and sr._allocated([a, a]) == one
    risk = lay.research / "cache" / "riskdata"
    _file(risk / "v1" / "r.pkl")
    _old_tree(risk / "v1")
    _file(risk / "v2" / "r.pkl", mtime=OLD + 5)
    _file(lay.state / "last_y.json", json.dumps({"data_version": "v1"}))
    plan, rows = _plan(lay)
    assert rows[str(risk / "v1")]["retain"] is None
    assert plan["reclaimable_bytes"] >= one
    _file(lay.research / "runs" / "r9" / "pipeline.yaml", f"riskdata_root: {risk / 'v1'}\n")
    rec = sr.quarantine(lay, plan, approver="op")
    assert [s["path"] for s in rec["skipped"]] == [str(risk / "v1")] and (risk / "v1").is_dir()


def test_leased_provider_behind_an_alias_is_protected(lay, tmp_path):
    real = tmp_path / "data"
    tree = real / "cn.versions" / "v1"
    _file(tree / "x")
    (real / "cn").symlink_to("cn.versions/v1")
    alias = tmp_path / "alias"
    alias.symlink_to(real / "cn")
    lay.cfg["paths"]["provider_uri"] = str(alias)
    lease = _file(tree.parent / ".leases" / "v1", b"")
    with lease.open("a") as fh:
        fcntl.flock(fh, fcntl.LOCK_SH)
        assert {"path": str(tree), "role": "leased_provider", "bytes": 1} in _plan(lay)[0]["protected"]


def test_intraday_evidence_is_protected(lay):
    d = lay.state / "intraday_quotes"
    _file(d / "2026-12-25" / "plan.json", "{}")
    assert str(d) in {k["path"] for k in _plan(lay)[0]["protected"] if k["role"] == "intraday_evidence"}
