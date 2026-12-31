from __future__ import annotations

import fcntl
import json
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from app.services.production import ops_state, pipeline_status as ps
from app.services.production import publication as pub

NOW = datetime(2026, 12, 29, 21, 0, 0)


@pytest.fixture()
def cfg(tmp_path, monkeypatch):
    from app.services.production import universe

    monkeypatch.setattr(universe, "filter_pred_tradeable", lambda pred, cfg: pred)
    paths = {k: str(tmp_path / k) for k in ("signal_dir", "report_dir", "state_dir")}
    for p in paths.values():
        Path(p).mkdir()
    return {"paths": {**paths, "qlib_root": str(tmp_path), "provider_uri": str(tmp_path / "none")}}


def _st(cfg):
    return Path(cfg["paths"]["state_dir"])


def _view(cfg):
    return ps.pipeline_status(cfg, now=NOW, live_scopes=lambda: [])


def test_idle_and_leftover_lock_file(cfg):
    v = _view(cfg)
    assert v["core"]["state"] == "idle" and v["daily"]["state"] == "unknown" and v["last_failure"] is None
    assert not (_st(cfg) / "ops").exists()
    (_st(cfg) / ops_state.CORE_LOCK).touch()
    assert _view(cfg)["core"]["state"] == "idle"


def test_holder_is_matched_to_the_live_process(cfg):
    lock = _st(cfg) / ops_state.CORE_LOCK
    with lock.open("a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        assert _view(cfg)["core"]["state"] == "unknown"
        job = ops_state.begin_job(_st(cfg), "daily")
        ops_state.write(_st(cfg) / "ops/job_core.json", {**job, "started_at": "2026-12-29 20:30:00", "stage": "online"})
        core = _view(cfg)["core"]
        assert core["state"] == "running" and core["job"]["elapsed_sec"] == 1800 and core["job"]["stage"] == "online"
        ops_state.write(_st(cfg) / "ops/job_core.json", {**job, "proc_start": "1"})
        assert _view(cfg)["core"]["state"] == "unknown"
    assert _view(cfg)["core"]["last"]["status"] == "interrupted"


def test_pid_reuse_on_stage_record(cfg):
    ops_state.record_stage(_st(cfg), {"stage": "ddgda", "run_id": "r", "status": "running", "pid": os.getpid(),
                                      "proc_start": "0", "log": "/secret/path"})
    row = _view(cfg)["stages"][0]
    assert row["status"] == "interrupted" and "log" not in row


def test_daily_success_requires_the_current_release(cfg):
    idx = pd.MultiIndex.from_tuples([(pd.Timestamp("2026-12-29"), "SH600000")], names=["datetime", "instrument"])
    pred = pd.DataFrame({"score": [1.0]}, index=idx)
    first = pub.publish_release(cfg, pred, {}, producer="t")["release_id"]
    ops_state.write(_st(cfg) / "ops/results/daily.json", {"core_ok": True, "release_id": first, "failures": []})
    assert _view(cfg)["daily"]["state"] == "ok"
    pub.publish_release(cfg, pred, {}, producer="t")
    assert _view(cfg)["daily"]["state"] == "superseded"
    ops_state.record_stage(_st(cfg), {"stage": "alpha360", "run_id": "r2", "status": "memory_pressure",
                                      "reason": "memory_pressure", "memory_peak": 10, "exit_code": 143})
    v = _view(cfg)
    assert v["last_failure"]["stage"] == "alpha360" and v["last_failure"]["memory_peak"] == 10
    json.dumps(v)


def test_status_api_includes_operations():
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as c:
        assert "core" in c.get("/api/production/operations").json()
        assert c.get("/api/production/research-artifacts/../../etc/passwd").status_code == 404


def test_prewarm_status_hides_details(cfg):
    assert _view(cfg)["prewarm"] is None
    ops_state.write(_st(cfg) / "ops/prewarm.json", {"ok": False, "release_id": "r", "finished_at": "t", "pages": [
        {"page": "focus", "ok": False, "reason": "failed", "seconds": 1.0, "detail": "/secret"}]})
    pw = _view(cfg)["prewarm"]
    assert pw["ok"] is False and pw["release_id"] == "r"
    assert pw["pages"][0]["reason"] == "failed" and "secret" not in json.dumps(pw)


def _publish(cfg, day="2026-12-29"):
    idx = pd.MultiIndex.from_tuples([(pd.Timestamp(day), "SH600000")], names=["datetime", "instrument"])
    return pub.publish_release(cfg, pd.DataFrame({"score": [1.0]}, index=idx), {"ensemble_weights": {"m": 1.0}},
                               producer="t")["release_id"]


def test_empty_panel_names_every_gap(cfg):
    v = _view(cfg)
    assert v["champion"]["state"] == "none" and v["candidate"]["state"] == "no_active"
    assert [m["key"] for m in v["candidate"]["configured"]["missing"]][0] == "min_forward_days"
    assert v["candidate"]["configured"]["missing"][0]["unit"] == "mature_sessions"
    assert v["weekly"]["state"] == "not_scheduled" and v["snapshot"]["state"] == "missing"
    assert {"unknown_calendar", "data_missing"} <= set(v["chain"]["issues"])
    json.dumps(v)


def test_chain_flags_revisions_future_dates_and_late_runs(cfg):
    rid = _publish(cfg)
    upd = Path(cfg["paths"]["qlib_root"]) / ".qlib/update_state/data_update_status.json"
    ops_state.write(upd, {"status": "ok", "calendar_end": "2026-12-29", "data_version": "v2"})
    ops_state.write(_st(cfg) / "ops/results/daily.json", {
        "core_ok": False, "publication": "previous_batch", "job_run_id": "b", "at": "2026-12-29 20:00:00",
        "receipt": {"release_id": rid, "job_run_id": "a"}})
    ops_state.write(_st(cfg) / "ops/results/daily.late.json", {"job_run_id": "z", "at": "2026-12-29 20:30:00"})
    v = _view(cfg)
    assert v["daily"]["state"] == "previous_batch"
    assert {"receipt_of_other_run", "late_run_superseded"} <= set(v["chain"]["issues"])
    rel = pub.open_current(cfg)
    chain = ps._chain(cfg, {"calendar_end": "2026-12-29", "data_version": vc.B},
                      {"asof": "2026-12-29", "data_version": vc.A, "release_id": rel.release_id}, None, None, None, NOW)
    assert "same_day_revision" in chain["issues"]
    missing = ps._chain(cfg, {"calendar_end": "2026-12-29", "data_version": vc.A},
                        {"asof": "2026-12-29", "data_version": vc.A, "release_id": rel.release_id},
                        {"job_run_id": "b", "receipt": {"release_id": rel.release_id}}, None, None, NOW)
    assert "receipt_of_other_run" not in missing["issues"] and "batch_unverified" in missing["issues"]
    ops_state.write(upd, {"status": "ok", "calendar_end": "2026-12-30"})
    assert "future_data" in _view(cfg)["chain"]["issues"]
    assert v["champion"]["state"] == "genesis_unverified" and v["champion"]["scores_release_id"] == rid
    _publish(cfg)
    assert _view(cfg)["champion"]["scores_release_id"] == rid


def test_weekly_and_prewarm_states(cfg):
    rid = _publish(cfg)
    cfg["capabilities"] = {"portfolio": {"weekly_replay": {"standalone": True}}}
    assert _view(cfg)["weekly"]["state"] == "missing"
    f = _st(cfg) / "last_weekly_replay.json"
    ops_state.write(f, {"protocol": "weekly_desk_replay_v1", "ok": True})
    assert _view(cfg)["weekly"]["state"] == "outdated_protocol"
    from app.services.production.weekly_replay import PROTOCOL

    ops_state.write(f, {"protocol": PROTOCOL, "ok": True, "run_id": "r", "signal": {"release_id": rid,
                                                                                   "forward_dates": 0},
                        "runs": {"dynamic": {"end": "2026-12-25", "n_weeks": 10, "n_rebalances": 11}}})
    ops_state.write(_st(cfg) / "last_portfolio.json", {"enhanced_indexing": {"ok": False,
                                                                             "blocked_reason": "benchmark_weights"}})
    wk = _view(cfg)["weekly"]
    assert wk["state"] == "ok" and wk["report"]["forward_dates"] == 0 and wk["report"]["n_weeks"] == 10
    assert wk["portfolio"]["enhanced_indexing"]["status"] == "blocked"
    ops_state.write(_st(cfg) / "ops/prewarm.json", {"ok": True, "release_id": rid, "finished_at": "2026-12-29 20:00:00",
                                                    "pages": [{"page": "a", "release_id": rid},
                                                              {"page": "b", "release_id": "x"}]})
    pw = _view(cfg)["prewarm"]
    assert pw["expired"] and pw["mixed_versions"] and pw["current"]
    f.write_text("{")
    assert _view(cfg)["weekly"]["state"] == "unreadable"


def test_candidate_progress_comes_from_frozen_terms(tmp_path, monkeypatch):
    from test_candidate_lifecycle import World

    from app.services.production import candidates as cand

    w = World(tmp_path, monkeypatch)
    cid = w.stage()
    cand.submit(w.cfg, cid)
    w.run(3)
    c = ps.pipeline_status(w.cfg, now=NOW, live_scopes=lambda: [])["candidate"]
    a = c["active"]
    assert c["state"] == "shadow" and a["forward_days"] == 3 and a["required_forward_days"] == 15
    assert a["required_weeks"] == 2 and a["earliest_maturity"] and a["frozen_terms"]["ready"]
    w.run(17)
    c = ps.pipeline_status(w.cfg, now=NOW, live_scopes=lambda: [])["candidate"]
    assert c["state"] == "awaiting_approval" and c["active"]["next_step"] == "manual_approval"
    assert c["active"]["complete_weeks"] == 3


from test_freshness import env  # noqa: E402,F401
import version_cases as vc  # noqa: E402


@pytest.mark.parametrize("case", vc.CASES, ids=vc.IDS)
def test_chain_classifies_versions_and_batches(env, monkeypatch, case):  # noqa: F811
    vc.stage(env, monkeypatch, case)
    chain = vc.view(env)["chain"]
    vc.expect(chain.get("identity"), case)
    assert set(chain["issues"]) & set(vc.ISSUE.values()) == set(chain["identity"]["issues"])


def test_chain_does_not_borrow_a_version_from_another_day(cfg):
    rel = {"asof": "2026-12-29", "data_version": vc.A, "release_id": "r"}
    chain = ps._chain(cfg, {"calendar_end": "2026-12-29"}, rel, None, None,
                      {"calendar_end": "2026-12-28", "data_version": vc.B}, NOW)
    assert chain["data_version"] is None and chain["identity"]["version"] == "missing"
    same = ps._chain(cfg, {"calendar_end": "2026-12-29"}, rel, None, None,
                     {"calendar_end": "2026-12-29", "data_version": vc.A, "checked_at": "2026-12-29T20:00:00"}, NOW)
    assert same["identity"]["version"] == "consistent" and same["data_version_source"] == "freshness"


@pytest.mark.parametrize("bad", [["x"], "text", 7])
def test_corrupt_receipt_is_not_a_receipt(cfg, bad):
    rel = {"asof": "2026-12-29", "data_version": vc.A, "release_id": "r"}
    chain = ps._chain(cfg, {"calendar_end": "2026-12-29", "data_version": vc.A}, rel,
                      {"job_run_id": "j", "receipt": bad}, None, None, NOW)
    assert "receipt_missing" in chain["issues"] and not chain["identity"]["verified"]


def test_outlook_separates_failed_job_readable_release_and_unverified(env, monkeypatch):  # noqa: F811
    rid = vc.stage(env, monkeypatch, vc.CASES[0])
    o = vc.view(env).get("outlook") or {}
    assert o.get("job") == "ok" and o["release"]["readable"] and o["version"] == "verified"
    ops_state.write(_st(env["cfg"]) / "ops/results/daily.json", {
        "job_run_id": "j9", "at": f"{vc.DAY} 21:00:00", "core_ok": False, "release_id": None, "receipt": None})
    o = vc.view(env)["outlook"]
    assert o["job"] == "failed" and o["release"] == {**o["release"], "readable": True, "release_id": rid,
                                                     "from_this_job": False}
    assert o["version"] == "unverified"
    vc.stage(env, monkeypatch, vc.CASES[2])
    assert vc.view(env)["outlook"]["version"] == "unverified"
    vc.stage(env, monkeypatch, vc.CASES[1])
    assert vc.view(env)["outlook"]["version"] == "revised"


def test_outlook_without_anything(cfg):
    o = _view(cfg).get("outlook") or {}
    assert o.get("job") == "unknown" and not o["release"]["readable"] and o["version"] == "unverified"
