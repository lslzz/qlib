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
