"""R3-09: version, session, target, receipt, job and timing are judged separately."""
import json
from datetime import datetime
from pathlib import Path

import pytest

import version_cases as vc
from app.services.production import candidates  # noqa: F401  (bind before data_version is patched)
from app.services.production import freshness as fr
from app.services.production import ops_state
from app.services.production import pipeline_status as ps
from app.services.production import publication as pub
from app.services.production import version_identity as vi
from test_freshness import env  # noqa: F401


def run(change=None, **kw):
    x = vc.inputs()
    if change:
        change(x)
    return vi.classify(**{**x, **kw})


@pytest.mark.parametrize("case", vc.EVIDENCE[:7], ids=vc.EVIDENCE_IDS[:7])
def test_reviewed_single_changes(case):
    got = run(case[1], effective_from=f"{vc.NEXT} 09:30:00")
    assert got["verified"] is case[5]
    if case[3]:
        assert case[3] in got["issues"]
    else:
        assert got["issues"] == []


@pytest.mark.parametrize("case", vc.EVIDENCE, ids=vc.EVIDENCE_IDS)
def test_each_dimension(case):
    _, change, dim, reason, level, verified, usable = case
    got = run(change, calendar=vc.CAL, effective_from=f"{vc.NEXT} 09:30:00")
    vc.expect_evidence(got, dim, reason, level, usable)
    assert got["verified"] is verified
    assert set(got["dimensions"]) == {"version", "session", "target", "receipt", "batch", "job",
                                      "artifact_time", "effective_time"}
    json.dumps(got)


@pytest.mark.parametrize("case", vc.STAGED, ids=vc.STAGED_IDS)
def test_status_and_freshness_consume_the_same_evidence(env, monkeypatch, case):  # noqa: F811
    _, _, dim, reason, level, usable = case
    now = vc.stage_evidence(env, monkeypatch, case)
    rep = fr.check_freshness(env["cfg"], now=now, is_running=lambda: False)
    view = ps.pipeline_status(env["cfg"], now=now, live_scopes=lambda: [])
    for ident in (rep["identity"], view["chain"]["identity"]):
        vc.expect_evidence(ident, dim, reason, level, usable)
    assert rep["identity"] == view["chain"]["identity"]
    o = view["outlook"]
    assert o["ready"] is usable and o["usage"] == rep["identity"]["usage"]
    assert o["release"]["readable"] and o["usage"]["display"] is True
    checks = {c["name"]: c for c in rep["checks"]}
    assert checks["identity_evidence"]["ok"] is usable
    if reason:
        assert reason in view["chain"]["issues"] and reason in checks["identity_evidence"]["detail"]
        assert checks["identity_evidence"]["severity"] == rep["identity"]["level"]


def test_successful_job_with_old_signal(env, monkeypatch):  # noqa: F811
    old = vc.stage(env, monkeypatch, vc.CASES[0])
    f = env["state"] / "ops/results/daily.json"
    rec = ops_state.read(f)
    ops_state.write(f, {**rec, "job_run_id": "j2", "release_id": "newer",
                        "receipt": {**rec["receipt"], "job_run_id": "j2", "release_id": "newer"}})
    o = vc.view(env)["outlook"]
    assert o["job"] == "ok" and o["release"]["release_id"] == old and o["release"]["readable"]
    assert not o["ready"] and "receipt_release_mismatch" in o["usage"]["blocked_by"]


def test_matching_receipt_with_unknown_time(env, monkeypatch):  # noqa: F811
    vc.stage(env, monkeypatch, vc.CASES[0])
    real = pub.publication_status
    monkeypatch.setattr(pub, "publication_status", lambda c, verify=True: {**real(c, verify=verify),
                                                                           "published_at": None})
    v = vc.view(env)
    dims = v["chain"]["identity"]["dimensions"]
    assert dims["receipt"]["level"] == "ok" and dims["artifact_time"]["reason"] == "artifact_time_missing"
    assert not v["outlook"]["ready"] and v["outlook"]["version"] == "unverified"


def _ctx(**kw):
    return run(**{"calendar": vc.CAL, "effective_from": f"{vc.NEXT} 09:30:00", **kw})


def test_schedule_explanations():
    weekend = _ctx(now=datetime(2026, 12, 12, 10))
    assert weekend["ready"] and "market_closed" in weekend["notes"]
    early = _ctx(now=datetime(2026, 12, 14, 18), target_day=vc.NEXT)
    t = early["dimensions"]["target"]
    assert t["status"] == "pending_schedule" and t["level"] == "info" and t["due_day"] == vc.DAY
    assert early["verified"] and not early["ready"] and early["usage"]["current"]
    late = _ctx(now=datetime(2026, 12, 14, 22), target_day=vc.NEXT)
    assert late["dimensions"]["target"]["status"] == "not_reached" and not late["usage"]["current"]
    assert "effective_next_session" in _ctx()["notes"]
    assert "effective_next_session" not in _ctx(now=datetime(2026, 12, 14, 10))["notes"]
    assert "no_change" in _ctx(unchanged=True)["notes"]
    assert "same_day_rerun" in _ctx(rerun=True)["notes"]


@pytest.mark.parametrize("eff,reason", [(None, "effective_time_missing"), ("x", "effective_time_invalid"),
                                        (f"{vc.DAY} 09:30:00", "effective_time_conflict")])
def test_effective_time(eff, reason):
    got = _ctx(effective_from=eff)
    assert got["dimensions"]["effective_time"]["reason"] == reason and not got["ready"]


def test_legacy_stays_displayable_only():
    got = _ctx(signal_version=vc.OLD)
    assert got["usage"]["display"] and not got["usage"]["formal"] and not got["usage"]["current"]


def _borrow(env, monkeypatch, **fresh):
    vc.stage(env, monkeypatch, vc.CASES[0])
    upd = Path(env["cfg"]["paths"]["qlib_root"]) / ".qlib/update_state/data_update_status.json"
    upd.write_text(json.dumps({"status": "ok", "updated_at": f"{vc.DAY}T20:40:00", "calendar_end": vc.DAY}))
    ops_state.write(env["state"] / "freshness_check.json",
                    {"calendar_end": vc.DAY, "data_version": vc.A, "checks": [], **fresh})
    return vc.view(env)


def test_borrowed_version_shows_sampling_time(env, monkeypatch):  # noqa: F811
    v = _borrow(env, monkeypatch, checked_at=f"{vc.DAY}T21:30:00")
    d = v["chain"]["identity"]["dimensions"]["version"]
    assert d["source"] == "freshness" and d["sampled_at"] == f"{vc.DAY}T21:30:00" and v["outlook"]["ready"]


@pytest.mark.parametrize("at", [f"{vc.PREV}T21:30:00", f"{vc.DAY}T20:00:00", None, f"{vc.NEXT}T10:00:00"])
def test_stale_borrowed_version_proves_nothing(env, monkeypatch, at):  # noqa: F811
    v = _borrow(env, monkeypatch, checked_at=at)
    d = v["chain"]["identity"]["dimensions"]["version"]
    assert d["reason"] == "data_version_sample_stale" and d["sampled_at"] == at
    assert not v["chain"]["identity"]["verified"] and not v["outlook"]["ready"]


def test_stored_health_check_is_marked_stale(env, monkeypatch):  # noqa: F811
    v = _borrow(env, monkeypatch, checked_at=f"{vc.PREV}T13:45:00", status="fail")
    assert v["freshness"]["stale"] is True and v["freshness"]["checked_at"] == f"{vc.PREV}T13:45:00"
    v = _borrow(env, monkeypatch, checked_at=f"{vc.DAY}T21:30:00", status="ok")
    assert v["freshness"]["stale"] is False


def test_newer_failed_job_blocks_readiness(env, monkeypatch):  # noqa: F811
    vc.stage(env, monkeypatch, vc.CASES[0])
    ops_state.write(env["state"] / "ops/job_core.json", {"run_id": "j7", "status": "failed",
                                                         "started_at": f"{vc.DAY} 21:30:00"})
    o = vc.view(env)["outlook"]
    assert o["job"] == "failed" and not o["ready"] and "job_failed" in o["usage"]["blocked_by"]


def test_same_day_rerun_through_both_consumers(env, monkeypatch):  # noqa: F811
    import pandas as pd

    vc.stage(env, monkeypatch, vc.CASES[0])
    monkeypatch.setattr(pub, "clock", lambda: f"{vc.DAY} 21:00:00")
    idx = pd.MultiIndex.from_product([pd.to_datetime([vc.DAY]), ["SH600000"]], names=["datetime", "instrument"])
    rid = pub.publish_release(env["cfg"], pd.DataFrame({"score": [2.0]}, index=idx),
                              {"fitted_state": {"mode": "pinned"}}, producer="test")["release_id"]
    vc.record(env, rid, vc.A, vc.DAY, f"{vc.DAY} 21:00:00", job="j2", their="j2", at=f"{vc.DAY} 21:05:00")
    a, b = vc.fresh(env)["identity"], vc.view(env)["chain"]["identity"]
    assert a == b and "same_day_rerun" in a["notes"] and a["ready"]


def test_frontend_labels_every_reason():
    src = (Path(__file__).resolve().parents[2] / "frontend/src/components/PipelineStatusCard.tsx").read_text()
    missing = [r for r in [*vi.LEVELS, *vi.NOTES, *vi.DIMENSIONS] if f"{r}:" not in src]
    assert not missing


def test_incomparable_version_cannot_unlock_promotion(tmp_path, monkeypatch):
    import evidence_double
    from test_candidate_lifecycle import World
    from test_publish_admission import _approval_world

    from app.services.production import candidates as cand

    assert vi.promotion_problem(vc.A, {"data_version": vc.A}) is None
    assert vi.promotion_problem(vc.A, {"data_version": vc.OLD}) == "data_version_incomparable"
    assert vi.promotion_problem(vc.A, {}) == "data_version_missing"
    w = World(tmp_path, monkeypatch)
    cid = w.stage()
    cand.submit(w.cfg, cid)
    got = w.run(20)
    assert got["status"] == "awaiting_approval", got.get("reason")
    _approval_world(w, monkeypatch)
    before = pub.current_release_id(w.cfg)
    with monkeypatch.context() as m:
        m.setattr(vi, "protocol", lambda v: "legacy_date")
        with pytest.raises(pub.PublishError, match="data_version_incomparable"):
            evidence_double.approve(w.cfg, cid, approver="owner")
    with monkeypatch.context() as m:
        real, calls = vi.promotion_problem, []
        m.setattr(vi, "promotion_problem", lambda *a: (calls.append(1), real(*a) if len(calls) == 1
                                                       else "data_version_incomparable")[1])
        with pytest.raises(pub.PublishError, match="data_version_incomparable"):
            evidence_double.approve(w.cfg, cid, approver="owner")
    assert pub.current_release_id(w.cfg) == before
    assert not cand.open_candidate(w.cfg, cid)["state"].get("approval_intent")
    evidence_double.approve(w.cfg, cid, approver="owner")
    assert pub.current_release_id(w.cfg) != before
