"""One table of version and batch inputs shared by every consumer of the classification."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

from app.services.production import freshness as fr
from app.services.production import ops_state
from app.services.production import pipeline_status as ps
from app.services.production import publication as pub

DAY = "2026-12-11"
NOW = datetime(2026, 12, 11, 22, 0)
A, B = "dv1-" + "a" * 32, "dv1-" + "b" * 32
OLD = f"{DAY}@{DAY}"

# name, provider version, release version, (job, receipt job) | None for no receipt, version class, batch class
CASES = [
    ("same", A, A, ("j1", "j1"), "consistent", "consistent"),
    ("revised", B, A, ("j1", "j1"), "same_day_revision", "consistent"),
    ("legacy", A, OLD, ("j1", "j1"), "incomparable", "consistent"),
    ("legacy_both", OLD, OLD, ("j1", "j1"), "incomparable", "consistent"),
    ("unknown_protocol", "dv9-xyz", "dv9-xyz", ("j1", "j1"), "incomparable", "consistent"),
    ("no_release_version", A, None, ("j1", "j1"), "missing", "consistent"),
    ("no_data_version", None, A, ("j1", "j1"), "missing", "consistent"),
    ("no_receipt", A, A, None, "consistent", "receipt_missing"),
    ("no_receipt_job", A, A, ("j1", None), "consistent", "unverified"),
    ("no_job", A, A, (None, "j1"), "consistent", "unverified"),
    ("other_job", A, A, ("j2", "j1"), "consistent", "other_run"),
]
IDS = [c[0] for c in CASES]
ISSUE = {"same_day_revision": "same_day_revision", "incomparable": "data_version_incomparable",
         "missing": "data_version_missing", "receipt_missing": "receipt_missing",
         "unverified": "batch_unverified", "other_run": "receipt_of_other_run"}


def record(env, rid, rel_v, day, published, *, job="j1", their="j1", at=None, receipt=True):
    rec = {"release_id": rid, "job_run_id": their, "published_at": published, "asof": day,
           "data_version": rel_v} if receipt else None
    ops_state.write(env["state"] / "ops/results/daily.json", {
        "job_run_id": job, "at": at or f"{DAY} 20:55:00", "core_ok": True, "release_id": rid,
        "receipt": rec, "failures": []})


def stage(env, monkeypatch, case, day=DAY):
    """Publish one release and one daily result carrying the case's identities."""
    _, data_v, rel_v, jobs, *_ = case
    cfg = env["cfg"]
    signals = Path(cfg["paths"]["signal_dir"])
    shutil.rmtree(signals / pub.RELEASES_DIR, ignore_errors=True)
    for name in (pub.CURRENT_FILE, *pub.MIRRORS.values()):
        (signals / name).unlink(missing_ok=True)
    idx = pd.MultiIndex.from_product([pd.to_datetime([day]), ["SH600000"]], names=["datetime", "instrument"])
    monkeypatch.setattr(pub, "data_version", lambda c: rel_v)
    monkeypatch.setattr(pub, "clock", lambda: f"{DAY} 20:50:00")
    rid = pub.publish_release(cfg, pd.DataFrame({"score": [1.0]}, index=idx),
                              {"fitted_state": {"mode": "pinned"}}, producer="test")["release_id"]
    monkeypatch.setattr(pub, "data_version", lambda c: data_v)
    upd = Path(cfg["paths"]["qlib_root"]) / ".qlib/update_state/data_update_status.json"
    upd.write_text(json.dumps({"status": "ok", "updated_at": f"{DAY}T20:40:00", "calendar_end": DAY,
                               "data_version": data_v or "-"}))
    record(env, rid, rel_v, day, f"{DAY} 20:50:00", job=jobs[0] if jobs else "j1",
           their=jobs[1] if jobs else None, receipt=bool(jobs))
    return rid


def fresh(env):
    return fr.check_freshness(env["cfg"], now=NOW, is_running=lambda: False)


def view(env):
    return ps.pipeline_status(env["cfg"], now=NOW, live_scopes=lambda: [])


def expect(identity, case):
    assert identity, "no shared classification"
    assert (identity["version"], identity["batch"]) == case[4:]
    assert identity["verified"] is (case[4:] == ("consistent", "consistent"))
    assert identity["checked_at"] == f"{DAY} 22:00:00" and identity["target_day"] == DAY
    assert identity["artifact_at"]
    assert set(identity["issues"]) == {ISSUE[k] for k in case[4:] if k in ISSUE}


# -- R3-09: one input changed at a time ----------------------------------------

PREV, NEXT = "2026-12-10", "2026-12-14"
CAL = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-11-02", "2027-01-29")]


def inputs():
    rec = {"release_id": "r1", "job_run_id": "j1", "asof": DAY, "data_version": A,
           "published_at": f"{DAY} 20:50:00"}
    return {"data_version": A, "data_day": DAY, "signal_version": A, "signal_day": DAY, "release_id": "r1",
            "artifact_at": f"{DAY} 20:50:00", "target_day": DAY, "now": NOW,
            "daily": {"job_run_id": "j1", "at": f"{DAY} 20:55:00", "core_ok": True, "release_id": "r1",
                      "publication": "published", "receipt": rec, "failures": []}}


def _set(**kw):
    def f(x):
        for k, v in kw.items():
            if k.startswith("r_"):
                x["daily"]["receipt"][k[2:]] = v
            elif k.startswith("d_"):
                x["daily"][k[2:]] = v
            else:
                x[k] = v
    return f


# name, change, dimension, reason, level, identity verified, usable
EVIDENCE = [
    ("all_match", _set(), "version", None, "ok", True, True),
    ("day_mismatch", _set(data_day=NEXT, target_day=NEXT, now=datetime(2026, 12, 14, 22)),
     "session", "signal_day_mismatch", "fail", False, False),
    ("receipt_day", _set(r_asof=PREV), "receipt", "receipt_asof_conflict", "fail", False, False),
    ("receipt_content", _set(r_data_version=B), "receipt", "receipt_data_conflict", "fail", False, False),
    ("target_open", _set(target_day=NEXT, now=datetime(2026, 12, 14, 22)),
     "target", "target_not_reached", "warn", True, False),
    ("no_time", _set(artifact_at=None), "artifact_time", "artifact_time_missing", "warn", False, False),
    ("receipt_release", _set(r_release_id="r0"), "receipt", "receipt_release_mismatch", "fail", False, False),
    ("receipt_no_day", _set(r_asof=None), "receipt", "receipt_incomplete", "warn", False, False),
    ("receipt_no_content", _set(r_data_version=None), "receipt", "receipt_incomplete", "warn", False, False),
    ("no_release", _set(release_id=None), "receipt", "release_missing", "warn", False, False),
    ("no_signal_day", _set(signal_day=None), "session", "signal_day_missing", "warn", False, False),
    ("no_data_day", _set(data_day=None), "session", "data_day_missing", "warn", False, False),
    ("no_target", _set(target_day=None), "target", "target_unknown", "warn", True, False),
    ("bad_time", _set(artifact_at="soon"), "artifact_time", "artifact_time_invalid", "warn", False, False),
    ("future_time", _set(artifact_at=f"{NEXT} 08:00:00"), "artifact_time", "artifact_time_future", "fail",
     False, False),
    ("early_time", _set(artifact_at=f"{PREV} 20:50:00"), "artifact_time", "artifact_before_session", "fail",
     False, False),
    ("receipt_time", _set(r_published_at=f"{DAY} 19:00:00"), "receipt", "receipt_time_conflict", "fail",
     False, False),
    ("job_failed", _set(d_core_ok=False), "job", "job_failed", "fail", True, False),
    ("job_unknown", _set(d_core_ok=None), "job", "job_outcome_unknown", "warn", True, False),
    ("job_other_release", _set(d_release_id="r0"), "job", "job_release_mismatch", "fail", True, False),
    ("no_report", _set(daily=None), "job", "job_report_missing", "warn", False, False),
    ("revised", _set(data_version=B), "version", "same_day_revision", "fail", False, False),
    ("legacy", _set(signal_version=OLD, r_data_version=OLD), "version", "data_version_incomparable", "warn",
     False, False),
    ("other_job", _set(r_job_run_id="j0"), "batch", "receipt_of_other_run", "warn", False, False),
]
EVIDENCE_IDS = [c[0] for c in EVIDENCE]

# name, receipt/daily change, dimension, reason, level, usable; staged through both consumers
STAGED = [
    ("all_match", {}, "version", None, "ok", True),
    ("receipt_day", {"r_asof": PREV}, "receipt", "receipt_asof_conflict", "fail", False),
    ("receipt_content", {"r_data_version": B}, "receipt", "receipt_data_conflict", "fail", False),
    ("receipt_release", {"r_release_id": "r0"}, "receipt", "receipt_release_mismatch", "fail", False),
    ("receipt_no_day", {"r_asof": None}, "receipt", "receipt_incomplete", "warn", False),
    ("receipt_time", {"r_published_at": f"{DAY} 19:00:00"}, "receipt", "receipt_time_conflict", "fail", False),
    ("job_failed", {"d_core_ok": False}, "job", "job_failed", "fail", False),
    ("job_other_release", {"d_release_id": "r0"}, "job", "job_release_mismatch", "fail", False),
    ("no_report", None, "job", "job_report_missing", "warn", False),
    ("day_mismatch", {"day": PREV}, "session", "signal_day_mismatch", "fail", False),
    ("target_open", {"now": datetime(2026, 12, 14, 22)}, "target", "target_not_reached", "warn", False),
]
STAGED_IDS = [c[0] for c in STAGED]


def stage_evidence(env, monkeypatch, case):
    change = dict(case[1] or {})
    day, now = change.pop("day", DAY), change.pop("now", NOW)
    stage(env, monkeypatch, CASES[0], day=day)
    f = env["state"] / "ops/results/daily.json"
    if case[1] is None:
        f.unlink()
    else:
        x = {"daily": ops_state.read(f)}
        _set(**change)(x)
        ops_state.write(f, x["daily"])
    return now


def expect_evidence(identity, dim, reason, level, usable):
    assert identity and "dimensions" in identity, "no per-dimension evidence"
    d = identity["dimensions"][dim]
    assert (d["reason"], d["level"]) == (reason, level), d
    assert d["source"] and d["status"]
    assert identity["ready"] is usable and identity["usage"]["formal"] is usable
    if reason:
        assert reason in d["reasons"] and reason in identity["usage"]["blocked_by"]
