"""R3-10: a process killed mid-step and restarted repeats nothing and leaves nothing half done."""
import json
import os

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.services import rebalance_service as rs
from app.services.production import candidates as cand
from app.services.production import jobs, online
from app.services.production import publication as pub
from test_candidate_lifecycle import _accepted, w  # noqa: F401
from test_data_audit import _edit
from test_experiments import _child, _open, _select, world  # noqa: F401
from test_experiments import lab as _lab  # noqa: F401
from test_forward_revision import _approve, _champion, _releases, _state, _version, rw  # noqa: F401
from test_publish_admission import _online, env  # noqa: F401
from test_rebalance_cash_conservation import ledger  # noqa: F401
from test_scheduled_booking import d  # noqa: F401
from test_validation_usage import lab, other, refused, usage  # noqa: F401


def _die(*a, **k):
    os._exit(9)


def _killed(fn):
    p = _child(fn)
    p.join(60)
    assert p.exitcode == 9


def _receipts(cfg):
    return [json.loads(x)["release_id"] for x in (pub.releases_root(cfg) / pub.RECEIPTS).read_text().splitlines()]


def _daily(cfg):
    with jobs.batch(cfg):
        out = online.run_online_step(cfg)
        return out, jobs.report_result(cfg, "daily", {"online": out}, daily=True)


@pytest.fixture()
def daily(env, monkeypatch):  # noqa: F811
    from app.services.production import admission

    _online(env, monkeypatch)
    real = admission.target_session
    monkeypatch.setattr(admission, "target_session", lambda cfg, now=None, **k: real(cfg, now or admission._now(), **k))
    monkeypatch.setenv("QLIB_JOB_RUN_ID", "run-0")
    assert _daily(env.cfg)[1] == 0
    monkeypatch.setenv("QLIB_JOB_RUN_ID", "run-1")
    return env


def _crash_daily(cfg, monkeypatch, point):
    with monkeypatch.context() as m:
        m.setattr(pub, point, _die)
        _killed(lambda: _daily(cfg))


# ---- publication ----

@pytest.mark.parametrize("point", ["refresh_mirrors", "_append_receipt"])
def test_retry_after_committed_switch_reuses_the_release(daily, monkeypatch, point):
    n = len(_receipts(daily.cfg))
    _crash_daily(daily.cfg, monkeypatch, point)
    rid = pub.current_release_id(daily.cfg)
    assert len(_receipts(daily.cfg)) == n
    monkeypatch.setattr(online, "_predict_live_members", lambda *a: pytest.fail("predicted again"))
    out, code = _daily(daily.cfg)
    assert code == 0 and out["release_id"] == rid and out["resumed"] is True
    assert out["receipt"]["release_id"] == rid and out["receipt"]["job_run_id"] == "run-1"
    assert pub.current_release_id(daily.cfg) == rid and _receipts(daily.cfg)[n:] == [rid]
    assert pub.mirrors_in_sync(daily.cfg)[0]
    assert jobs.batch_receipt(daily.cfg, "run-1")["core_ok"]


def test_retry_after_crash_before_switch_publishes_once(daily, monkeypatch):
    before, n = pub.current_release_id(daily.cfg), len(_receipts(daily.cfg))
    _crash_daily(daily.cfg, monkeypatch, "_set_current")
    assert pub.current_release_id(daily.cfg) == before and len(_receipts(daily.cfg)) == n
    out, code = _daily(daily.cfg)
    assert code == 0 and not out.get("resumed") and out["parent_release_id"] == before
    assert _receipts(daily.cfg)[n:] == [out["release_id"]]


def test_new_batch_and_revised_data_publish_normally(daily, monkeypatch):
    first, _ = _daily(daily.cfg)
    _edit(daily.root, daily.codes[0], "volume", lambda x: x.__setitem__(0, x[0] + 1))
    second, code = _daily(daily.cfg)
    assert code == 0 and second["parent_release_id"] == first["release_id"] and not second.get("resumed")
    monkeypatch.setenv("QLIB_JOB_RUN_ID", "run-2")
    third, code = _daily(daily.cfg)
    assert code == 0 and third["parent_release_id"] == second["release_id"] and not third.get("resumed")


def test_resume_still_requires_admission_and_intact_release(daily):
    first, _ = _daily(daily.cfg)
    daily.held = None
    out, code = _daily(daily.cfg)
    assert code == jobs.CORE_FAIL_EXIT and "holdings_unverified" in out["error"]
    daily.held = []
    (pub.open_current(daily.cfg).path / pub.OFFICIAL).write_bytes(b"damaged")
    out, code = _daily(daily.cfg)
    assert code == jobs.CORE_FAIL_EXIT and not out["ok"]
    assert pub.current_release_id(daily.cfg) == first["release_id"]


# ---- approval ----

@pytest.mark.parametrize("point", ["publish_release", "_set_current"])
@pytest.mark.parametrize("restart", ["advance", "daily"])
def test_approval_killed_before_switch_is_undone(rw, monkeypatch, point, restart):  # noqa: F811
    cid, _ = _accepted(rw)
    before, ver = _champion(rw), _version(rw, cid)
    with monkeypatch.context() as m:
        m.setattr(cand if point == "publish_release" else pub, point, _die)
        _killed(lambda: _approve(rw, cid))
    assert _state(rw, cid)["approval_intent"]
    if restart == "advance":
        assert cand.advance(rw.cfg)["status"] == "awaiting_approval"
    else:
        monkeypatch.setattr(online, "update_online_pred", lambda cfg: {"seen": _champion(rw)})
        assert online.run_online_step(rw.cfg)["seen"] == before
    st = _state(rw, cid)
    assert _champion(rw) == before and not st.get("approval_intent")
    assert st["status"] == "awaiting_approval" and st["abandoned_approvals"][-1]["acceptance_version"] == ver
    assert not list(rw.signals.glob(".models.*")) and _releases(rw) == []
    assert _approve(rw, cid, ver)["ok"] and len(_releases(rw)) == 1


def test_approval_killed_after_switch_is_finished_once(rw, monkeypatch):  # noqa: F811
    cid, _ = _accepted(rw)
    with monkeypatch.context() as m:
        m.setattr(cand, "_finish_approval", _die)
        _killed(lambda: _approve(rw, cid))
    rid = pub.current_release_id(rw.cfg)
    monkeypatch.setattr(online, "update_online_pred", lambda cfg: {"status_seen": _state(rw, cid)["status"]})
    assert online.run_online_step(rw.cfg)["status_seen"] == "activated"
    assert cand.advance(rw.cfg)["reason"] == "no_active_candidate"
    assert _state(rw, cid)["release_id"] == rid and len(_releases(rw)) == 1
    assert not list(rw.signals.glob(".models.*"))


def test_unprovable_model_swap_blocks_daily_update(rw, monkeypatch):  # noqa: F811
    cid, _ = _accepted(rw)
    with monkeypatch.context() as m:
        m.setattr(pub, "_set_current", _die)
        _killed(lambda: _approve(rw, cid))
    old = next(rw.signals.glob(".models.old-*"))
    (old / "m.pkl").write_bytes(b"unknown")
    monkeypatch.setattr(online, "update_online_pred", lambda cfg: pytest.fail("predicted"))
    out = online.run_online_step(rw.cfg)
    assert not out["ok"] and "approval_recovery" in out["error"]
    assert _state(rw, cid)["approval_intent"] and old.exists()


def test_running_approval_is_left_alone(rw, monkeypatch):  # noqa: F811
    cid, _ = _accepted(rw)
    real, seen = cand.publish_release, []

    def during(cfg, *a, **k):
        assert cand.recover_approval(cfg) is None
        seen.append(_state(rw, cid)["approval_intent"])
        monkeypatch.setattr(online, "update_online_pred", lambda c: {})
        seen.append(online.run_online_step(cfg))
        return real(cfg, *a, **k)

    monkeypatch.setattr(cand, "publish_release", during)
    assert _approve(rw, cid)["ok"]
    assert seen[0] and not seen[1]["ok"] and "approval" in seen[1]["error"]


def test_daily_update_without_pending_approval_is_untouched(w, monkeypatch):  # noqa: F811
    monkeypatch.setattr(online, "update_online_pred", lambda cfg: {"release_id": "x"})
    assert online.run_online_step(w.cfg)["ok"]
    _accepted(w)
    assert online.run_online_step(w.cfg)["ok"]


def test_rollback_killed_before_switch_keeps_promoted_models(rw, monkeypatch):  # noqa: F811
    cid, _ = _accepted(rw)
    _approve(rw, cid)
    before = _champion(rw)
    with monkeypatch.context() as m:
        m.setattr(pub, "_set_current", _die)
        _killed(lambda: cand.rollback(rw.cfg, cid, by="owner"))
    assert _champion(rw) != before
    monkeypatch.setattr(online, "update_online_pred", lambda cfg: {"seen": _champion(rw)})
    assert online.run_online_step(rw.cfg)["seen"] == before
    assert cand.rollback(rw.cfg, cid, by="owner")["ok"] and _champion(rw)[1] == b"live"


# ---- booking and validation ----

def test_booking_killed_mid_transaction_books_once_after_restart(d, monkeypatch):  # noqa: F811
    d.review()
    before, real = d.ledger(), rs._decision

    def book():
        eng = create_engine(d.make.kw["bind"].url, connect_args={"check_same_thread": False})
        with sessionmaker(autocommit=False, autoflush=False, bind=eng)() as s:
            rs.execute_rebalance_orders(s, d.orders, idempotency_key="killed-key", **d.binding)

    with monkeypatch.context() as m:
        m.setattr(rs, "_decision", lambda *a, **k: (real(*a, **k), os._exit(9)))
        _killed(book)
    assert d.ledger() == before
    _killed(lambda: (book(), os._exit(9)))
    again = d.post(key="killed-key").json()
    assert again["duplicate"] and again["executed_count"] == 0
    assert len(d.ledger()[2]) == 2
    with d.make() as s:
        assert rs.reconcile_ledger(s)["ok"]


def test_validation_killed_after_claim_stays_used(lab, tmp_path, monkeypatch):  # noqa: F811
    from app.services.production import experiments as ex

    _select(lab)
    with monkeypatch.context() as m:
        m.setattr(ex, "compare", _die)
        _killed(lambda: _open(lab))
    refused(lab, lambda: _open(lab), "already used")
    refused(lab, other(lab, tmp_path))
    assert len([u for u in usage(lab) if u["kind"] == "independent"]) == 1
