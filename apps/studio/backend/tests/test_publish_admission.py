"""R3-03: every formal publish must carry a verifiable admission proof for its own batch."""
import hashlib
import json
import pickle

import numpy as np
import pandas as pd
import pytest

from app.services.production import admission, evolve, online
from app.services.production import candidates as cand
from app.services.production import publication as pub
from app.services.production.universe import ExecutionScope
from test_data_audit import _edit, _wide

LABEL = {"expression": "Ref($close, -5) / Ref($close, -1) - 1", "name": "RET5"}


class Env:
    def __init__(self, tmp, mp):
        self.tmp, self.mp = tmp, mp
        self.root, self.state, self.sd = tmp / "p", tmp / "prod" / "state", tmp / "prod" / "signals"
        self.state.mkdir(parents=True)
        (self.sd / "models").mkdir(parents=True)
        (self.sd / "models" / "m.pkl").write_bytes(b"live")
        self.days, self.codes, contract = _wide(self.root, n=20)
        self.cal = tmp / "cal.txt"
        self.later = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(self.days[-1], periods=4)][1:]
        self.cal.write_text("\n".join([*self.days, *self.later, "2099-01-01"]))
        (tmp / "c.json").write_text(json.dumps(contract))
        self.cfg = {"paths": {"provider_uri": str(self.root), "state_dir": str(self.state),
                              "signal_dir": str(self.sd)},
                    "label": LABEL,
                    "market": {"instruments": "csi300", "execution_instruments": "csi800",
                               "benchmark": "SH000300"},
                    "data": {"contract": str(tmp / "c.json"), "admission_days": 1,
                             "exchange_calendar": str(self.cal), "require_admission": True}}
        self.now = f"{self.days[-1]} 20:00:00"
        self.held = []
        mp.setattr(pub, "clock", lambda: self.now)
        mp.setattr(admission, "holdings", lambda: self.held)
        mp.setenv("QLIB_JOB_RUN_ID", "run-1")
        self.swaps = []

    def pred(self, days=None, seed=0):
        idx = pd.MultiIndex.from_product([pd.to_datetime(days or self.days), self.codes],
                                         names=["datetime", "instrument"])
        return pd.DataFrame({"score": np.random.default_rng(seed).normal(size=len(idx))}, index=idx)

    def admit(self):
        from datetime import datetime

        return admission.summary(admission.admit(self.cfg, now=datetime.fromisoformat(self.now), held=self.held))

    def meta(self, **kw):
        return {"label": LABEL, "expected_session": self.days[-1], "input_data_version": pub.data_version(self.cfg),
                "execution_scope": ExecutionScope.from_cfg(self.cfg).describe(), "data_admission": self.admit(),
                "ensemble_weights": {"m": 1.0}, **kw}

    def publish(self, meta, producer="online_update", pred=None, **kw):
        kw.setdefault("pre_commit", lambda: self.swaps.append(1))
        return pub.publish_release(self.cfg, self.pred() if pred is None else pred, meta, producer=producer, **kw)

    def live(self):
        return {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in self.sd.parent.rglob("*")
                if p.is_file() and "state" not in p.parts and "candidates" not in p.parts and p.name != pub.LOCK_FILE}

    def refused(self, meta, match="admission", **kw):
        before, n = self.live(), len(self.swaps)
        with pytest.raises(pub.PublishError, match=match):
            self.publish(meta, **kw)
        assert self.live() == before and len(self.swaps) == n


@pytest.fixture()
def env(tmp_path, monkeypatch):
    return Env(tmp_path, monkeypatch)


def test_direct_publish_without_admission_is_refused(env):
    meta = env.meta()
    meta.pop("data_admission")
    env.refused(meta)
    assert pub.current_release_id(env.cfg) is None


@pytest.mark.parametrize("producer", ["online_update", "restore_champion", "legacy_import", "whatever",
                                      "approve_retrain"])
def test_producer_name_cannot_bypass(env, producer):
    env.publish(env.meta())
    meta = env.meta()
    meta.pop("data_admission")
    env.refused(meta, producer=producer)


def test_same_batch_proof_publishes_and_is_recorded(env):
    env.publish(env.meta())
    meta = env.meta()
    out = env.publish(meta)
    rel = pub.open_current(env.cfg)
    adm = rel.meta["data_admission"]
    assert adm["status"] == "ok" and adm["job_run_id"] == "run-1" and adm["proof_id"] == meta["data_admission"]["proof_id"]
    assert adm["static_digest"] and adm["rules_digest"] and adm["holdings_check"] == "verified"
    assert adm["cache"]["hit"] is True and adm["purpose"] == "daily" and adm["forward_eligible"] is True
    assert rel.manifest["admission"]["proof_id"] == adm["proof_id"]
    assert out["receipt"]["admission_proof"] == adm["proof_id"]
    row = pub.official_days(env.cfg, rel, [env.days[-1]])[env.days[-1]]
    assert row["data_quality"] == "ok"


@pytest.mark.parametrize("bad", [None, {}, [], "ok", {"status": "ok"}, {"status": "unknown"}])
def test_empty_or_forged_proof_is_refused(env, bad):
    env.refused(env.meta(data_admission=bad))


@pytest.mark.parametrize("field", ["status", "blocked", "degraded", "data_version", "contract_digest",
                                   "calendar_end", "target", "checked_at", "scope_id", "proof_id", "protocol",
                                   "static_digest", "rules_digest", "membership_digest", "job_run_id",
                                   "holdings_check", "proof_sha256"])
def test_incomplete_proof_is_refused(env, field):
    meta = env.meta()
    meta["data_admission"].pop(field)
    env.refused(meta)


@pytest.mark.parametrize("field,value", [("status", "unknown"), ("status", "blocked"), ("blocked", ["x"]),
                                         ("calendar_end", "2026-11-02"), ("scope_id", "other"),
                                         ("proof_id", "../x"), ("proof_id", "0" * 32),
                                         ("contract_digest", "other"), ("holdings_check", "unverified")])
def test_altered_proof_is_refused(env, field, value):
    meta = env.meta()
    meta["data_admission"][field] = value
    env.refused(meta)


def test_forged_success_over_blocked_audit_is_refused(env):
    env.cfg["market"]["benchmark"] = "SH000905"
    meta = env.meta()
    assert meta["data_admission"]["status"] == "blocked"
    env.refused(meta)
    meta["data_admission"].update(status="ok", blocked=[])
    env.refused(meta)


def test_damaged_stored_proof_is_refused(env):
    meta = env.meta()
    f = admission.proof_path(env.cfg, meta["data_admission"]["proof_id"])
    raw = f.read_text()
    f.write_text(raw.replace("run-1", "run-2"))
    env.refused(meta)
    f.unlink()
    env.refused(meta)


@pytest.mark.parametrize("change", [{"input_data_version": None}, {"expected_session": None},
                                    {"execution_scope": None},
                                    {"execution_scope": {"pool": "csi300", "scope_id": "x"}}])
def test_prediction_identity_must_match(env, change):
    env.refused(env.meta(**change))


def test_prediction_for_another_session_is_refused(env):
    env.refused(env.meta(expected_session=env.days[-2]), pred=env.pred(env.days[:-1]))


def test_proof_from_another_batch_or_used_twice_is_refused(env, monkeypatch):
    meta = env.meta()
    monkeypatch.setenv("QLIB_JOB_RUN_ID", "run-2")
    env.refused(meta, "other_batch")
    monkeypatch.setenv("QLIB_JOB_RUN_ID", "run-1")
    env.publish(meta)
    env.refused(meta, "proof_reused")


def test_expired_proof_is_refused(env):
    env.now = f"{env.days[-1]} 16:10:00"
    meta = env.meta()
    env.now = f"{env.later[0]} 08:00:00"
    env.refused(meta, "expired")
    env.now = f"{env.later[0]} 15:00:00"
    env.held = []
    meta = env.meta()
    env.now = f"{env.later[0]} 16:30:00"
    env.refused(meta, "target_moved")


def test_data_switch_after_precheck_is_refused(env, monkeypatch):
    env.publish(env.meta())
    meta = env.meta()
    real = pub.recover_receipts

    def switch(cfg):
        _edit(env.root, env.codes[0], "volume", lambda x: x.__setitem__(0, x[0] + 1))
        return real(cfg)

    monkeypatch.setattr(pub, "recover_receipts", switch)
    env.refused(meta, "provider")


def test_holdings_or_contract_change_after_precheck_is_refused(env):
    meta = env.meta()
    env.held = [env.codes[0]]
    env.refused(meta, "identity")
    env.held = []
    env.cfg["data"]["admission_days"] = 2
    env.refused(meta, "identity")


def test_unknown_producer_and_unbacked_approval_are_refused(env):
    env.refused(env.meta(), "purpose", producer="whatever")
    env.refused(env.meta(), "purpose", producer="restore_champion")
    env.refused(env.meta(gate_report={"candidate_id": "nope", "version": "v"}), "approval", producer="approve_x")
    env.refused(env.meta(republished_from="x"), "restore")


def test_degraded_reasons_follow_the_registry(env, monkeypatch):
    env.held = None
    env.refused(env.meta(), "degraded_not_accepted:holdings_unverified")
    env.held = ["SH609999"]
    out = env.publish(env.meta())
    adm = out["data_admission"]
    assert adm["status"] == "degraded" and adm["accepted_degraded"] == ["holdings_without_close"]
    env.now = f"{env.later[0]} 20:00:00"
    out = env.publish(env.meta())
    assert out["data_admission"]["forward_eligible"] is False
    env.now = f"{env.later[2]} 20:00:00"
    env.refused(env.meta(), "degraded_not_accepted:lag_session")


def test_ineligible_release_cannot_pair(tmp_path, monkeypatch):
    from test_candidate_lifecycle import ALL, World

    w = World(tmp_path, monkeypatch)
    cid = w.stage()
    cand.submit(w.cfg, cid)
    w.run(2)
    c, rel = cand.open_candidate(w.cfg, cid), pub.open_current(w.cfg)
    pair = lambda: next(x for x in cand.pair_days(w.cfg, c, pub.open_current(w.cfg), rel.load())  # noqa: E731
                        if x["session"] == ALL[61])
    assert pair()["paired"]
    (rel.path / pub.MANIFEST).write_text(json.dumps({**rel.manifest, "admission": {"forward_eligible": False}}))
    assert pair()["reasons"] == ["official:admission_ineligible"]


def _online(env, monkeypatch):
    import qlib

    monkeypatch.setattr(qlib, "init", lambda **k: None)
    monkeypatch.setattr(online, "calendar_end", lambda p: env.days[-1])
    monkeypatch.setattr(online, "_predict_live_members",
                        lambda *a: ({"m": env.pred()}, {"mode": "legacy_unpinned"}, None, {}))
    monkeypatch.setattr(online, "_drift", lambda *a: {})


def test_daily_update_path(env, monkeypatch):
    _online(env, monkeypatch)
    out = online.run_online_step(env.cfg)
    assert out["ok"], out
    assert pub.open_current(env.cfg).meta["data_admission"]["proof_id"]
    # A damaged cache is audited again and still yields a fresh proof.
    (env.state / "data_admission.json").write_text("{")
    out = online.run_online_step(env.cfg)
    assert out["ok"] and out["data_admission"]["cache"] == {"hit": False, "rejected": "unreadable"}
    before = env.live()
    monkeypatch.setattr(admission, "summary", lambda rep: {"status": "ok"})
    out = online.run_online_step(env.cfg)
    assert not out["ok"] and out["status"] == "data_blocked" and "admission" in out["error"]
    assert env.live() == before


def test_unaccepted_degradation_stops_daily_update_early(env, monkeypatch):
    _online(env, monkeypatch)
    env.held = None
    monkeypatch.setattr(online, "_predict_live_members", lambda *a: pytest.fail("predicted"))
    out = online.run_online_step(env.cfg)
    assert out["status"] == "data_blocked" and "holdings_unverified" in out["error"]


def test_controlled_restore_keeps_original_time_and_quality(env):
    first = env.publish(env.meta())
    evolve.snapshot_champion(env.cfg)
    (env.sd / "models" / "m.pkl").write_bytes(b"newer")
    env.now = f"{env.days[-1]} 21:00:00"
    env.publish(env.meta())
    env.now = f"{env.days[-1]} 22:00:00"
    before = env.live()
    with pytest.raises(pub.PublishError, match="operator"):
        pub.republish(env.cfg, first["release_id"], producer="restore_champion")
    with pytest.raises(pub.PublishError, match="models"):
        pub.republish(env.cfg, first["release_id"], producer="restore_champion", operator="ops")
    assert env.live() == before
    out = evolve.restore_champion(env.cfg, operator="ops")
    rel = pub.open_current(env.cfg)
    assert out["ok"] and (env.sd / "models" / "m.pkl").read_bytes() == b"live"
    r = rel.meta["restored"]
    assert r["from"] == first["release_id"] and r["operator"] == "ops"
    assert r["published_at"] == first["published_at"] and r["data_quality"] == "ok"
    assert rel.meta["generated_at"] == first["generated_at"] and "data_admission" not in rel.meta
    assert rel.manifest["admission"] == {"purpose": "restore", "forward_eligible": False,
                                         "restored_from": first["release_id"]}


def test_restore_cannot_add_fresh_days_or_override_identity(env):
    first = env.publish(env.meta())
    with pytest.raises(pub.PublishError, match="restore"):
        pub.republish(env.cfg, first["release_id"], producer="restore_champion", operator="ops",
                      extra={"data_admission": {"status": "ok"}})
    with pytest.raises(pub.PublishError, match="purpose"):
        pub.republish(env.cfg, first["release_id"], producer="online_update", operator="ops")


def test_legacy_import_is_marked_and_failed_admission_keeps_reads(env):
    (env.sd / "pred_latest.pkl").write_bytes(pickle.dumps(env.pred(env.days[:-1])))
    (env.sd / "pred_latest.meta.json").write_text(json.dumps({"published_at": "2026-01-01 20:00:00"}))
    env.refused(env.meta(data_admission=None))
    assert pub.current_release_id(env.cfg) is None
    rid = pub.ensure_bootstrapped(env.cfg)
    rel = pub.open_current(env.cfg)
    assert rel.manifest["admission"]["purpose"] == "legacy_import"
    assert rel.manifest["admission"]["source_sha256"] and rel.meta["legacy_published_at"] == "2026-01-01 20:00:00"
    env.refused(env.meta(data_admission={}))
    assert pub.publication_status(env.cfg)["release_id"] == rid and len(pub.open_current(env.cfg).load())


# ---- approval path ----

def _approval_world(w, monkeypatch):
    from test_candidate_lifecycle import ALL

    (w.tmp / "c.json").write_text("{}")
    w.cfg["data"] = {"require_admission": True, "contract": str(w.tmp / "c.json")}
    monkeypatch.setattr(admission, "load_contract", lambda p: {"digest": "c1"})
    monkeypatch.setattr(admission, "holdings", lambda: [])
    monkeypatch.setattr(admission, "contract_audit", lambda *a, **k: {
        "status": "ok", "blocked": [], "degraded": [], "sessions": [{"session": ALL[w.n - 1]}],
        "contract_digest": "c1", "calendar_end": ALL[w.n - 1], "rules": {"core_fields": ["close"]}})


def test_approval_and_rollback_under_required_admission(tmp_path, monkeypatch):
    import evidence_double
    from test_candidate_lifecycle import World

    w = World(tmp_path, monkeypatch)
    cid = w.stage()
    cand.submit(w.cfg, cid)
    assert w.run(20)["status"] == "awaiting_approval"
    _approval_world(w, monkeypatch)
    before = pub.current_release_id(w.cfg)
    snap = evolve._champion_dir(w.cfg)
    with monkeypatch.context() as m:
        m.setattr(admission, "summary", lambda rep: {"status": "ok"})
        with pytest.raises(pub.PublishError, match="admission"):
            evidence_double.approve(w.cfg, cid, approver="owner")
    assert pub.current_release_id(w.cfg) == before and not (snap / "snapshot_meta.json").exists()
    assert (w.signals / "models" / "m.pkl").read_bytes() == b"live"
    st = cand.open_candidate(w.cfg, cid)["state"]
    assert st["status"] == "awaiting_approval" and not st.get("approval_intent")

    with monkeypatch.context() as m:
        real = cand.publish_release
        m.setattr(cand, "publish_release", lambda cfg, p, meta, **k: real(
            cfg, p, {**meta, "data_admission": {}}, **k))
        with pytest.raises(pub.PublishError, match="admission"):
            evidence_double.approve(w.cfg, cid, approver="owner")
    assert pub.current_release_id(w.cfg) == before
    assert not cand.open_candidate(w.cfg, cid)["state"].get("approval_intent")

    res = evidence_double.approve(w.cfg, cid, approver="owner")
    rel = pub.open_current(w.cfg)
    assert rel.manifest["admission"]["purpose"] == "approval"
    cand.rollback(w.cfg, cid, by="owner")
    back = pub.open_current(w.cfg)
    assert back.meta["restored"]["from"] == res["previous_release"] and back.meta["restored"]["operator"] == "owner"


def test_live_signal_directory_cannot_opt_out(tmp_path, monkeypatch):
    from app.core import config

    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    cfg = {"paths": {"signal_dir": str(tmp_path / "storage/production/signals")},
           "data": {"require_admission": False}}
    assert admission.required(cfg)
    assert not admission.required({"paths": {"signal_dir": str(tmp_path / "other")}})
