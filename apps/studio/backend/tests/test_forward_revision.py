"""R3-01: a revision of forward settlement voids the approval that was given for the old evidence."""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.services.production import candidates as cand
from app.services.production import evaluate
from app.services.production import publication as pub
from test_candidate_lifecycle import ALL, INSTS, _accepted, _long_essence, _real, w  # noqa: F401

FWD = slice(pd.Timestamp(ALL[60]), pd.Timestamp(ALL[74]))


@pytest.fixture()
def rw(w, monkeypatch):  # noqa: F811
    return _real(w, monkeypatch)


def _state(w, cid):
    return cand.open_candidate(w.cfg, cid)["state"]


def _version(w, cid):
    return _state(w, cid)["acceptance_version"]


def _approve(w, cid, version=None):
    return cand.approve(w.cfg, cid, approver="owner", acceptance=version or _version(w, cid))


def _report(w, cid):
    return json.loads((cand.candidate_dir(w.cfg, cid) / "acceptance.json").read_text())


def _champion(w):
    return pub.current_release_id(w.cfg), (w.signals / "models" / "m.pkl").read_bytes()


def _refused(w, cid, match, version=None):
    before = _champion(w)
    with pytest.raises(pub.PublishError, match=match):
        _approve(w, cid, version)
    assert _champion(w) == before
    assert not (w.signals.parent / "state" / "last_promotion.json").exists()


def _prices(w, code=INSTS[0]):
    feat = Path(w.cfg["paths"]["provider_uri"]) / "features" / code.lower()
    feat.mkdir(parents=True, exist_ok=True)
    px = np.concatenate([[0.0], 10 + np.arange(len(ALL)) * 0.1]).astype("<f4")
    f = feat / "close.day.bin"
    f.write_bytes(px.tobytes())
    return f, px


def _releases(w):
    return [json.loads(x) for x in (pub.releases_root(w.cfg) / pub.RECEIPTS).read_text().splitlines()
            if '"approve_' in x]


def test_reversed_labels_void_the_old_approval(rw):
    cid, before = _accepted(rw)
    old = _version(rw, cid)
    rw.labels.loc[FWD] *= -1
    rw.label_calls.clear()
    _refused(rw, cid, "evidence_revised")
    assert rw.label_calls and all(s == ALL[60] for s, _ in rw.label_calls)
    assert _state(rw, cid)["status"] == "rejected"
    after = _report(rw, cid)
    assert after["verdict"] == "rejected" and _long_essence(after) == _long_essence(before)
    rev = after["forward_revision"]
    assert rev["kind"] == "in_window_revision" and rev["changed"] == ["labels"]
    assert rev["sessions"] == ALL[60:75] and rev["instruments"] == INSTS
    assert rev["verdict"] == {"before": "awaiting_approval", "after": "rejected"}
    ic = rev["metrics"]["candidate.ic_mean"]
    assert ic["before"] > 0 > ic["after"] and ic["delta"] == pytest.approx(ic["after"] - ic["before"])
    kept = cand.candidate_dir(rw.cfg, cid) / "acceptance" / f"{old}.json"
    assert json.loads(kept.read_text()) == before
    _refused(rw, cid, "rejected", old)


def test_small_revision_that_still_passes_needs_new_confirmation(rw):
    cid, before = _accepted(rw)
    old = _version(rw, cid)
    rw.labels[(pd.Timestamp(ALL[62]), INSTS[3])] += 0.01
    _refused(rw, cid, "evidence_revised", old)
    new = _version(rw, cid)
    after = _report(rw, cid)
    assert new != old and _state(rw, cid)["status"] == "awaiting_approval"
    assert after["supersedes"] == old
    assert after["forward_revision"]["sessions"] == [ALL[62]]
    assert after["forward_revision"]["instruments"] == [INSTS[3]]
    _refused(rw, cid, "acceptance_version_mismatch", old)
    res = _approve(rw, cid, new)
    meta = pub.open_current(rw.cfg).meta
    assert meta["gate_report"]["version"] == new
    assert [r["acceptance_version"] for r in _releases(rw)] == [new]
    st = _state(rw, cid)
    assert st["approval_intent"]["acceptance_version"] == new and st["release_id"] == res["release_id"]
    last = json.loads((rw.signals.parent / "state" / "last_promotion.json").read_text())
    assert last["acceptance_version"] == new
    with pytest.raises(pub.PublishError, match="activated"):
        _approve(rw, cid, new)
    assert len(_releases(rw)) == 1


def test_approval_requires_the_confirmed_version(rw):
    cid, _ = _accepted(rw)
    with pytest.raises(pub.PublishError, match="acceptance_version_required"):
        cand.approve(rw.cfg, cid, approver="owner")
    assert _state(rw, cid)["status"] == "awaiting_approval"


def test_forward_evidence_is_sealed(rw):
    gap = (pd.Timestamp(ALL[61]), INSTS[0])
    rw.labels[gap] = np.nan
    cid, rep = _accepted(rw)
    c = cand.open_candidate(rw.cfg, cid)
    ref = rep["forward_evidence"]
    body = pickle.loads((c["path"] / "forward_evidence" / ref["file"]).read_bytes())
    assert body["sessions"] == ALL[60:75] and body["membership"][ALL[60]] == INSTS
    assert body["price_dates"][ALL[60]] == {"entry": ALL[61], "exit": ALL[65]}
    assert body["missing"] == {ALL[61]: [INSTS[0]]}
    assert body["first_available"][ALL[60]]["at"] == f"{ALL[79]} 21:00:00"
    assert body["pairs"][0]["shadow"]["available_at"] and body["pairs"][0]["official"]["published_at"]
    assert len(body["base"]) == len(body["candidate"]) == 180
    assert body["settlement"]["digest"] == rep["forward"]["label_digest"]
    assert body["settlement"]["version"] == evaluate.SETTLEMENT_VERSION
    assert rep["weekly"]["inputs"] and ref["weekly_inputs"] == rep["weekly"]["inputs"]["digest"]


def test_filled_gap_and_new_gap_are_revisions(rw):
    gap = (pd.Timestamp(ALL[61]), INSTS[0])
    kept = rw.labels[gap]
    rw.labels[gap] = np.nan
    cid, _ = _accepted(rw)
    rw.labels[gap] = kept
    _refused(rw, cid, "evidence_revised")
    rev = _report(rw, cid)["forward_revision"]
    assert rev["sample"] == {"settled_before": 179, "settled_after": 180, "gained": 1, "lost": 0}
    rw.labels[(pd.Timestamp(ALL[63]), INSTS[1])] = np.nan
    _refused(rw, cid, "evidence_revised")
    assert _report(rw, cid)["forward_revision"]["sample"]["lost"] == 1


def test_price_revision_inside_and_outside_the_window(rw):
    f, px = _prices(rw)
    cid, _ = _accepted(rw)
    old = _version(rw, cid)
    px[1 + 10] = 50.0  # before the window
    f.write_bytes(px.tobytes())
    c = cand.open_candidate(rw.cfg, cid)
    assert cand.forward_check(rw.cfg, c, _report(rw, cid))["kind"] == "outside_window_change"
    px[1 + 70] = 50.0
    f.write_bytes(px.tobytes())
    _refused(rw, cid, "evidence_revised", old)
    rev = _report(rw, cid)["forward_revision"]
    assert rev["changed"] == ["prices"] and rev["price_sessions"] == [ALL[70]] and rev["instruments"] == [INSTS[0]]


def test_membership_replacement_is_a_revision(rw):
    cid, _ = _accepted(rw)
    p = Path(rw.cfg["paths"]["provider_uri"]) / "instruments" / "csi800.txt"
    rows = [f"{i}\t{ALL[0]}\t{ALL[-1]}" for i in INSTS[1:]] + [f"{INSTS[0]}\t{ALL[0]}\t{ALL[59]}",
                                                             f"SH600100\t{ALL[60]}\t{ALL[-1]}"]
    p.write_text("\n".join(rows) + "\n")
    _refused(rw, cid, "evidence_revised")
    rev = _report(rw, cid)["forward_revision"]
    assert "membership" in rev["changed"] and {INSTS[0], "SH600100"} <= set(rev["instruments"])
    assert rev["sample"]["lost"] == 15


def test_appended_sessions_keep_the_approval_valid(rw):
    cid, rep = _accepted(rw)
    old = _version(rw, cid)
    rw.day(2)
    chk = cand.forward_check(rw.cfg, cand.open_candidate(rw.cfg, cid), rep)
    assert chk["kind"] == "appended_only" and chk["changed"] == []
    assert _approve(rw, cid, old)["ok"] and len(_releases(rw)) == 1


@pytest.mark.parametrize("fault", ["raise", "empty", "weekly"])
def test_unverifiable_inputs_block_without_destroying_evidence(rw, monkeypatch, fault):
    cid, _ = _accepted(rw)
    old = _version(rw, cid)
    with monkeypatch.context() as m:
        if fault == "raise":
            m.setattr(evaluate, "_label_frame", lambda *a: (_ for _ in ()).throw(OSError("down")))
        elif fault == "empty":
            m.setattr(evaluate, "_label_frame", lambda *a: pd.Series(dtype=float))
        else:
            m.setattr(cand, "weekly_inputs_now", lambda *a, **k: (_ for _ in ()).throw(OSError("down")))
        _refused(rw, cid, "evidence_unverifiable", old)
    st = _state(rw, cid)
    assert st["status"] == "awaiting_approval" and st["last_check"]["kind"] == "unverifiable"
    assert _approve(rw, cid, old)["ok"]


@pytest.mark.parametrize("part", ["quotes", "costs", "market", "industry"])
def test_weekly_input_revision_voids_approval(rw, part):
    cid, _ = _accepted(rw)
    rw.weekly_inputs[part] = "revised"
    _refused(rw, cid, f"evidence_revised.*weekly.{part}")
    assert _report(rw, cid)["forward_revision"]["changed"] == [f"weekly.{part}"]


def test_altered_sealed_evidence_invalidates(rw):
    cid, rep = _accepted(rw)
    (cand.candidate_dir(rw.cfg, cid) / "forward_evidence" / rep["forward_evidence"]["file"]).write_bytes(b"x")
    _refused(rw, cid, "forward_evidence_altered")
    assert _state(rw, cid)["status"] == "invalidated"


@pytest.mark.parametrize("what", ["prices", "quotes"])
def test_change_between_check_and_commit_is_refused(rw, monkeypatch, what):
    f, px = _prices(rw)
    cid, _ = _accepted(rw)
    real = cand.publish_release

    def racing(*a, pre_commit, **k):
        def late():
            if what == "prices":
                px[1 + 70] = 77.0
                f.write_bytes(px.tobytes())
            else:
                rw.weekly_inputs["quotes"] = "late"
            return pre_commit()
        return real(*a, pre_commit=late, **k)

    monkeypatch.setattr(cand, "publish_release", racing)
    _refused(rw, cid, "changed during approval")
    assert _state(rw, cid)["status"] == "awaiting_approval" and not _state(rw, cid).get("approval_intent")
    assert not _releases(rw)


def test_state_change_before_commit_is_refused(rw, monkeypatch):
    cid, _ = _accepted(rw)
    real = cand.publish_release

    def racing(*a, **k):
        cand._set_state(cand.open_candidate(rw.cfg, cid), "dismissed", reason="raced")
        return real(*a, **k)

    monkeypatch.setattr(cand, "publish_release", racing)
    _refused(rw, cid, "changed during approval")
    assert _state(rw, cid)["status"] == "dismissed"


def test_concurrent_approval_and_dismissal_are_excluded(rw, monkeypatch):
    cid, _ = _accepted(rw)
    real, seen = cand._predict, []

    def racing(cfg, c, end):
        for call in (lambda: _approve(rw, cid), lambda: cand.dismiss(rw.cfg, cid, by="other")):
            with pytest.raises(pub.PublishError, match="in progress"):
                call()
            seen.append(1)
        assert cand.advance(rw.cfg)["reason"] == "approval_in_progress"
        return real(cfg, c, end)

    monkeypatch.setattr(cand, "_predict", racing)
    assert _approve(rw, cid)["ok"] and len(seen) == 2 and len(_releases(rw)) == 1


def test_crash_recovery_finishes_only_the_committed_version(rw, monkeypatch):
    cid, _ = _accepted(rw)
    ver = _version(rw, cid)
    with monkeypatch.context() as m:
        m.setattr(cand, "_finish_approval", lambda *a: (_ for _ in ()).throw(OSError("crash")))
        with pytest.raises(OSError):
            _approve(rw, cid)
    rid = pub.current_release_id(rw.cfg)
    c = cand.open_candidate(rw.cfg, cid)
    intent = c["state"]["approval_intent"]
    cand._set_state(c, "awaiting_approval", approval_intent={**intent, "acceptance_version": "other"})
    with pytest.raises(pub.PublishError, match="approval_recovery"):
        cand.recover_approval(rw.cfg)
    cand._set_state(c, "awaiting_approval", approval_intent=intent)
    rw.labels.loc[FWD] *= -1  # a committed switch is only finished, never re-decided
    assert cand.recover_approval(rw.cfg) == rid and cand.recover_approval(rw.cfg) is None
    assert _state(rw, cid)["approved_version"] == ver and len(_releases(rw)) == 1


def test_failed_recompute_keeps_old_credential_void(rw, monkeypatch):
    cid, _ = _accepted(rw)
    old = _version(rw, cid)
    rw.labels[(pd.Timestamp(ALL[62]), INSTS[3])] += 0.01
    with monkeypatch.context() as m:
        m.setattr(cand, "weekly_comparison", lambda *a, **k: (_ for _ in ()).throw(OSError("down")))
        _refused(rw, cid, "evidence_revised", old)
    assert _state(rw, cid)["status"] == "shadow"
    _refused(rw, cid, "shadow", old)
    assert cand.advance(rw.cfg)["status"] == "awaiting_approval"
    assert _report(rw, cid)["supersedes"] == old
    _refused(rw, cid, "acceptance_version_mismatch", old)


def test_daily_advance_supersedes_revised_evidence(rw):
    cid, _ = _accepted(rw)
    old = _version(rw, cid)
    assert rw.run(1)["acceptance_version"] == old
    rw.labels[(pd.Timestamp(ALL[62]), INSTS[3])] += 0.01
    out = rw.run(1)
    assert out["status"] == "awaiting_approval" and out["acceptance_version"] != old
