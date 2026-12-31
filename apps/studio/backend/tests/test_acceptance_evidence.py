"""R3-06: formal acceptance and approval require complete, self-consistent daily evidence."""
import copy
import json

import pytest

from app.services.production import candidates as cand
from app.services.production import evaluate, evolve
from app.services.production import evaluation_contract as ec
from app.services.production import publication as pub
import evidence_double
from test_candidate_lifecycle import ALL, _accepted, _offer, _real, w  # noqa: F401


def _approve(w, cid):
    return evidence_double.approve(w.cfg, cid, approver="owner")


def _row(part, i=2):
    return part["days"][i]


def _dup(p):
    p["days"][3] = copy.deepcopy(p["days"][2])


def _outside(p):
    _row(p)["session"] = ALL[0]


def _swap(p):
    p["days"][1], p["days"][2] = p["days"][2], p["days"][1]


def _set(key, value):
    return lambda p: _row(p).__setitem__(key, value)


def _drop(key):
    return lambda p: _row(p).pop(key)


def _summary_only(p):
    p.pop("days")
    p.pop("coverage_check", None)


def _silent_loss(p):
    _row(p).update(ic_valid=False, rank_ic_valid=False, reason_codes=[])


def _summary(p):
    p["coverage"]["expected"] += 1


def _side(p):
    p["challenger"]["ic_main_board"]["ic_mean"] += 0.1


# name -> (mutation, expected fragment of the reason)
FAULTS = {
    "no_days": (lambda p: p.pop("days"), "days:missing"),
    "empty_days": (lambda p: p.__setitem__("days", []), "days:empty"),
    "summary_only": (_summary_only, "days:missing"),
    "no_y": (_drop("mature_labeled"), "mature_labeled@"),
    "duplicate_day": (_dup, "session:duplicate@"),
    "outside_window": (_outside, "session:outside_window@"),
    "reordered": (_swap, "session:out_of_order@"),
    "absent_day": (lambda p: p["days"].pop(4), "session:absent@"),
    "no_validity": (_drop("ic_valid"), "ic_valid@"),
    "old_protocol": (lambda p: p.__setitem__("protocol", "scoped_eval_v1"), "protocol"),
    "negative": (_set("finite_base", -1), "finite_base@"),
    "fractional": (_set("expected", 12.0), "expected@"),
    "c_over_a": (_set("finite_base", 11), "finite_both@"),
    "y_over_c": (_set("mature_labeled", 13), "mature_labeled@"),
    "silent_loss": (_silent_loss, "reason_codes@"),
    "summary": (_summary, "coverage.expected"),
    "side_metric": (_side, "challenger.ic_main_board"),
    "no_label_digest": (lambda p: p.pop("label_digest"), "label_digest"),
}


@pytest.fixture()
def rw(w, monkeypatch):  # noqa: F811
    return _real(w, monkeypatch)


def _guard(w, monkeypatch):
    """Record any step that would touch the live champion."""
    hits = []
    monkeypatch.setattr(cand, "_predict", lambda *a: hits.append("predict"))
    monkeypatch.setattr(evolve, "_swap_in_copy", lambda *a: hits.append("swap"))
    monkeypatch.setattr(cand, "publish_release", lambda *a, **k: hits.append("publish"))
    return hits


def _untouched(w, cid, before, hits):
    assert hits == []
    assert pub.current_release_id(w.cfg) == before
    assert (w.signals / "models" / "m.pkl").read_bytes() == b"live"
    assert not (w.signals.parent / "state" / "last_promotion.json").exists()
    assert not cand.open_candidate(w.cfg, cid)["state"].get("approval_intent")


def _store(c, rep):
    """Store a report whose outer digest is consistent, so only the structural check can refuse it."""
    cand._json(c["path"] / "acceptance.json", rep)
    cand._json(cand._version_path(c, rep["version"]), rep)
    cand._set_state(c, "awaiting_approval", acceptance_sha256=pub._sha256(c["path"] / "acceptance.json"))


def _ready(w):
    cid = w.stage()
    assert _offer(w, cid)["status"] == "shadow"
    assert w.run(19)["status"] == "shadow"
    return cid


def _resealed(part, fault, rep):
    if fault in FAULTS:
        mutate, why = FAULTS[fault]
        mutate(part)
        return why
    if fault == "resealed_rows":
        # Internally consistent rows that disagree with the frozen inputs.
        _row(part)["ranking_base"] = "0" * 12
        why = "ranking_base@"
    elif fault == "score_digest":
        part["score_digest"] = {"base": "x", "candidate": "y"}
        why = "score_digest"
    elif fault == "label_digest":
        part["label_digest"] = "0" * 20
        why = "label_digest"
    elif fault == "rule":
        part["coverage_check"]["rule"]["min_coverage"] = 0.1
        why = "coverage_check"
    else:
        rep["unpaired"] = {ALL[61]: ["shadow:late"]}
        why = "unpaired"
    part["evidence_digest"] = ec.evidence_digest(part)
    return why


def _patch_compare(monkeypatch, stage, mutate):
    real = ec.compare_on_common_sample

    def broken(*a, **k):
        out = real(*a, **k)
        if ("long" if k.get("membership") is not None else "forward") == stage:
            mutate(out)
        return out

    monkeypatch.setattr(ec, "compare_on_common_sample", broken)


def _matured(w, monkeypatch):
    """A candidate whose window has matured but which has not been judged yet."""
    cid = _ready(w)
    with monkeypatch.context() as m:
        m.setattr(cand, "evaluate_candidate", lambda cfg, c: (_ for _ in ()).throw(cand.RetryLater("hold", "x")))
        w.run(1)
    return cid


@pytest.mark.parametrize("stage", ["forward", "long"])
def test_computed_report_with_broken_days_is_refused(rw, monkeypatch, stage):
    cid = _matured(rw, monkeypatch)
    c = cand.open_candidate(rw.cfg, cid)
    assert cand.evaluate_candidate(rw.cfg, c)["verdict"] == "awaiting_approval"
    for fault, (mutate, why) in FAULTS.items():
        with monkeypatch.context() as m:
            _patch_compare(m, stage, mutate)
            rep = cand.evaluate_candidate(rw.cfg, c)
        assert rep["verdict"] == "insufficient", fault
        crit = next(x for x in rep["criteria"] if x["name"] == f"{stage}_evidence")
        assert crit["result"] == "missing" and why in crit["detail"], (fault, crit["detail"])
    _patch_compare(monkeypatch, stage, FAULTS["no_days"][0])
    out = cand.advance(rw.cfg)
    assert out["status"] == "insufficient" and f"{stage}_evidence" in out["reason"]


@pytest.mark.parametrize("stage", ["forward", "long"])
def test_broken_days_are_refused_before_saving(rw, monkeypatch, stage):
    cid = _matured(rw, monkeypatch)
    good = cand.evaluate_candidate(rw.cfg, cand.open_candidate(rw.cfg, cid))
    assert good["verdict"] == "awaiting_approval"
    state = (cand.candidate_dir(rw.cfg, cid) / "state.json").read_bytes()
    for fault, (mutate, why) in FAULTS.items():
        rep = copy.deepcopy(good)
        mutate(rep[stage])
        (cand.candidate_dir(rw.cfg, cid) / "state.json").write_bytes(state)
        monkeypatch.setattr(cand, "evaluate_candidate", lambda cfg, c, rep=rep: rep)
        out = cand.advance(rw.cfg)
        assert out["status"] == "insufficient" and why in out["reason"] and stage in out["reason"], fault
        saved = json.loads((cand.candidate_dir(rw.cfg, cid) / "acceptance.json").read_text())
        assert saved["verdict"] == "insufficient"


@pytest.mark.parametrize("stage", ["forward", "long"])
def test_approval_refuses_broken_days_with_consistent_outer_digest(rw, monkeypatch, stage):
    cid, good = _accepted(rw)
    path = cand.candidate_dir(rw.cfg, cid)
    state = (path / "state.json").read_bytes()
    before, hits = pub.current_release_id(rw.cfg), _guard(rw, monkeypatch)
    for fault in [*FAULTS, "resealed_rows", "score_digest", "label_digest", "rule", "unpaired"]:
        (path / "state.json").write_bytes(state)
        rep = copy.deepcopy(good)
        why = _resealed(rep[stage], fault, rep)
        _store(cand.open_candidate(rw.cfg, cid), rep)
        with pytest.raises(pub.PublishError, match="coverage_recheck") as e:
            _approve(rw, cid)
        assert why in str(e.value), (fault, str(e.value))
        _untouched(rw, cid, before, hits)
        assert cand.open_candidate(rw.cfg, cid)["state"]["status"] == "invalidated"


def test_injected_evaluator_cannot_reach_formal_acceptance(rw, monkeypatch):
    _ready(rw)
    monkeypatch.setattr(evaluate, "evaluate_pred_frame", rw._eval)
    out = rw.run(1)
    assert out["status"] == "insufficient" and "forward_evidence" in out["reason"]


def test_complete_evidence_is_approved(rw):
    cid, rep = _accepted(rw)
    c = cand.open_candidate(rw.cfg, cid)
    for stage, n in (("forward", 15), ("long", 30)):
        assert len(rep[stage]["days"]) == n and rep[stage]["score_digest"]["base"]
    assert cand.coverage_problem(c["state"], rep) is None
    assert _approve(rw, cid)["ok"]


def test_budgeted_gap_keeps_an_explicit_row(rw):
    rw.cfg["evolution"]["promotion"].update(max_missing_days=1, extension_days=1)
    cid = rw.stage()
    assert _offer(rw, cid)["status"] == "shadow"
    rw.run(3)
    rw.day()  # this session's shadow is never produced
    out = rw.run(17)
    assert out["status"] == "awaiting_approval", out.get("reason")
    c = cand.open_candidate(rw.cfg, cid)
    rep = json.loads((c["path"] / "acceptance.json").read_text())
    row = next(r for r in rep["forward"]["coverage_check"]["table"] if r["session"] == ALL[63])
    assert row["state"] == "missing" and "unpaired" in row["reasons"]
    assert cand.coverage_problem(c["state"], rep) is None
    assert _approve(rw, cid)["ok"]


def test_lenient_reading_is_marked_informal():
    rule = ec.coverage_rule("forward", 0.9, min_valid_days=1)
    part = {"coverage_check": {"table": [{"session": ALL[0], "E": 10, "A": 10, "B": 10, "C": 10}]}}
    assert cand.research_coverage(part, [ALL[0]], rule)["formal"] is False
    assert ec.daily_evidence_problem(part, [ALL[0]]) == "days:missing"
