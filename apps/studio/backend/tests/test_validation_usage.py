"""R3-04: use of a validation period is remembered per project, whatever the experiment is called."""
import copy
import json
import os
import shutil
import time
from pathlib import Path

import pytest

from app.services.production import experiments as ex
from test_experiments import DAYS, _boom, _child, _open, _select, world  # noqa: F401
from test_experiments import lab as _lab  # noqa: F401
from test_experiments import _screened


@pytest.fixture
def lab(_lab, monkeypatch):  # noqa: F811
    fake = ex.compare
    monkeypatch.setattr(ex, "compare", lambda *a: {**fake(*a), "sufficient": True})
    return _lab


def other(lab, tmp_path, name="b", arm="two", cfg=None, select=True, **change):
    reg = {**lab["reg"], "hypothesis": f"h-{name}", **change}
    conf = _screened(cfg or lab["cfg"], reg, tmp_path / name)
    if select:
        ex.select_arm(conf, reg, arm, basis="b", by="me")
    return lambda **kw: ex.open_validation(conf, reg, arm, **kw)


def refused(lab, fn, match="already viewed"):
    n = len(lab["calls"])
    with pytest.raises(ex.ExperimentError, match=match):
        fn()
    assert len(lab["calls"]) == n


def usage(lab):
    return ex.usage_report(lab["cfg"])["uses"]


def test_reworded_hypothesis_cannot_reuse_the_window(lab, tmp_path):
    _select(lab)
    _open(lab)
    refused(lab, other(lab, tmp_path, hypothesis="h!"))


@pytest.mark.parametrize("change", [{"seed": 8}, {"change": "c2"}, {"baseline": "b2"},
                                    {"validation_window": [DAYS[167], DAYS[191]]},
                                    {"validation_window": [DAYS[170], DAYS[180]]},
                                    {"validation_window": [DAYS[185], DAYS[193]]},
                                    {"screen_window": [DAYS[120], DAYS[140]],
                                     "validation_window": [DAYS[163], DAYS[192]]}])
def test_variants_and_overlaps_are_refused(lab, tmp_path, change):
    _select(lab)
    _open(lab)
    refused(lab, other(lab, tmp_path / "deep" / "er", **change))


def test_new_data_version_does_not_reset(lab, tmp_path):
    _select(lab)
    _open(lab)
    f = Path(lab["cfg"]["paths"]["provider_uri"]) / "instruments" / "csi300.txt"
    f.write_text(f.read_text() + f"SH600099\t{DAYS[0]}\t{DAYS[-1]}\n")
    refused(lab, other(lab, tmp_path))


def test_label_span_overlap_is_refused(lab, tmp_path):
    first = other(lab, tmp_path, "a", screen_window=[DAYS[60], DAYS[80]], validation_window=[DAYS[90], DAYS[110]])
    first()
    refused(lab, other(lab, tmp_path, screen_window=[DAYS[60], DAYS[80]],
                       validation_window=[DAYS[113], DAYS[130]]))


def test_fresh_window_is_independent_and_recorded(lab, tmp_path):
    first = other(lab, tmp_path, "a", screen_window=[DAYS[80], DAYS[100]], validation_window=[DAYS[110], DAYS[130]])
    a = first()
    _select(lab)
    b = _open(lab)
    assert a["evidence"]["independent"] and b["evidence"]["independent"]
    assert b["evidence"]["promotion_eligible"] is True
    u = [x for x in usage(lab) if x["kind"] == "independent"]
    assert len(u) == 2
    x = u[1]
    assert x["project"] == "test-project" and x["target"] and x["scope"] and x["data_version"]
    assert x["sessions"] == [DAYS[166], DAYS[190]] and x["n_sessions"] == 25
    assert x["settle_through"] == DAYS[195] and x["candidates"] == ["one", "two"]
    assert x["views"] == 1 and x["state"] == "done" and x["result"]["denominators"]["ic_days"] == 20
    assert [e["state"] for e in x["events"]] == ["started", "done"] and x["operator"] == "me"
    assert ex.independent_evidence(lab["cfg"], b["attempt_id"])["independent"]


def test_immature_window_is_refused(lab, tmp_path):
    refused(lab, other(lab, tmp_path, validation_window=[DAYS[170], DAYS[197]]), "mature")


def test_exploratory_view_is_marked_and_contaminates(lab, tmp_path):
    _select(lab)
    _open(lab)
    res = other(lab, tmp_path, validation_mode="exploratory", validation_window=[DAYS[176], DAYS[190]])()
    ev = res["evidence"]
    assert ev["mode"] == "exploratory" and ev["already_viewed"] and not ev["independent"]
    assert ev["promotion_eligible"] is False
    o = ev["overlaps"][0]
    assert o["days"] == 15 and o["share_of_this"] == 1.0 and o["share_of_prior"] == 0.6
    assert o["label_span_days"] > 15
    with pytest.raises(ex.ExperimentError, match="not independent"):
        ex.independent_evidence(lab["cfg"], res["attempt_id"])


def test_exploration_first_blocks_later_formal_use(lab, tmp_path):
    other(lab, tmp_path, validation_mode="exploratory")()
    _select(lab)
    refused(lab, lambda: _open(lab))


def test_screened_period_is_not_independent(lab, tmp_path):
    refused(lab, other(lab, tmp_path, screen_window=[DAYS[100], DAYS[120]],
                       validation_window=[DAYS[140], DAYS[160]]))


JOINT = {"validation_mode": "joint", "joint_design": {"id": "j1", "arms": ["one", "two"], "correction": "bonferroni"}}


def test_preregistered_joint_design(lab, tmp_path):
    refused(lab, lambda: other(lab, tmp_path, "x", **JOINT), "joint")
    ex.register_joint(lab["cfg"], JOINT["joint_design"], lab["reg"]["validation_window"], by="me")
    a = other(lab, tmp_path, "a", arm="one", **JOINT)
    b = other(lab, tmp_path, "b", arm="two", **JOINT)
    ra, rb = a(), b()
    assert ra["evidence"]["mode"] == "joint" and rb["evidence"]["joint"]["n_arms"] == 2
    assert rb["evidence"]["independent"] and rb["evidence"]["joint"]["correction"] == "bonferroni"
    refused(lab, lambda: other(lab, tmp_path, "c", arm="two", **JOINT), "joint")
    _select(lab)
    refused(lab, lambda: _open(lab))


def test_joint_design_cannot_follow_a_look(lab):
    _select(lab)
    _open(lab)
    with pytest.raises(ex.ExperimentError, match="already viewed"):
        ex.register_joint(lab["cfg"], JOINT["joint_design"], lab["reg"]["validation_window"], by="me")


def test_other_target_needs_a_prior_isolation_rule(lab, tmp_path):
    _select(lab)
    _open(lab)
    cfg = copy.deepcopy(lab["cfg"])
    cfg["label"] = {"expression": "Ref($close, -3) / Ref($close, -1) - 1", "name": "RET3"}
    refused(lab, other(lab, tmp_path, cfg=cfg))
    with pytest.raises(ex.ExperimentError, match="basis"):
        ex.register_isolation(lab["cfg"], "target", lab["cfg"], cfg, basis="", by="me")
    with pytest.raises(ex.ExperimentError, match="already"):
        ex.register_isolation(lab["cfg"], "target", lab["cfg"], cfg, basis="late", by="me")


def test_prior_isolation_rule_is_cited(lab, tmp_path):
    cfg = copy.deepcopy(lab["cfg"])
    cfg["label"] = {"expression": "Ref($close, -3) / Ref($close, -1) - 1", "name": "RET3"}
    rule = ex.register_isolation(lab["cfg"], "target", lab["cfg"], cfg, basis="documented", by="me")
    _select(lab)
    _open(lab)
    res = other(lab, tmp_path, cfg=cfg)()
    assert res["evidence"]["independent"] and res["evidence"]["isolated_by"] == [rule["rule_id"]]


@pytest.mark.parametrize("window", [[DAYS[166], DAYS[190]], [DAYS[175], DAYS[192]]])
def test_concurrent_claims_across_experiments(lab, tmp_path, window):
    _select(lab)
    second = other(lab, tmp_path, validation_window=window)
    log = tmp_path / "calls"

    def slow():
        with log.open("a") as f:
            f.write("x\n")
        time.sleep(1)

    lab["fail"] = slow

    def go(fn):
        def run():
            try:
                fn()
            except ex.ExperimentError:
                os._exit(3)
        return run

    ps = [_child(go(lambda: _open(lab))), _child(go(second))]
    for p in ps:
        p.join(30)
    assert sorted(p.exitcode for p in ps) == [0, 3] and len(log.read_text().splitlines()) == 1


def test_crash_after_claim_keeps_the_period_used(lab, tmp_path, monkeypatch):
    _select(lab)
    real = ex._event

    def die(d, state, **kw):
        if state == "started":
            os._exit(9)
        return real(d, state, **kw)

    with monkeypatch.context() as m:
        m.setattr(ex, "_event", die)
        p = _child(lambda: _open(lab))
        p.join(30)
    assert p.exitcode == 9
    refused(lab, other(lab, tmp_path))
    refused(lab, lambda: _open(lab), "already used")
    res = _open(lab, recover={"by": "ops", "reason": "power loss"})
    u = next(x for x in usage(lab) if x["kind"] == "independent")
    assert u["views"] == 2 and u["events"][-2]["operator"] == "ops" and res["recovered_from"] == u["use_id"]


def test_recovery_limit_is_audited(lab):
    _select(lab)
    lab["fail"] = _boom
    with pytest.raises(OSError):
        _open(lab)
    with pytest.raises(OSError):
        _open(lab, recover={"by": "ops", "reason": "r"})
    lab["fail"] = None
    refused(lab, lambda: _open(lab, recover={"by": "ops", "reason": "r"}), "allowance")
    u = next(x for x in usage(lab) if x["kind"] == "independent")
    assert [e["state"] for e in u["events"]] == ["started", "failed", "recovered", "failed"]


@pytest.mark.parametrize("fault", ["missing", "garbage", "truncated", "edited", "anchor"])
def test_unavailable_ledger_is_not_a_first_use(lab, tmp_path, fault):
    other(lab, tmp_path)()
    _select(lab)
    root = ex._ledger_root(lab["cfg"])
    log = root / "usage" / "log.jsonl"
    if fault == "missing":
        shutil.rmtree(root / "usage")
    elif fault == "garbage":
        log.write_text("{")
    elif fault == "truncated":
        log.write_text(log.read_text().splitlines()[0] + "\n")
    elif fault == "edited":
        log.write_text(log.read_text().replace(DAYS[166], DAYS[100]))
    else:
        ex._usage_anchor(lab["cfg"]).unlink()
    refused(lab, lambda: _open(lab), "usage ledger")


def test_switched_ledger_is_refused(lab, tmp_path):
    cfg = copy.deepcopy(lab["cfg"])
    cfg["paths"]["validation_ledger"] = str(tmp_path / "fresh")
    with pytest.raises(ex.ExperimentError, match="usage ledger"):
        ex.init_usage(cfg, project="test-project", by="me", history=[])
    refused(lab, lambda: other(lab, tmp_path, cfg=cfg), "usage ledger")


def _bare(world):
    cfg, reg = world
    shutil.rmtree(ex._ledger_root(cfg))
    ex._usage_anchor(cfg).unlink()
    return cfg, reg


def test_uninitialized_ledger_blocks(world, tmp_path):
    cfg, reg = _bare(world)
    conf = _screened(cfg, reg, tmp_path / "a")
    ex.select_arm(conf, reg, "one", basis="b", by="me")
    with pytest.raises(ex.ExperimentError, match="usage ledger"):
        ex.open_validation(conf, reg, "one")


def test_migrated_history_stays_viewed(world, tmp_path, monkeypatch):
    cfg, reg = _bare(world)
    with pytest.raises(ex.ExperimentError, match="history"):
        ex.init_usage(cfg, project="p", by="me", history=None)
    with pytest.raises(ex.ExperimentError, match="history"):
        ex.init_usage(cfg, project="p", by="me", history=[{"window": [DAYS[150], DAYS[170]]}])
    ex.init_usage(cfg, project="p", by="me", history=[
        {"window": [DAYS[150], DAYS[170]], "source": "b9", "horizon": 5}])
    conf = _screened(cfg, reg, tmp_path / "a")
    ex.select_arm(conf, reg, "one", basis="b", by="me")
    monkeypatch.setattr(ex, "compare", lambda *a: pytest.fail("compared"))
    with pytest.raises(ex.ExperimentError, match="already viewed"):
        ex.open_validation(conf, reg, "one")
    u = ex.usage_report(cfg)["uses"][0]
    assert u["kind"] == "legacy" and u["independent"] is False


def test_old_per_registration_use_is_migrated_or_blocks(world, tmp_path):
    cfg, reg = _bare(world)
    d = ex._ledger_root(cfg) / ("a" * 32)
    d.mkdir(parents=True)
    ex._event(d, "started", attempt_id="old")
    with pytest.raises(ex.ExperimentError, match="migration"):
        ex.init_usage(cfg, project="p", by="me", history=[])
    (d / "selection.json").write_text(json.dumps({"validation_window": reg["validation_window"],
                                                  "label": cfg["label"], "arm": "one"}))
    ex.init_usage(cfg, project="p", by="me", history=[])
    assert ex.usage_report(cfg)["uses"][0]["source"].endswith("a" * 32)


def test_live_project_requires_known_history(world, tmp_path, monkeypatch):
    from app.services.production import validation_usage as vu

    cfg, _ = _bare(world)
    monkeypatch.setattr(vu, "_is_live", lambda cfg: True)
    monkeypatch.setattr(vu, "_home", lambda cfg: tmp_path)
    with pytest.raises(ex.ExperimentError, match="history"):
        ex.init_usage(cfg, project="p", by="me", history=[])
    ex.init_usage(cfg, project="p", by="me", history=vu.KNOWN_HISTORY)


def test_candidate_intake_refuses_exploratory_evidence(lab, tmp_path):
    from app.services.production import candidates as cand

    res = other(lab, tmp_path, validation_mode="exploratory")()
    assert "not independent" in cand._validation_problem(lab["cfg"], {"validation_evidence": res["attempt_id"]})
    assert cand._validation_problem(lab["cfg"], {}) is None


def test_insufficient_or_altered_result_is_no_evidence(lab, monkeypatch):
    _select(lab)
    fake = ex.compare
    monkeypatch.setattr(ex, "compare", lambda *a: {**fake(*a), "sufficient": False})
    res = _open(lab)
    assert res["evidence"]["promotion_eligible"] is False
    with pytest.raises(ex.ExperimentError, match="insufficient"):
        ex.independent_evidence(lab["cfg"], res["attempt_id"])
    (Path(ex.validation_state(lab["conf"])["ledger"]) / "result.json").write_text("{}")
    with pytest.raises(ex.ExperimentError, match="altered"):
        ex.independent_evidence(lab["cfg"], res["attempt_id"])


def test_joint_arms_are_all_bound_before_the_first_look(lab, tmp_path):
    ex.register_joint(lab["cfg"], JOINT["joint_design"], lab["reg"]["validation_window"], by="me")
    refused(lab, other(lab, tmp_path, "a", arm="one", **JOINT), "bound")


def test_submit_and_approve_recheck_evidence(lab, tmp_path, monkeypatch):
    from app.services.production import candidates as cand

    _select(lab)
    good = _open(lab)["attempt_id"]
    assert cand._validation_problem(lab["cfg"], {"validation_evidence": good}) is None
    bad = other(lab, tmp_path, validation_mode="exploratory")()["attempt_id"]
    c = {"candidate_id": "c1", "state": {"status": "staged"}, "meta": {}, "path": tmp_path}
    monkeypatch.setattr(cand, "open_candidate", lambda *a, **k: c)
    with pytest.raises(cand.PublishError, match="not independent"):
        cand.submit(lab["cfg"], "c1", bad)
    c["state"] = {"status": "awaiting_approval", "validation_evidence": bad}
    monkeypatch.setattr(cand, "root", lambda cfg: tmp_path)
    (tmp_path / cand.ACTIVE).write_text(json.dumps({"candidate_id": "c1"}))
    monkeypatch.setattr(cand, "_stored_report", lambda c: {})
    monkeypatch.setattr(cand, "current_release_id", lambda cfg: "r")
    with pytest.raises(cand.PublishError, match="not independent"):
        cand._approve(lab["cfg"], c, "me", "", "")


def test_cli_reports_and_refuses(lab, tmp_path, capsys):
    f = tmp_path / "cfg.json"
    f.write_text(json.dumps(lab["cfg"]))
    assert ex.usage_cli(["--config", str(f), "report"]) == 0
    assert json.loads(capsys.readouterr().out)["project"] == "test-project"
    assert ex.usage_cli(["--config", str(f), "evidence", "nope"]) == 1
