"""Research experiments stay isolated and keep every attempt."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_rolling_online_dedupe import RET5, _market

from app.services.production import experiments as ex
from app.services.production.universe import ExecutionScope

DAYS = list(pd.bdate_range("2025-01-06", periods=200).strftime("%Y-%m-%d"))
CODES = [f"SH6000{i:02d}" for i in range(24)]
PV = "0 - Corr($close / (Ref($close, 1) + 1e-12) - 1, $volume / (Mean($volume, 10) + 1e-12), 10)"


def _idx(n=4, codes=("A", "B")):
    return pd.MultiIndex.from_product([pd.bdate_range("2025-01-06", periods=n), list(codes)],
                                      names=["datetime", "instrument"])


def test_rank_shift_locks_each_side_before_comparing_topk():
    day = pd.Timestamp("2025-01-06")
    codes = [f"S{i:02d}" for i in range(12)]
    base = pd.DataFrame({"score": list(range(12, 0, -1))},
                        index=pd.MultiIndex.from_product([[day], codes], names=["datetime", "instrument"]))
    other = base.drop(index=(day, "S00"))
    got = ex.rank_shift(base, other, topk=10)
    assert got["topk_overlap"] == pytest.approx(0.9)
    assert got["swaps"][0]["out"] == ["S00"] and got["swaps"][0]["in"] == ["S10"]


def test_weights_align_by_key_and_leave_validation_alone():
    idx = _idx()
    tr, va = idx[:6], idx[6:]
    w = pd.Series([1.0, 2, 3, 4, 5, 6], index=tr)
    rw = ex.SampleWeights(w.iloc[::-1], va)
    got = rw.reweight(pd.DataFrame(index=tr))
    assert got.mean() == pytest.approx(1.0) and got.iloc[-1] / got.iloc[0] == pytest.approx(6.0)
    assert (rw.reweight(pd.DataFrame(index=va)) == 1.0).all()
    with pytest.raises(ex.ExperimentError, match="no weight"):
        rw.reweight(pd.DataFrame(index=idx))
    assert ex.weight_stats(pd.Series(np.ones(8)))["effective_n"] == pytest.approx(8)
    d = ex.decay_weights(idx, 1)
    assert d.iloc[-1] == 1.0 and d.iloc[-3] == 0.5


@pytest.mark.parametrize("vals,why", [([1, np.nan], "non-finite"), ([1, -1], "negative"), ([0, 0], "zero"),
                                      ([1, np.inf], "non-finite")])
def test_bad_weights_are_refused(vals, why):
    with pytest.raises(ex.ExperimentError, match=why):
        ex.check_weights(pd.Series(vals, index=_idx(1)))
    with pytest.raises(ex.ExperimentError, match="duplicate"):
        ex.check_weights(pd.Series([1.0, 1.0], index=[0, 0]))


def test_unsupported_members_are_named():
    assert ex.supports_weights({"class": "DEnsembleModel"}) == "DEnsembleModel_has_no_reweighter"
    assert ex.supports_weights({"class": "LinearModel", "kwargs": {"estimator": "nnls"}})
    assert ex.supports_weights({"class": "LGBModel"}) is None


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_QLIB_KERNELS", "1")
    prov = tmp_path / "cn"
    _market(prov, DAYS, [*CODES, "SH000300"])
    (prov / "calendars" / "day.txt").write_text("\n".join(DAYS) + "\n")
    (prov / "instruments" / "csi300.txt").write_text("".join(f"{c}\t{DAYS[0]}\t{DAYS[-1]}\n" for c in CODES))
    paths = {k: str(tmp_path / "prod" / k) for k in ("signal_dir", "state_dir", "report_dir")}
    for p in paths.values():
        Path(p).mkdir(parents=True)
    state = Path(paths["state_dir"])
    (state / "industry_map.json").write_text(json.dumps(
        {"items": {c: {"name": c, "l1": f"L{i % 8}", "l2": f"L{i % 8}"} for i, c in enumerate(CODES)}}))
    (state / "promoted_factors.yaml").write_text(
        "version: 1\nfactors:\n- name: mom\n  expression: $close / Ref($close, 5) - 1\n"
        "- name: held\n  expression: $close / Ref($close, 3) - 1\nparked:\n- held\n")
    cfg = {"paths": {**paths, "provider_uri": str(prov)}, "label": {"expression": RET5, "name": "RET5"},
           "market": {"instruments": "csi300", "benchmark": "SH000300"},
           "segments": {"train": [DAYS[60], DAYS[110]], "valid": [DAYS[111], DAYS[135]], "test_start": DAYS[136]},
           "ensemble": {"norm": "zscore", "ema_span": 1, "models": [
               {"name": "linear", "class": "LinearModel", "module_path": "qlib.contrib.model.linear",
                "kwargs": {"estimator": "ridge", "alpha": 1.0}},
               {"name": "lightgbm", "class": "LGBModel", "module_path": "qlib.contrib.model.gbdt",
                "kwargs": {"num_boost_round": 5, "num_threads": 1, "num_leaves": 4}}]},
           "capabilities": {"portfolio": {"weekly_replay": {"preset": "top5", "topk": 3, "n_drop": 2,
                                                            "max_per_l2": 1, "use_inverse_vol": False}}}}
    reg = {"hypothesis": "h", "change": "c", "baseline": "b", "screen_window": [DAYS[140], DAYS[160]],
           "validation_window": [DAYS[166], DAYS[190]], "min_days": 5, "min_weeks": 1, "on_failure": "stop",
           "seed": 7}
    ex.init_usage(cfg, project="test-project", by="me", history=[])
    return cfg, reg


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_workspace_needs_registration_authorization_and_its_own_directory(world, tmp_path):
    cfg, reg = world
    with pytest.raises(ex.ExperimentError, match="authorization"):
        ex.workspace(cfg, tmp_path / "x", reg, authorized_by="")
    with pytest.raises(ex.ExperimentError, match="lacks seed"):
        ex.workspace(cfg, tmp_path / "x", {**reg, "seed": None}, authorized_by="me")
    with pytest.raises(ex.ExperimentError, match="follow"):
        ex.workspace(cfg, tmp_path / "x", {**reg, "validation_window": reg["screen_window"]}, authorized_by="me")
    with pytest.raises(ex.ExperimentError, match="production storage"):
        ex.workspace(cfg, tmp_path / "prod" / "x", reg, authorized_by="me")
    conf = ex.workspace(cfg, tmp_path / "x", reg, authorized_by="me")
    assert ex.attempt(conf, "boom", lambda: 1 / 0)["status"] == "failed"
    assert json.loads((tmp_path / "x" / "attempts.jsonl").read_text())["attempt"] == 1


def test_reweight_arms_on_a_small_market(world, tmp_path):
    cfg, reg = world
    before = _tree(tmp_path / "prod")
    conf = ex.workspace(cfg, tmp_path / "rw", reg, authorized_by="me")
    w = {"linear": 0.5, "lightgbm": 0.5}
    with pytest.raises(ex.ExperimentError, match="not_configured"):
        ex.run_reweight(conf, reg, weights=w, half_life=10, members=["double_ensemble"])
    rep = ex.run_reweight(conf, reg, weights=w, half_life=10, members=["linear", "lightgbm"])
    assert rep["status"] == "ok", {k: v.get("error") for k, v in rep["arms"].items()}
    decay = rep["arms"]["decay"]
    assert decay["weights"]["effective_n"] < decay["weights"]["n"]
    assert [c["segment"] for c in decay["consumed"]["lightgbm"]] == ["train", "valid"]
    assert decay["consumed"]["lightgbm"][1]["max"] == 1.0
    assert decay["screen"]["denominators"]["ic_days"] > 0 and decay["screen"]["shift"]["sessions"] > 0
    from app.services.production.candidates import weekly_details_problem

    assert weekly_details_problem(tmp_path / "rw" / "weekly_details", decay["screen"]["weekly"]["details"]) is None
    assert rep["validation"] == "not_opened"
    ex.select_arm(conf, reg, "decay", basis="only screened arm", by="me")
    val = ex.open_validation(conf, reg, "decay")
    assert weekly_details_problem(tmp_path / "rw" / "weekly_details", val["weekly"]["details"]) is None
    with pytest.raises(ex.ExperimentError, match="already used"):
        ex.open_validation(conf, reg, "ones")
    assert _tree(tmp_path / "prod") == before


def test_factor_ab_blocks_held_factors_and_keeps_the_registry(world, tmp_path):
    cfg, reg = world
    before = _tree(tmp_path / "prod")
    conf = ex.workspace(cfg, tmp_path / "ab", reg, authorized_by="me")
    factors = [{"name": "neg_pv_corr_10", "expression": PV}, {"name": "amt_turn_z_20", "expression": "$amount"},
               {"name": "ind_rel_rev_5d"}, {"name": "leak", "expression": "Ref($close, -1)"},
               {"name": "twin", "expression": "$close / Ref($close, 5) - 1"}]
    rep = ex.run_factor_ab(conf, reg, factors, weights={"linear": 0.5, "lightgbm": 0.5})
    arms = rep["arms"]
    assert [e["name"] for e in rep["baseline_extras"]] == ["mom"]
    assert {r["name"]: r["state"] for r in rep["registry"]}["held"] == "parked"
    assert arms["neg_pv_corr_10"]["status"] == "ok", arms["neg_pv_corr_10"].get("error")
    prof = arms["neg_pv_corr_10"]["profile"]
    assert prof["score"]["planned_days"] == 21 and len(prof["layers"]) == 5
    assert "baseline" in prof["exposure"]["rank_corr"]
    assert arms["neg_pv_corr_10"]["task"]["extra_features"][-1][0] == "neg_pv_corr_10"
    for n in ("amt_turn_z_20", "ind_rel_rev_5d", "leak", "twin"):
        assert arms[n]["status"] == "blocked"
    assert rep["attempts"] == 6
    assert _tree(tmp_path / "prod") == before


def test_factor_profile_counts_missing_days_and_flags_collinearity(world):
    cfg, _ = world
    scope = ExecutionScope.from_cfg(cfg)
    days = DAYS[:40]
    idx = pd.MultiIndex.from_product([pd.to_datetime(days[:10]), CODES], names=["datetime", "instrument"])
    rng = np.random.default_rng(1)
    x = rng.normal(size=len(idx))
    f = pd.DataFrame({"factor": x, "label": x + rng.normal(size=len(idx)), "twin": 2 * x}, index=idx)
    p = ex.factor_profile(f, days, scope, {"min_names_per_day": 20}, ["twin"])
    assert p["score"]["coverage"] == 0.25 and not p["score"]["passed"]
    assert p["collinear_with"] == ["twin"] and p["monotonicity"] == pytest.approx(1.0)
    with pytest.raises(ex.ExperimentError, match="missing_column"):
        ex.factor_profile(f[["label"]], days, scope, {}, [])


def test_industry_factor_uses_only_membership_known_on_the_day(world):
    cfg, _ = world
    scope = ExecutionScope.from_cfg(cfg)
    days = pd.to_datetime(DAYS[:12])
    idx = pd.MultiIndex.from_product([days, CODES[:4]], names=["datetime", "instrument"])
    close = pd.Series(np.random.default_rng(2).uniform(9, 11, len(idx)), index=idx)
    with pytest.raises(ex.ExperimentError, match="no_point_in_time_industry"):
        ex.industry_relative(close, None, scope)
    hist = pd.DataFrame({"instrument": CODES[:4], "l2": ["x", "x", "y", "y"], "available_from": DAYS[0]})
    base = ex.industry_relative(close, hist, scope)
    moved = pd.concat([hist, pd.DataFrame({"instrument": [CODES[0]], "l2": ["y"], "available_from": [DAYS[9]]})])
    after = ex.industry_relative(close, moved, scope)
    pd.testing.assert_series_equal(base.loc[:days[8]], after.loc[:days[8]])
    assert not base.loc[days[9]].equals(after.loc[days[9]])
    shocked = close.copy()
    shocked.loc[days[11]] = 100.0
    pd.testing.assert_series_equal(ex.industry_relative(shocked, hist, scope).loc[:days[10]], base.loc[:days[10]])


def test_factor_ab_reuses_only_a_matching_frozen_baseline(world, tmp_path):
    cfg, reg = world
    w = {"linear": 0.5, "lightgbm": 0.5}
    rw = ex.workspace(cfg, tmp_path / "rw", reg, authorized_by="me")
    assert ex.run_reweight(rw, reg, weights=w, half_life=10, members=["linear"])["status"] == "ok"
    assert set(pd.read_pickle(tmp_path / "rw" / "members_baseline.pkl")) == set(w)
    ab = ex.workspace(cfg, tmp_path / "ab", reg, authorized_by="me")
    rep = ex.run_factor_ab(ab, reg, [], weights=w, baseline_from=tmp_path / "rw",
                           build=lambda *a: pytest.fail("baseline must be reused"))
    assert rep["arms"]["baseline"]["reused_from"] == str(tmp_path / "rw")
    assert (tmp_path / "ab" / "pred_baseline.pkl").read_bytes() == (tmp_path / "rw" / "pred_baseline.pkl").read_bytes()
    again = ex.workspace(cfg, tmp_path / "again", reg, authorized_by="me")
    rep2 = ex.run_reweight(again, reg, weights=w, half_life=10, members=["linear"], baseline_from=tmp_path / "rw")
    assert rep2["status"] == "ok" and rep2["arms"]["baseline"]["reused_from"] == str(tmp_path / "rw")
    pd.testing.assert_frame_equal(pd.read_pickle(tmp_path / "again" / "pred_baseline.pkl"),
                                  pd.read_pickle(tmp_path / "rw" / "pred_baseline.pkl"))
    other = ex.workspace(cfg, tmp_path / "other", reg, authorized_by="me")
    bad = ex.run_factor_ab(other, reg, [], weights={"linear": 0.4, "lightgbm": 0.6}, baseline_from=tmp_path / "rw")
    assert bad["status"] == "baseline_failed" and "different inputs" in bad["arms"]["baseline"]["error"]


# -- one-shot validation window -------------------------------------------------

def _sig(seed):
    idx = pd.MultiIndex.from_product([pd.to_datetime(DAYS[136:191]), CODES[:6]], names=["datetime", "instrument"])
    return pd.DataFrame({"score": np.random.default_rng(seed).normal(size=len(idx))}, index=idx)


def _screened(cfg, reg, out, *, sufficient=True):
    conf = ex.workspace(cfg, out, reg, authorized_by="me")
    _sig(0).to_pickle(out / "pred_baseline.pkl")
    arms = {"baseline": ex.attempt(conf, "baseline", lambda: {})}
    for i, name in enumerate(("one", "two"), 1):
        def arm(i=i, name=name):
            _sig(i).to_pickle(out / f"pred_{name}.pkl")
            return {"screen": {"window": reg["screen_window"], "sufficient": sufficient,
                               "ranking": {"status": "ok"}, "denominators": {"ic_days": 20, "weeks": 3}}}
        arms[name] = ex.attempt(conf, name, arm)
    ex._dump(out / "report.json", {"status": "ok", "arms": arms, "validation": "not_opened"})
    return conf


@pytest.fixture
def lab(world, tmp_path, monkeypatch):
    cfg, reg = world
    reg = {**reg, "screen_window": [DAYS[140], DAYS[160]], "max_recoveries": 1}
    out = tmp_path / "lab"
    conf = _screened(cfg, reg, out)
    box = {"calls": [], "fail": None, "cfg": cfg, "reg": reg, "out": out, "conf": conf}

    def fake(conf, base, other, window, reg):
        box["calls"].append(list(window))
        if box["fail"]:
            box["fail"]()
        return {"window": list(window), "denominators": {"ic_days": 20, "weeks": 3}}

    monkeypatch.setattr(ex, "compare", fake)
    return box


def _boom():
    raise OSError("quotes down")


def _select(lab, arm="one"):
    return ex.select_arm(lab["conf"], lab["reg"], arm, basis="best screen IC", by="me")


def _open(lab, arm="one", **kw):
    return ex.open_validation(kw.pop("conf", lab["conf"]), kw.pop("reg", lab["reg"]), arm, **kw)


def test_failed_validation_cannot_be_reopened_with_another_arm(lab):
    _select(lab)
    lab["fail"] = _boom
    with pytest.raises(OSError):
        _open(lab)
    lab["fail"] = None
    with pytest.raises(ex.ExperimentError, match="already used"):
        _open(lab, "two")
    assert len(lab["calls"]) == 1


def test_validation_needs_one_registered_passing_arm(lab, tmp_path):
    with pytest.raises(ex.ExperimentError, match="no arm registered"):
        _open(lab)
    with pytest.raises(ex.ExperimentError, match="basis"):
        ex.select_arm(lab["conf"], lab["reg"], "one", basis=" ", by="me")
    with pytest.raises(ex.ExperimentError, match="screen"):
        _select(lab, "baseline")
    sel = _select(lab)
    assert ex.validation_state(lab["conf"])["state"] == "registered"
    for k in ("experiment_id", "basis", "candidate_sha256", "baseline_sha256", "config_digest", "data_version",
              "trading", "label", "screen_window", "validation_window"):
        assert sel[k], k
    with pytest.raises(ex.ExperimentError, match="already registered"):
        _select(lab, "two")
    with pytest.raises(ex.ExperimentError, match="registered arm"):
        _open(lab, "two")
    assert not lab["calls"]
    res = _open(lab)
    st = ex.validation_state(lab["conf"])
    assert st["state"] == "done" and res["attempt_id"] == st["attempt_id"]
    assert [e["state"] for e in st["events"]] == ["registered", "started", "done"]
    assert json.loads((lab["out"] / "validation.json").read_text())["attempt_id"] == st["attempt_id"]
    with pytest.raises(ex.ExperimentError, match="already used"):
        _open(lab)
    with pytest.raises(ex.ExperimentError, match="already used"):
        _open(lab, recover={"by": "me", "reason": "again"})
    assert len(lab["calls"]) == 1


def test_selection_refuses_weak_screens_overlap_and_swapped_inputs(world, tmp_path):
    cfg, reg = world
    good = {**reg, "screen_window": [DAYS[140], DAYS[160]]}
    weak = _screened(cfg, good, tmp_path / "weak", sufficient=False)
    with pytest.raises(ex.ExperimentError, match="screen"):
        ex.select_arm(weak, good, "one", basis="b", by="me")
    near = {**reg, "screen_window": [DAYS[140], DAYS[165]]}
    conf = _screened(cfg, near, tmp_path / "near")
    with pytest.raises(ex.ExperimentError, match="purge"):
        ex.select_arm(conf, near, "one", basis="b", by="me")
    conf = _screened(cfg, good, tmp_path / "swap")
    _sig(9).to_pickle(tmp_path / "swap" / "pred_one.pkl")
    with pytest.raises(ex.ExperimentError, match="changed"):
        ex.select_arm(conf, good, "one", basis="b", by="me")


@pytest.mark.parametrize("change", ["arm", "file", "baseline", "dates", "fees", "config", "data", "registration"])
@pytest.mark.parametrize("when", ["before", "after_failure"])
def test_changed_inputs_never_reach_validation(lab, monkeypatch, change, when):
    from app.services import order_rules

    _select(lab)
    kw = {}
    if when == "after_failure":
        lab["fail"] = _boom
        with pytest.raises(OSError):
            _open(lab)
        lab["fail"] = None
        kw["recover"] = {"by": "me", "reason": "retry"}
    st = ex.validation_state(lab["conf"])
    n, first = len(lab["calls"]), st["events"]
    out, arm = lab["out"], "one"
    if change == "arm":
        arm = "two"
    elif change == "file":
        _sig(9).to_pickle(out / "pred_one.pkl")
    elif change == "baseline":
        _sig(9).to_pickle(out / "pred_baseline.pkl")
    elif change == "dates":
        kw["reg"] = {**lab["reg"], "validation_window": [DAYS[167], DAYS[190]]}
    elif change == "fees":
        monkeypatch.setattr(order_rules, "BUY_FEE_RATE", 0.5)
    elif change == "config":
        lab["conf"]["market"]["exclude_prefixes"] = ["600"]
    elif change == "data":
        f = Path(lab["conf"]["paths"]["provider_uri"]) / "instruments" / "csi300.txt"
        f.write_text(f.read_text() + f"SH600099\t{DAYS[0]}\t{DAYS[-1]}\n")
    else:
        f = out / "registration.json"
        f.write_text(json.dumps({**json.loads(f.read_text()), "validation_window": [DAYS[167], DAYS[190]]}))
        kw["reg"] = {**lab["reg"], "validation_window": [DAYS[167], DAYS[190]]}
    with pytest.raises(ex.ExperimentError):
        _open(lab, arm, **kw)
    assert len(lab["calls"]) == n
    assert ex._events(Path(st["ledger"]))[:len(first)] == first


def test_recovery_is_explicit_bounded_and_traceable(lab):
    _select(lab)
    lab["fail"] = _boom
    with pytest.raises(OSError):
        _open(lab)
    first = ex.validation_state(lab["conf"])
    assert first["state"] == "failed" and "quotes down" in first["events"][-1]["error"]
    lab["fail"] = None
    with pytest.raises(ex.ExperimentError, match="already used"):
        _open(lab)
    with pytest.raises(ex.ExperimentError, match="reason"):
        _open(lab, recover={"by": "me", "reason": ""})
    res = _open(lab, recover={"by": "me", "reason": "quote store repaired"})
    st = ex.validation_state(lab["conf"])
    assert res["recovered_from"] == first["attempt_id"] and res["attempt_id"] != first["attempt_id"]
    assert [e["state"] for e in st["events"]] == ["registered", "started", "failed", "started", "done"]
    assert st["events"][3]["recovery_reason"] == "quote store repaired"


def test_recovery_is_off_unless_registered(world, tmp_path, monkeypatch):
    cfg, reg = world
    reg = {**reg, "screen_window": [DAYS[140], DAYS[160]]}
    conf = _screened(cfg, reg, tmp_path / "strict")
    ex.select_arm(conf, reg, "one", basis="b", by="me")
    monkeypatch.setattr(ex, "compare", lambda *a: _boom())
    with pytest.raises(OSError):
        ex.open_validation(conf, reg, "one")
    with pytest.raises(ex.ExperimentError, match="recover"):
        ex.open_validation(conf, reg, "one", recover={"by": "me", "reason": "x"})


def test_failed_result_write_keeps_the_window_used(lab, monkeypatch):
    _select(lab)
    real = ex._dump

    def broken(path, obj):
        if path.name == "validation.json":
            raise OSError("disk full")
        real(path, obj)

    with monkeypatch.context() as m:
        m.setattr(ex, "_dump", broken)
        with pytest.raises(OSError):
            _open(lab)
    st = ex.validation_state(lab["conf"])
    assert st["state"] == "failed" and st["events"][-1]["stage"] == "write_result"
    with pytest.raises(ex.ExperimentError, match="already used"):
        _open(lab)
    assert len(lab["calls"]) == 1


def _child(fn):
    import multiprocessing as mp

    p = mp.get_context("fork").Process(target=fn)
    p.start()
    return p


def test_killed_process_leaves_an_interrupted_attempt(lab):
    import os

    _select(lab)
    lab["fail"] = lambda: os._exit(9)
    p = _child(lambda: _open(lab))
    p.join(30)
    assert p.exitcode == 9
    lab["fail"] = None
    with pytest.raises(ex.ExperimentError, match="already used"):
        _open(lab)
    st = ex.validation_state(lab["conf"])
    assert st["state"] == "interrupted" and not lab["calls"]
    res = _open(lab, recover={"by": "me", "reason": "host rebooted"})
    assert res["recovered_from"] == st["attempt_id"]


def test_two_processes_enter_validation_once(lab, tmp_path):
    import os
    import time

    _select(lab)
    log = tmp_path / "calls"

    def slow():
        with log.open("a") as f:
            f.write(f"{os.getpid()}\n")
        time.sleep(1)

    lab["fail"] = slow

    def go():
        try:
            _open(lab)
        except ex.ExperimentError:
            os._exit(3)

    ps = [_child(go), _child(go)]
    for p in ps:
        p.join(30)
    assert sorted(p.exitcode for p in ps) == [0, 3] and len(log.read_text().splitlines()) == 1


def _moved(conf, out):
    import copy

    c = copy.deepcopy(conf)
    for k in ("signal_dir", "report_dir", "state_dir"):
        c["paths"][k] = str(out / k)
    return c


def test_copied_or_recreated_workspace_stays_used(lab, tmp_path):
    import shutil

    _select(lab)
    shutil.copytree(lab["out"], tmp_path / "early")
    lab["fail"] = _boom
    with pytest.raises(OSError):
        _open(lab)
    lab["fail"] = None
    shutil.copytree(lab["out"], tmp_path / "late")
    for f in (tmp_path / "late").glob("validation*"):
        f.unlink()
    for name in ("early", "late"):
        with pytest.raises(ex.ExperimentError):
            _open(lab, conf=_moved(lab["conf"], tmp_path / name))
    again = _screened(lab["cfg"], lab["reg"], tmp_path / "elsewhere" / "again")
    with pytest.raises(ex.ExperimentError, match="already"):
        ex.select_arm(again, lab["reg"], "two", basis="b", by="me")
    with pytest.raises(ex.ExperimentError):
        _open(lab, "two", conf=again)
    assert len(lab["calls"]) == 1


def test_legacy_started_marker_counts_as_used(lab):
    (lab["out"] / "validation.started.json").write_text('{"arm": "one", "status": "failed"}')
    with pytest.raises(ex.ExperimentError, match="already used"):
        _open(lab, "two")
    assert not lab["calls"]
