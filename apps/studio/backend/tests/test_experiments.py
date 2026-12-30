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
    reg = {"hypothesis": "h", "change": "c", "baseline": "b", "screen_window": [DAYS[140], DAYS[165]],
           "validation_window": [DAYS[166], DAYS[190]], "min_days": 5, "min_weeks": 1, "on_failure": "stop",
           "seed": 7}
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
    assert prof["score"]["planned_days"] == 26 and len(prof["layers"]) == 5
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
