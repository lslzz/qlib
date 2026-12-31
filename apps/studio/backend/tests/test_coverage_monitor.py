"""R3-05: shared coverage diagnostics for daily update, re-prediction and final publish."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from app.services.production import admission, online
from app.services.production import candidates as cand
from app.services.production import publication as pub
from app.services.production.config import ConfigError, coverage_floors
from app.services.production.fitted_state import FittedStateError
from app.services.production.train_ensemble import combine_ensemble
from app.services.production.universe import ExecutionScope
from test_data_audit import _edit, _write_bin

DAYS = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-09-01", periods=40)]
CODES = [f"SH60{i:04d}" for i in range(400)]
MON = {"warn_floor": 0.985, "reference": 0.99, "lookback": 20, "min_history": 10, "baseline": "median",
       "warn_drop": 0.005, "block_drop": 0.01, "cold_start": "warn", "max_missing_held": 0,
       "max_missing_watch": 0, "industry_max_share": 0.3, "industry_min_missing": 3, "persistent_gaps": "warn"}


def frame(drop=(), days=DAYS, seed=0, hist=()):
    idx = pd.MultiIndex.from_product([pd.to_datetime(days), CODES], names=["datetime", "instrument"])
    f = pd.DataFrame({"score": np.random.default_rng(seed).normal(size=len(idx))}, index=idx)
    gone = [(pd.Timestamp(days[-1]), c) for c in drop] + [(pd.Timestamp(d), c) for d in days[:-1] for c in hist]
    return f.drop(index=gone)


@pytest.fixture()
def cfg(tmp_path, monkeypatch):
    root = tmp_path / "p"
    (root / "calendars").mkdir(parents=True)
    (root / "instruments").mkdir()
    (root / "calendars" / "day.txt").write_text("\n".join(DAYS))
    (root / "instruments" / "csi800.txt").write_text("".join(f"{c}\t{DAYS[0]}\t{DAYS[-1]}\n" for c in CODES))
    for c in CODES:
        for f, v in (("close", 10.0), ("volume", 1000.0), ("factor", 0.5)):
            _write_bin(root, c, f, 0, np.full(len(DAYS), v))
    for d in ("signals", "state"):
        (tmp_path / d).mkdir()
    (tmp_path / "state" / "industry_map.json").write_text(json.dumps(
        {"items": {c: {"l1": f"I{i // 10}", "l2": "x"} for i, c in enumerate(CODES)}}))
    monkeypatch.setattr(admission, "holdings", lambda: [CODES[399]])
    return {"paths": {"provider_uri": str(root), "signal_dir": str(tmp_path / "signals"),
                      "state_dir": str(tmp_path / "state")},
            "market": {"instruments": "csi800", "execution_instruments": "csi800"},
            "ensemble": {"min_member_coverage": 0.95, "min_pool_coverage": 0.98,
                         "coverage_monitor": copy.deepcopy(MON)}}


SPREAD = [CODES[i * 10] for i in range(30)]


def daily(cfg, pred, other=None):
    blend = {}
    members = {"a": pred, "b": frame(seed=1) if other is None else other}
    if other is None:
        members["b"] = members["b"].loc[pred.index]
    out = combine_ensemble(members, diagnostics=blend, scope=online.blend_scope(cfg, DAYS[-1]))
    online._check_coverage(cfg, blend, out)
    return out, blend


def test_sudden_drop_above_the_floor_is_blocked(cfg):
    with pytest.raises(pub.PublishError, match="relative_drop"):
        pub.publish_release(cfg, frame(SPREAD[:6]), {}, producer="online_update")
    assert pub.current_release_id(cfg) is None


def test_industry_concentration_is_blocked(cfg):
    with pytest.raises(pub.PublishError, match="industry_concentrated:I0"):
        pub.check_scores(cfg, frame(CODES[:4]), {})


def test_missing_holding_is_blocked(cfg):
    with pytest.raises(pub.PublishError, match="held_missing"):
        pub.check_scores(cfg, frame([CODES[399]]), {})


def test_normal_day_passes_and_is_recorded(cfg):
    out = pub.publish_release(cfg, frame(SPREAD[:1]), {}, producer="online_update")
    d = pub.open_current(cfg).meta["coverage_check"]
    assert d["verdict"] == "ok" and d["session"] == DAYS[-1] and d["relative"]["history_days"] == 20
    assert d["pool"] == {"expected": 400, "hit": 399, "coverage": 399 / 400}
    assert out["release_id"]


def test_warning_does_not_block(cfg):
    d = pub.check_scores(cfg, frame(SPREAD[:3]), {})
    assert d["verdict"] == "warn" and "relative_drop:pool" in d["warnings"]


def test_history_uses_only_past_qualified_days(cfg):
    from app.services.production import coverage_monitor as cm

    p = cm.params(cfg)
    hist = [{"day": d, "pool": 0.99, "board": 0.99} for d in DAYS[:20]]
    hist += [{"day": DAYS[20], "pool": 0.5, "board": 0.5}, {"day": DAYS[30], "pool": 1.0, "board": 1.0},
             {"day": DAYS[31], "pool": 1.0, "board": 1.0}]
    r = cm.relative(p, hist, DAYS[30], {"pool": 0.99, "board": 0.99})
    assert r["history_days"] == 20 and r["baseline"]["pool"] == 0.99 and r["through"] == DAYS[19]


@pytest.mark.parametrize("mode,verdict", [("warn", "warn"), ("block", "blocked")])
def test_cold_start(cfg, mode, verdict):
    from app.services.production import coverage_monitor as cm

    cfg["ensemble"]["coverage_monitor"]["cold_start"] = mode
    d = cm.diagnose(cfg, frame(days=DAYS[-3:]))
    assert d["verdict"] == verdict and "cold_start" in d["warnings"] + d["blocked"]


def test_watchlist_must_be_registered_beforehand(cfg):
    mon = cfg["ensemble"]["coverage_monitor"]
    mon["watchlist"] = {"codes": [CODES[5]], "registered_on": DAYS[0], "basis": "fixed list"}
    with pytest.raises(pub.PublishError, match="watch_missing"):
        pub.check_scores(cfg, frame([CODES[5]]), {})
    mon["watchlist"]["registered_on"] = DAYS[-1]
    with pytest.raises(pub.PublishError, match="watchlist_not_prior"):
        pub.check_scores(cfg, frame(), {})


def test_missing_causes_are_separated_and_stay_in_denominator(cfg):
    root = Path(cfg["paths"]["provider_uri"])
    a, b, c, d, e = SPREAD[:5]
    _edit(root, a, "volume", lambda x: x.__setitem__(-1, 0))
    _edit(root, b, "close", lambda x: x.__setitem__(-1, np.nan))
    _edit(root, c, "factor", lambda x: x.__setitem__(-1, np.nan))
    cfg["ensemble"]["coverage_monitor"].update(block_drop=0.05)
    m1, m2 = frame([a, b, c, e]), frame([a, b, c, e], seed=1)
    m1.loc[(pd.Timestamp(DAYS[-1]), d), "score"] = np.nan
    out, blend = daily(cfg, m1, m2)
    want = {a: "suspended", b: "quote_missing", c: "factor_anomaly", d: "model_nonfinite", e: "model_missing"}
    assert blend["coverage_check"]["causes"] == want
    assert blend["coverage_check"]["pool"]["expected"] == 400
    final = pub.check_scores(cfg, out, {"blend": blend})
    assert final == blend["coverage_check"]


def test_suspended_holding_is_excused(cfg):
    _edit(Path(cfg["paths"]["provider_uri"]), CODES[399], "volume", lambda x: x.__setitem__(-1, 0))
    assert pub.check_scores(cfg, frame([CODES[399]]), {})["verdict"] == "ok"


def test_persistent_gap_warns_but_stays_counted(cfg):
    f = frame([CODES[399]], hist=[CODES[399]])
    d = pub.check_scores(cfg, f, {})
    assert d["verdict"] == "warn" and d["persistent_gaps"] == [CODES[399]] and d["pool"]["hit"] == 399
    cfg["ensemble"]["coverage_monitor"]["persistent_gaps"] = "block"
    with pytest.raises(pub.PublishError, match="held_missing"):
        pub.check_scores(cfg, f, {})


def test_unknown_holdings_or_industry_block(cfg, monkeypatch):
    (Path(cfg["paths"]["state_dir"]) / "industry_map.json").unlink()
    with pytest.raises(pub.PublishError, match="industry_unknown"):
        pub.check_scores(cfg, frame(), {})
    monkeypatch.setattr(admission, "holdings", lambda: None)
    with pytest.raises(pub.PublishError, match="holdings_unknown"):
        pub.check_scores(cfg, frame(), {})


@pytest.mark.parametrize("drop", [SPREAD[:1], SPREAD[:3], SPREAD[:6], CODES[:4], SPREAD[:12]])
def test_three_paths_agree(cfg, monkeypatch, tmp_path, drop):
    from app.services.production import common

    pred = frame(drop)
    seen = []
    real = online._check_coverage

    def spy(c, blend, out=None):
        try:
            real(c, blend, out)
        finally:
            seen.append(blend.get("coverage_check"))

    monkeypatch.setattr(online, "_check_coverage", spy)
    monkeypatch.setattr(common, "ensure_qlib", lambda c: None)
    monkeypatch.setattr(online, "_predict_live_members", lambda *a: ({"a": pred}, {}, None, {}))
    monkeypatch.setattr(cand, "model_version", lambda d: "m")
    results = []
    for call in (lambda: daily(cfg, pred),
                 lambda: cand._predict(cfg, {"path": tmp_path, "meta": {},
                                             "manifest": {"owns_models": True, "model_version": "m"}}, DAYS[-1]),
                 lambda: pub.publish_release(cfg, pred, {}, producer="online_update")):
        try:
            r = call()
            results.append("ok")
        except (FittedStateError, pub.PublishError):
            results.append("blocked")
    assert len(set(results)) == 1
    if results[0] == "ok":
        assert seen[0] == seen[1] == r["coverage_check"]
    elif len(drop) < 8:
        assert seen[0] == seen[1] and seen[0]["verdict"] == "blocked"


def test_forged_member_causes_cannot_unblock(cfg):
    fake = {"coverage_check": {"verdict": "ok", "causes": {CODES[399]: "suspended"}}}
    with pytest.raises(pub.PublishError, match="held_missing"):
        pub.check_scores(cfg, frame([CODES[399]]), {"blend": fake})


@pytest.mark.parametrize("change", [{"lookback": 0}, {"min_history": 30}, {"warn_drop": 0.02},
                                    {"block_drop": float("nan")}, {"baseline": "max"}, {"cold_start": "pass"},
                                    {"warn_floor": 0.97}, {"extra": 1}, {"max_missing_held": -1},
                                    {"industry_max_share": 0}])
def test_invalid_parameters_are_refused(cfg, change):
    cfg["ensemble"]["coverage_monitor"].update(change)
    with pytest.raises(ConfigError):
        coverage_floors(cfg)


def test_monitor_needs_every_parameter_and_a_pool_floor(cfg):
    del cfg["ensemble"]["coverage_monitor"]["lookback"]
    with pytest.raises(ConfigError, match="lookback"):
        coverage_floors(cfg)
    cfg["ensemble"]["coverage_monitor"] = dict(MON)
    del cfg["ensemble"]["min_pool_coverage"]
    with pytest.raises(ConfigError, match="min_pool_coverage"):
        coverage_floors(cfg)


def test_production_config_keeps_the_floor_unset():
    raw = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs/production/pipeline.yaml").read_text())
    assert coverage_floors(raw) == {"min_member_coverage": 0.95, "min_pool_coverage": None}
    assert "coverage_monitor" not in raw["ensemble"]


def test_live_directory_requires_approved_parameters(cfg, monkeypatch, tmp_path):
    from app.core import config
    from app.services.production import coverage_monitor as cm

    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    cfg["paths"]["signal_dir"] = str(tmp_path / "storage/production/signals")
    with pytest.raises(ConfigError, match="coverage_approval"):
        coverage_floors(cfg)
    cfg["ensemble"]["coverage_approval"] = {"approved_by": "owner", "approved_at": "2026-12-31",
                                            "evidence": "review", "params_sha256": cm.params_digest(cfg)}
    assert coverage_floors(cfg)["min_pool_coverage"] == 0.98
    cfg["ensemble"]["min_pool_coverage"] = 0.97
    with pytest.raises(ConfigError, match="coverage_approval"):
        coverage_floors(cfg)


def test_without_monitor_behaviour_is_unchanged(cfg):
    del cfg["ensemble"]["coverage_monitor"]
    assert pub.check_scores(cfg, frame(SPREAD[:6]), {}) is None
    assert ExecutionScope.from_cfg(cfg).verified


@pytest.mark.parametrize("gap", ["suspension", "skipped_day"])
def test_new_holding_fault_is_not_persistent(cfg, gap):
    days = DAYS
    if gap == "suspension":
        _edit(Path(cfg["paths"]["provider_uri"]), CODES[399], "volume", lambda x: x.__setitem__(-2, 0))
    else:
        days = DAYS[:-2] + DAYS[-1:]
    with pytest.raises(pub.PublishError, match="held_missing"):
        pub.check_scores(cfg, frame([CODES[399]], days=days, hist=[CODES[399]]), {})


def test_industry_loss_hidden_by_partial_map(cfg):
    cfg["ensemble"]["coverage_monitor"]["block_drop"] = 0.015
    path = Path(cfg["paths"]["state_dir"]) / "industry_map.json"
    mapping = json.loads(path.read_text())
    for code in CODES[:4]:
        del mapping["items"][code]
    path.write_text(json.dumps(mapping))
    with pytest.raises(pub.PublishError, match="industry_unknown"):
        pub.check_scores(cfg, frame(CODES[:4]), {})


def test_all_nonfinite_today_does_not_reuse_yesterday(cfg):
    from app.services.production import coverage_monitor as cm
    pred = frame()
    pred.loc[pd.Timestamp(DAYS[-1]), "score"] = np.nan
    result = cm.diagnose(cfg, pred)
    assert result["session"] == DAYS[-1]
    assert result["verdict"] == "blocked" and result["pool"]["hit"] == 0


def test_carried_faults_match_online_diagnosis(cfg):
    from app.services.production import coverage_monitor as cm

    pred = frame([CODES[399]], hist=[CODES[399]])
    online = cm.diagnose(cfg, pred)
    p = cm.params(cfg)
    root = Path(cfg["paths"]["provider_uri"])
    cal = (root / "calendars" / "day.txt").read_text().split()
    pool = set(CODES)
    missing = [CODES[399]]
    causes = cm.classify(root, cal.index(DAYS[-1]), missing)
    carried = cm.carried_faults(
        p, root, cal, DAYS[-1], frame_previous=DAYS[-2], previous_pool=pool,
        previous_scored=pool - {CODES[399]}, missing=missing, causes=causes)
    assert carried == set(online["persistent_gaps"]) == {CODES[399]}
    assert online["verdict"] == "warn"


def test_changed_cause_is_not_carried(cfg):
    from app.services.production import coverage_monitor as cm

    root = Path(cfg["paths"]["provider_uri"])
    _edit(root, CODES[399], "close", lambda x: x.__setitem__(-2, np.nan))
    _edit(root, CODES[399], "factor", lambda x: x.__setitem__(-1, np.nan))
    with pytest.raises(pub.PublishError, match="held_missing"):
        pub.check_scores(cfg, frame([CODES[399]], hist=[CODES[399]]), {})
    d = cm.diagnose(cfg, frame([CODES[399]], hist=[CODES[399]]))
    assert d["persistent_gaps"] == [] and d["causes"][CODES[399]] == "factor_anomaly"


def test_skipped_session_is_not_carried(cfg):
    from app.services.production import coverage_monitor as cm

    p = cm.params(cfg)
    root = Path(cfg["paths"]["provider_uri"])
    cal = (root / "calendars" / "day.txt").read_text().split()
    missing = [CODES[399]]
    causes = cm.classify(root, cal.index(DAYS[-1]), missing)
    carried = cm.carried_faults(
        p, root, cal, DAYS[-1], frame_previous=DAYS[-3], previous_pool=set(CODES),
        previous_scored=set(CODES) - {CODES[399]}, missing=missing, causes=causes)
    assert carried == set()
