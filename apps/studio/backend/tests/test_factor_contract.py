import json
from pathlib import Path

import pytest
import yaml

from app.services.production import factor_gate
from app.services.production.evolve import auto_promote_factors
from app.services.production.factor_contract import FactorRejected, validate_factor
from app.services.production.factor_promote import load_extra_features, load_promoted, promote_accepted_factors
from app.services.production.handlers import Alpha158Promoted
from app.services.production.rdagent_import import merge_into_candidates


def _cfg(tmp_path):
    state = tmp_path / "state"
    state.mkdir()
    (tmp_path / "reports").mkdir()
    for sub, f, t in (("calendars", "day.txt", "2026-12-28\n"), ("instruments", "csi300.txt", "SH600000\t2026-01-01\t2026-12-28\n")):
        (tmp_path / "cn" / sub).mkdir(parents=True)
        (tmp_path / "cn" / sub / f).write_text(t)
    return {
        "paths": {"state_dir": str(state), "report_dir": str(tmp_path / "reports"),
                  "signal_dir": str(tmp_path / "signals"), "provider_uri": str(tmp_path / "cn"),
                  "factor_candidates": str(tmp_path / "cands.yaml")},
        "label": {"expression": "Ref($close, -5) / Ref($close, -1) - 1"},
        "market": {"instruments": "csi300"},
        "capabilities": {"factor_promote": {"enabled": True, "use_promoted_handler": True}},
        "evolution": {"enabled": True, "auto_factor_promote": True},
    }


def _accept(cfg, rows):
    (Path(cfg["paths"]["state_dir"]) / "accepted_factors.json").write_text(
        json.dumps([{"passed": True, **r} for r in rows]))


@pytest.mark.parametrize("expr", ["Ref($close,-1)", "Ref(Mean($close,5),-1)", "Mean(Ref($close, -2), 5)/$open",
                                  "Delta($close, -1)", "If(Ref($close,-1)>0, $close, $open)"])
def test_future_dependencies_are_rejected(expr):
    with pytest.raises(FactorRejected, match="lookahead_ref_negative"):
        validate_factor(expr)


@pytest.mark.parametrize("expr,reason", [
    ("Magic($close, 5)", "unknown_operator:Magic"),
    ("$close.__class__", "unsupported_syntax"),
    ("__import__('os')", "unsupported_syntax:characters"),
    ("'x'+$close", "unsupported_syntax:characters"),
    ("Mean($close, 0)", "invalid_window:Mean"),
    ("$secret+1", "unknown_field"),
    ("1+2", "invalid_expression"),
])
def test_unprovable_expressions_report_a_reason(expr, reason):
    with pytest.raises(FactorRejected, match=reason):
        validate_factor(expr)


def test_identity_follows_expression_not_spelling():
    a = validate_factor("Mean($close, 20)/Ref($close, 1)")
    b = validate_factor("Div(Mean($close,20), Ref($close,1))")
    c = validate_factor("Mean($close, 60)/Ref($close, 1)")
    assert a.factor_id == b.factor_id != c.factor_id
    assert a.fields == ("close",) and c.lookback == 59


def test_every_admission_path_uses_the_same_check(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    bad = {"name": "peek", "expression": "Ref(Mean($close,5),-1)"}
    good = {"name": "ma5", "expression": "$close/Mean($close,5)"}
    merged = merge_into_candidates([bad, good], cfg)
    assert merged["added"] == ["ma5"] and merged["rejected"][0]["reason"] == "lookahead_ref_negative"

    seen = []
    monkeypatch.setattr(factor_gate, "_eval_one_factor",
                        lambda **k: seen.append(k["name"]) or {"name": k["name"], "expression": k["expression"],
                                                               "passed": True})
    Path(cfg["paths"]["factor_candidates"]).write_text(yaml.safe_dump({"factors": [bad, good]}))
    out = factor_gate.run_factor_gates(cfg)
    assert seen == ["ma5"] and out["rejected"][0]["reason"] == "lookahead_ref_negative"
    assert out["accepted"][0]["factor_id"] == validate_factor(good["expression"]).factor_id

    _accept(cfg, [bad])
    assert promote_accepted_factors(cfg, all_accepted=True)["skipped"][0]["reason"] == "lookahead_ref_negative"
    (Path(cfg["paths"]["state_dir"]) / "promoted_factors.yaml").write_text(yaml.safe_dump({"factors": [bad, good]}))
    assert [f["name"] for f in load_extra_features(cfg)] == ["ma5"]
    with pytest.raises(FactorRejected):
        load_extra_features(cfg, names=["peek"])
    with pytest.raises(FactorRejected):
        Alpha158Promoted(extra_features=[bad])
    with pytest.raises(ValueError, match="duplicate"):
        Alpha158Promoted(extra_features=[good, good])


def test_same_name_different_window_never_overwrites(tmp_path):
    cfg = _cfg(tmp_path)
    _accept(cfg, [{"name": "m", "expression": "Mean($close,20)"}])
    assert promote_accepted_factors(cfg, all_accepted=True)["added"] == ["m"]
    before = (Path(cfg["paths"]["state_dir"]) / "promoted_factors.yaml").read_text()
    _accept(cfg, [{"name": "m", "expression": "Mean($close,60)"}, {"name": "alias", "expression": "Mean( $close, 20 )"}])
    res = promote_accepted_factors(cfg, all_accepted=True)
    assert [s["reason"] for s in res["skipped"]] == ["name_conflict", "already_promoted"]
    assert (Path(cfg["paths"]["state_dir"]) / "promoted_factors.yaml").read_text() == before
    entry = load_promoted(cfg)["factors"][0]
    assert entry["factor_id"] == validate_factor("Mean($close,20)").factor_id and entry["lookback"] == 19

    entry["expression"] = "Mean($close,60)"
    (Path(cfg["paths"]["state_dir"]) / "promoted_factors.yaml").write_text(yaml.safe_dump({"factors": [entry]}))
    assert load_extra_features(cfg) == []
    with pytest.raises(FactorRejected, match="identity_mismatch"):
        load_extra_features(cfg, names=["m"])


def test_auto_promotion_only_queues_for_review(tmp_path):
    cfg = _cfg(tmp_path)
    _accept(cfg, [{"name": "m", "expression": "Mean($close,20)"},
                  {"name": "ind", "expression": None, "family": "industry_relative"}])
    out = auto_promote_factors(cfg)
    assert out["pending_review"] == ["m"] and load_promoted(cfg)["factors"] == []
    res = promote_accepted_factors(cfg, names=["ind"])
    assert res["skipped"][0]["reason"].startswith("research_only")


def test_canonical_form_matches_qlib_parser():
    from qlib.data.expression_parser import parse_expression
    from qlib.data.ops import Operators, OpsList

    from app.services.production.industry_factors import QLIB_MICROSTRUCTURE_CANDIDATES

    added = [o for o in OpsList if not hasattr(Operators, getattr(o, "__name__", ""))]
    if added:
        Operators.register(added)
    exprs = [c["expression"] for c in QLIB_MICROSTRUCTURE_CANDIDATES]
    exprs += ["($close+1)*(2 - $open)", "If($close>1, $open, 0)", "EMA($close, 0.5)", "Quantile($close, 10, 0.8)"]
    for e in exprs:
        assert str(parse_expression(e)) == validate_factor(e).canonical


def _factor_world(n_days=252, n_codes=60):
    import numpy as np
    import pandas as pd

    from app.services.production.universe import ExecutionScope

    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-01-01", periods=n_days)]
    codes = [f"SH6{i:05d}" for i in range(n_codes)]
    scope = ExecutionScope("csi800", {c: [(days[0], days[-1])] for c in codes}, {"market": {}})
    idx = pd.MultiIndex.from_product([pd.to_datetime(days), codes], names=["datetime", "instrument"])
    rng = np.random.default_rng(0)
    x = rng.normal(size=len(idx))
    return days, codes, scope, pd.DataFrame({"factor": x, "label": x + rng.normal(size=len(idx))}, index=idx)


def test_missing_sessions_stay_in_the_coverage_denominator():
    import pandas as pd

    days, _, scope, feat = _factor_world()
    part = feat[feat.index.get_level_values("datetime").isin(pd.to_datetime(days[:30]))]
    out = factor_gate.score_factor(part, days, scope, {})
    assert out["coverage"] == pytest.approx(30 / 252) and round(out["coverage"] * 100, 2) == 11.90
    assert out["failed_gates"] == ["coverage"] and not out["passed"]
    assert out["day_failures"] == {"factor_missing": 222} and len(out["daily"]) == 252
    full = factor_gate.score_factor(feat, days, scope, {})
    assert full["coverage"] == 1.0 and full["passed"]


def test_label_gaps_and_suspension_are_counted_per_session():
    days, codes, scope, feat = _factor_world(5)
    feat = feat.copy()
    feat.loc[days[0], "label"] = float("nan")
    out = factor_gate.score_factor(feat, days, scope, {}, suspensions={days[1]: set(codes[:20])})
    assert out["daily"][0]["factor"] == 60 and out["daily"][0]["reason"] == "label_missing"
    assert out["daily"][1]["expected"] == 40 and out["daily"][1]["both"] == 40


def test_unknown_data_version_blocks_factor_admission(tmp_path):
    cfg = _cfg(tmp_path)
    cfg["paths"]["provider_uri"] = str(tmp_path / "none")
    Path(cfg["paths"]["factor_candidates"]).write_text(yaml.safe_dump({"factors": [{"name": "m", "expression": "Mean($close,5)"}]}))
    out = factor_gate.run_factor_gates(cfg)
    assert out["accepted"] == [] and out["rejected"][0]["reason"] == "data_version_unknown"


def test_exposure_reports_rank_correlation():
    import numpy as np
    import pandas as pd

    from app.services.production.factor_gate import exposure

    idx = pd.MultiIndex.from_product([pd.bdate_range("2026-01-01", periods=3), range(30)],
                                     names=["datetime", "instrument"])
    x = np.tile(np.arange(30.0), 3)
    out = exposure(pd.DataFrame({"factor": x, "liq": -x}, index=idx), ["liq"])
    assert out["rank_corr"]["liq"] == -1.0 and out["unmeasured"]
