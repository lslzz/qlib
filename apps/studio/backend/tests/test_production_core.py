"""Unit tests for core production ensemble, dual-window gating, factor promote, and portfolio refresh."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml


def _make_panel(dates: list[str], insts: list[str], values: list[list[float]]) -> pd.DataFrame:
    rows = []
    for d_i, dt in enumerate(dates):
        for s_i, inst in enumerate(insts):
            rows.append((pd.Timestamp(dt), inst, float(values[d_i][s_i])))
    idx = pd.MultiIndex.from_tuples([(r[0], r[1]) for r in rows], names=["datetime", "instrument"])
    return pd.DataFrame({"score": [r[2] for r in rows]}, index=idx)


def test_combine_ensemble_rank_gauss_is_outlier_robust_and_weighted():
    from app.services.production.train_ensemble import combine_ensemble

    dates = ["2026-01-02", "2026-01-05"]
    insts = ["SH600001", "SH600002", "SH600003", "SH600004"]
    # m1 has a massive outlier on SH600004, m2 reverses order slightly
    m1 = _make_panel(dates, insts, [[1.0, 2.0, 3.0, 10000.0], [4.0, 3.0, 2.0, 1.0]])
    m2 = _make_panel(dates, insts, [[10.0, 20.0, 30.0, 40.0], [40.0, 30.0, 20.0, 10.0]])

    out = combine_ensemble(
        {"m1": m1, "m2": m2},
        weights={"m1": 0.7, "m2": 0.3},
        norm="rank_gauss",
        ema_span=1,
    )
    day1 = out.loc[pd.Timestamp("2026-01-02"), "score"]
    # Rank order preserved and bounded despite 10000x outlier
    assert day1["SH600004"] > day1["SH600003"] > day1["SH600002"] > day1["SH600001"]
    assert day1.abs().max() < 3.5


def test_combine_ensemble_ema_is_strictly_causal():
    """Mutating future day T+2 must not change day T or T+1 blended scores."""
    from app.services.production.train_ensemble import combine_ensemble

    dates = ["2026-01-02", "2026-01-05", "2026-01-06"]
    insts = ["SH600001", "SH600002", "SH600003", "SH600004"]
    p_a = _make_panel(dates, insts, [[1, 2, 3, 4], [2, 1, 4, 3], [4, 3, 2, 1]])
    p_b = _make_panel(dates, insts, [[1, 2, 3, 4], [2, 1, 4, 3], [100, -50, 999, -999]])

    out_a = combine_ensemble({"m1": p_a}, norm="rank_gauss", ema_span=2)
    out_b = combine_ensemble({"m1": p_b}, norm="rank_gauss", ema_span=2)

    for dt in ("2026-01-02", "2026-01-05"):
        s_a = out_a.loc[pd.Timestamp(dt), "score"]
        s_b = out_b.loc[pd.Timestamp(dt), "score"]
        np.testing.assert_allclose(s_a.to_numpy(), s_b.to_numpy(), atol=1e-12)


def test_gate_promote_requires_short_lift_and_long_stability():
    from app.services.production.evolve import gate_criteria, gate_promote

    evo = {
        "promote_min_ic_lift": 0.001,
        "promote_min_icir_lift": -0.02,
        "promote_long_max_icir_drop": 0.02,
        "promote_long_max_ic_drop": 0.003,
    }
    ev = lambda ic, ir: {"ic_main_board": {"ic_mean": ic, "icir": ir}}
    steady = dict(champion_long_ev=ev(0.05, 0.30), challenger_long_ev=ev(0.05, 0.29))

    ok, reason = gate_promote(ev(0.050, 0.30), ev(0.055, 0.29), evo, **steady)
    assert ok is True and "ic_lift=" in reason
    crit = {c["name"]: c for c in gate_criteria(ev(0.050, 0.30), ev(0.055, 0.29), evo, **steady)}
    assert crit["icir_lift"]["kind"] == "noninferiority" and crit["ic_lift"]["kind"] == "improvement"
    assert crit["ic_lift"]["result"] == "pass" and crit["ic_lift"]["threshold"] == 0.001

    # Short win with a broken long window is rejected.
    ok, reason = gate_promote(ev(0.050, 0.30), ev(0.060, 0.40), evo,
                              champion_long_ev=ev(0.068, 0.42), challenger_long_ev=ev(0.050, 0.30))
    assert ok is False and reason.startswith("reject:long_ic_lift,long_icir_lift")

    # A strong long window is no alternate pass for a weak short window.
    ok, reason = gate_promote(ev(0.080, 0.35), ev(0.079, 0.40), evo,
                              champion_long_ev=ev(0.065, 0.38), challenger_long_ev=ev(0.064, 0.43))
    assert ok is False and reason.startswith("reject:ic_lift")

    assert gate_promote(ev(0.050, 0.30), ev(0.055, 0.31), evo) == (False, "pending:long_window_missing")


def test_factor_promote_skips_parked_and_lookahead(tmp_path: Path):
    from app.services.production.factor_promote import promote_accepted_factors

    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True)
    cfg = {
        "paths": {"state_dir": str(state_dir), "signal_dir": str(tmp_path / "signals")},
        "capabilities": {"factor_promote": {"enabled": True, "use_promoted_handler": True}},
    }

    promoted_yaml = state_dir / "promoted_factors.yaml"
    promoted_yaml.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "factors": [{"name": "neg_turn_z", "expression": "0-$volume"}],
                "parked": ["neg_turn_z_10"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    accepted = [
        {"name": "neg_turn_z_10", "expression": "0-Mean($volume, 10)", "passed": True, "ic_mean": 0.02, "icir": 0.2},
        {"name": "bad_future", "expression": "Ref($close, -1)/$close - 1", "passed": True, "ic_mean": 0.9, "icir": 9.0},
        {"name": "good_new_fac", "expression": "Mean($close, 5)/Mean($close, 20)-1", "passed": True, "ic_mean": 0.03, "icir": 0.25},
    ]
    (state_dir / "accepted_factors.json").write_text(json.dumps(accepted), encoding="utf-8")

    res = promote_accepted_factors(cfg, all_accepted=True)
    assert res["ok"] is True
    assert res["added"] == ["good_new_fac"]
    skipped_map = {s["name"]: s["reason"] for s in res["skipped"]}
    assert skipped_map["neg_turn_z_10"] == "parked"
    assert skipped_map["bad_future"] == "lookahead_ref_negative"


def test_refresh_portfolio_if_stale_triggers_incremental_when_signal_advances(tmp_path: Path, monkeypatch):
    from app.services.production import portfolio_run

    state_dir = tmp_path / "state"
    signal_dir = tmp_path / "signals"
    state_dir.mkdir(parents=True)
    signal_dir.mkdir(parents=True)
    cfg = {"paths": {"state_dir": str(state_dir), "signal_dir": str(signal_dir)}}

    today = datetime.now().strftime("%Y-%m-%d")
    (state_dir / "last_portfolio.json").write_text(
        json.dumps({"finished_at": f"{today} 09:00:00", "topk_dropout": {
            "end": "2026-12-15", "backtest_protocol": portfolio_run._BACKTEST_PROTOCOL}}),
        encoding="utf-8",
    )
    (signal_dir / "pred_latest.meta.json").write_text(
        json.dumps({"asof": "2026-12-17"}),
        encoding="utf-8",
    )

    called = {"topk": 0, "all": 0}
    monkeypatch.setattr(
        portfolio_run,
        "run_topk_dropout",
        lambda c: (called.__setitem__("topk", called["topk"] + 1) or {"ok": True, "end": "2026-12-17",
                                                                    "backtest_protocol": portfolio_run._BACKTEST_PROTOCOL}),
    )
    monkeypatch.setattr(
        portfolio_run,
        "run_portfolio",
        lambda c, mode="all": (called.__setitem__("all", called["all"] + 1) or {"ok": True}),
    )

    # 1) Signal advanced past 12-15 -> incremental topk_dropout refresh runs
    res1 = portfolio_run.refresh_portfolio_if_stale(cfg, max_age_days=2)
    assert res1["mode"] == "topk_dropout_incremental"
    assert res1["end"] == "2026-12-17"
    assert called == {"topk": 1, "all": 0}

    # 2) Now last_portfolio end == 2026-12-17 == signal_asof -> skipped as fresh
    res2 = portfolio_run.refresh_portfolio_if_stale(cfg, max_age_days=2)
    assert res2.get("skipped") is True
    assert called == {"topk": 1, "all": 0}
