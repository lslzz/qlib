"""Unit tests for prediction_tracker dedupe/backfill, leader ranking, and decision overview fallback."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import pandas as pd
import pytest


def test_prediction_tracker_idempotent_dedupe_and_initial_signal_freeze(tmp_path: Path, monkeypatch):
    from app.services import prediction_tracker as pt

    log_file = tmp_path / "prediction_log.jsonl"
    monkeypatch.setattr(pt, "_PATH", log_file)

    # First write: watchlist row
    n1 = pt.append_predictions(
        [{"asof": "2026-12-17", "instrument": "sh600183", "name": "生益科技", "stance": "BUY", "model_score": 2.91, "source": "watchlist"}]
    )
    assert n1 == 1

    # Second write (same day+stock): should NOT append duplicate; keeps initial stance/score, upgrades source to leader
    n2 = pt.append_predictions(
        [{"asof": "2026-12-17", "instrument": "SH600183", "name": "生益科技", "stance": "HOLD", "model_score": 1.10, "source": "leader"}]
    )
    assert n2 == 0

    rows = pt._read_all()
    assert len(rows) == 1
    assert rows[0]["instrument"] == "SH600183"
    assert rows[0]["stance"] == "BUY"
    assert rows[0]["model_score"] == pytest.approx(2.91)
    assert rows[0]["source"] == "leader"


def test_prediction_tracker_backfill_t1_t5_and_recomputes_outliers(tmp_path: Path, monkeypatch):
    import sys
    import types
    from app.services import prediction_tracker as pt

    log_file = tmp_path / "prediction_log.jsonl"
    monkeypatch.setattr(pt, "_PATH", log_file)

    # Seed 2 duplicate rows + 1 corrupted legacy outlier (+4487% 5d return)
    seed = [
        {"asof": "2026-12-01", "instrument": "SH600941", "name": "中国移动", "stance": "BUY", "actual_return_5d": 44.876},
        {"asof": "2026-12-01", "instrument": "SH600941", "name": "中国移动", "stance": "BUY"},
    ]
    pt._write_all(seed)

    # Mock qlib + D.features to return deterministic closes: T=100, T+1=99, T+2..T+5=102,103,104,105
    dates = pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07", "2026-12-08"])
    closes = [100.0, 99.0, 102.0, 103.0, 104.0, 105.0]
    idx = pd.MultiIndex.from_product([["SH600941"], dates], names=["instrument", "datetime"])
    mock_df = pd.DataFrame({"$close": closes}, index=idx)

    fake_qlib = types.ModuleType("qlib")
    fake_qlib.init = lambda **kwargs: None
    fake_const = types.ModuleType("qlib.constant")
    fake_const.REG_CN = "cn"
    fake_data = types.ModuleType("qlib.data")

    class _FakeD:
        @staticmethod
        def features(*args, **kwargs):
            return mock_df

    fake_data.D = _FakeD
    monkeypatch.setitem(sys.modules, "qlib", fake_qlib)
    monkeypatch.setitem(sys.modules, "qlib.constant", fake_const)
    monkeypatch.setitem(sys.modules, "qlib.data", fake_data)

    res = pt.backfill_prediction_outcomes()
    assert res["updated"] == 1
    assert res["filled_total"] == 1

    rows = pt._read_all()
    assert len(rows) == 1
    assert rows[0]["actual_return_1d"] == pytest.approx(-0.01, abs=1e-6)
    assert rows[0]["actual_return_5d"] == pytest.approx(0.05, abs=1e-6)
    assert rows[0]["actual_return_t1_t5"] == pytest.approx(105.0 / 99.0 - 1.0, abs=1e-6)

    stats = pt.learning_stats()
    assert stats["logged"] == 1
    assert stats["filled"] == 1
    assert stats["buy_n_1d"] == 1
    assert stats["buy_hit_rate_1d"] == 0.0
    assert stats["buy_n_t1_t5"] == 1
    assert stats["buy_hit_rate_t1_t5"] == 1.0
    assert "BUY次日" in stats["note"] and "T+1→T+5" in stats["note"]


def test_leader_service_weak_tape_preserves_top_model_and_penalizes_extremes(monkeypatch, tmp_path):
    from app.services import leader_service as ls
    from app.services.production import config as prod_cfg

    meta_path = tmp_path / "pred_latest.meta.json"
    meta_path.write_text(json.dumps({"asof": "2026-12-17"}), encoding="utf-8")
    monkeypatch.setattr(prod_cfg, "load_pipeline_config", lambda *a, **k: {"paths": {"signal_dir": str(tmp_path)}})
    monkeypatch.setattr(ls, "cache_get", lambda *a, **k: None)
    monkeypatch.setattr(ls, "cache_set", lambda *a, **k: None)
    monkeypatch.setattr(
        ls,
        "get_decision_overview",
        lambda *a, **k: {
            "run_id": "prod",
            "topk_asof": "2026-12-17",
            "topk": [],
            "warnings": [],
        },
    )
    from app.services import decision_service as ds

    monkeypatch.setattr(
        ds,
        "load_latest_day_scores",
        lambda *a, **k: {
            "run_id": "prod",
            "asof": "2026-12-17",
            "scores": {
                "SH600183": 2.91,  # strong top model pick, slightly above MA5 (+3.1%)
                "SZ002851": 2.41,  # lower model score, right on MA5 (+1.0%)
                "SH600001": 2.95,  # limit-up unbuyable (+9.5%) -> penalized
                "SH600002": 2.85,  # falling knife (-6% & well below MA5) -> penalized
            },
            "warnings": [],
        },
    )

    def _mk_snap(closes: list[float], last_chg: float) -> pd.DataFrame:
        dts = pd.date_range("2026-11-20", periods=len(closes), freq="B")
        return pd.DataFrame(
            {"$close": closes, "$open": closes, "$high": closes, "$low": closes, "$volume": [100.0] * len(closes), "$change": [0.0] * (len(closes) - 1) + [last_chg]},
            index=dts,
        )

    snaps = {
        "SH600183": _mk_snap([10.0] * 19 + [10.4], 0.03),    # ma5_bias ~ +3.1%
        "SZ002851": _mk_snap([10.0] * 19 + [10.1], 0.01),    # ma5_bias ~ +0.8% (near MA5)
        "SH600001": _mk_snap([10.0] * 19 + [11.2], 0.095),   # limit-up + extended
        "SH600002": _mk_snap([10.0] * 19 + [9.2], -0.065),   # sharp breakdown below MA5
    }
    monkeypatch.setattr(ls, "_load_market_snapshot", lambda asof, insts: snaps)
    monkeypatch.setattr(ls, "_fetch_sina_quotes_many", lambda insts: {i: {"name": i} for i in insts})
    monkeypatch.setattr(ls, "_market_sentiment", lambda asof: {"score": 15, "label": "弱", "consecutive_limit": 0})
    monkeypatch.setattr(ls, "_index_quotes_live", lambda: [])
    monkeypatch.setattr(ls, "_fetch_hot_sectors", lambda n: [])
    monkeypatch.setattr(ls, "_fetch_etf_board", lambda hint: [])
    from app.services import market_state as ms
    monkeypatch.setattr(ms, "get_market_state", lambda asof: {"regime": "bear", "label": "偏弱", "score": 30, "reason": "test"})

    board = ls.get_leader_board("file:/tmp/unused", topk=4, refresh=True)
    order = [c["instrument"] for c in board["candidates"]]
    # Top model pick SH600183 must rank #1 even in weak tape; limit-up & falling-knife are pushed down
    assert order[0] == "SH600183"
    assert order.index("SH600183") < order.index("SZ002851")
    assert order.index("SH600183") < order.index("SH600001")
    assert order.index("SH600183") < order.index("SH600002")
    assert "T+1 尾盘→T+5" in board["candidates"][0]["advice"]


def test_decision_overview_falls_back_to_production_tradeable_and_portfolio(tmp_path: Path, monkeypatch):
    from app.services import decision_service as ds
    from app.services.production import config as prod_cfg

    signal_dir = tmp_path / "signals"
    report_dir = tmp_path / "reports"
    pf_dir = report_dir / "portfolio_topk_dropout"
    signal_dir.mkdir(parents=True)
    pf_dir.mkdir(parents=True)

    # Write tradeable main-board signal
    idx = pd.MultiIndex.from_tuples(
        [(pd.Timestamp("2026-12-17"), "SH600183"), (pd.Timestamp("2026-12-17"), "SZ002938")],
        names=["datetime", "instrument"],
    )
    with (signal_dir / "pred_tradeable.pkl").open("wb") as f:
        pickle.dump(pd.DataFrame({"score": [2.91, 2.90]}, index=idx), f)
    (signal_dir / "pred_latest.meta.json").write_text(json.dumps({"asof": "2026-12-17"}), encoding="utf-8")

    # Write production TopkDropout summary + report_normal
    (pf_dir / "summary.json").write_text(
        json.dumps(
            {
                "analysis": {
                    "excess_return_without_cost": {"risk": {"annualized_return": 0.194, "information_ratio": 1.30, "max_drawdown": -0.15}},
                    "excess_return_with_cost": {"risk": {"annualized_return": 0.148, "information_ratio": 0.99, "max_drawdown": -0.16}},
                }
            }
        ),
        encoding="utf-8",
    )
    rn = pd.DataFrame(
        {"return": [0.01, -0.005], "bench": [0.002, -0.001], "cost": [0.0002, 0.0002]},
        index=pd.to_datetime(["2026-12-16", "2026-12-17"]),
    )
    rn.to_pickle(pf_dir / "report_normal.pkl")

    fake_cfg = {"paths": {"signal_dir": str(signal_dir), "report_dir": str(report_dir)}}
    monkeypatch.setattr(prod_cfg, "load_pipeline_config", lambda *a, **k: fake_cfg)
    monkeypatch.setattr(prod_cfg, "signal_pred_path", lambda *a, **k: signal_dir / "pred_latest.pkl")
    monkeypatch.setattr(prod_cfg, "signal_meta_path", lambda *a, **k: signal_dir / "pred_latest.meta.json")

    # Simulate MLflow latest run returning empty all-None summary + empty curves
    monkeypatch.setattr(ds, "_latest_finished_run", lambda uri: {"run_id": "empty_run", "status": "FINISHED"})
    monkeypatch.setattr(
        ds,
        "get_backtest_summary",
        lambda run_id, uri: {
            "summary": {"annualized_return": None, "information_ratio": None, "max_drawdown": None},
            "sources": [],
            "warnings": ["Could not find port_analysis_1day.pkl"],
        },
    )
    monkeypatch.setattr(
        ds,
        "get_return_curves",
        lambda run_id, uri: {"curves": [], "warnings": ["Could not find report_normal_1day.pkl"]},
    )

    out = ds.get_decision_overview("file:/tmp/unused", topk=5)
    assert out["topk_asof"] == "2026-12-17"
    assert [x["instrument"] for x in out["topk"]] == ["SH600183", "SZ002938"]
    assert out["summary"]["annualized_return"] == pytest.approx(0.148)
    assert out["summary"]["excess_return_without_cost_information_ratio"] == pytest.approx(1.30)
    assert len(out["curves"]) == 2
    assert out["curves"][-1]["date"] == "2026-12-17"
    assert out["warnings"] == []
