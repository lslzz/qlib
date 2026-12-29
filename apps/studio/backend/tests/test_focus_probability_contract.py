"""Each focus event keeps its own probability; reading the board writes nothing."""

from __future__ import annotations

import json
import sys
import types
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.services import focus_service as fs
from app.services import prediction_tracker as pt
from app.services import probability_calibrate as pc
from app.services import watchlist_store as ws

ASOF = "2026-12-18"
DAYS = [str(d.date()) for d in pd.bdate_range("2026-10-01", "2026-12-18")]


def _history(raw: float, pct: float, r1: float, r5: float, n: int = 40) -> list[dict]:
    out = []
    for k in range(n):
        d = DAYS[k % 10]
        i = DAYS.index(d)
        out.append({"asof": d, "instrument": f"SH60{k:04d}", "percentile": pct,
                    "actual_return_1d": r1, "actual_return_1d_end": DAYS[i + 1],
                    "actual_return_5d": r5, "actual_return_5d_end": DAYS[i + 5], "actual_return_t1_t5": -0.02,
                    "events": {"up_1d": {"raw_p_up": raw}, "up_5d": {"raw_p_up": pc._sigmoid_p(pct)}}})
    return out


def test_events_calibrate_on_their_own_outcomes():
    hist = _history(0.5, 60.0, -0.01, 0.03)
    one = pc.probability_event("up_1d", 0.5, asof=ASOF, engine_version="t", history=hist, calendar=DAYS)
    five = pc.calibrate_from_percentile(60.0, asof=ASOF, history=hist, calendar=DAYS)
    rank = pc.ret5_evidence(60.0, asof=ASOF, model_version="m1")
    assert one["calibrated_p_up"] < 0.3 and one["direction"] == "down"
    assert five["calibrated_p_up"] > 0.7 and five["direction"] == "up"
    assert one["direction_probability"] == one["p_not_up"] == pytest.approx(1 - one["p_up"])
    assert five["direction_probability"] == five["p_up"]
    assert (one["outcome_field"], five["outcome_field"], rank["outcome_field"]) == (
        "actual_return_1d", "actual_return_5d", "actual_return_t1_t5")
    assert "p_up" not in rank and rank["window"] == "T+1→T+5"
    assert one["calibration_version"] and one["n_samples"] >= pc.MIN_BUCKET


def test_unsettled_outcomes_are_excluded_and_missing_is_not_fifty():
    hist = _history(0.5, 60.0, 0.01, 0.03)
    early = pc.probability_event("up_5d", pc._sigmoid_p(60.0), asof=DAYS[4], engine_version="t", history=hist,
                                 calendar=DAYS)
    assert early["calibrated_p_up"] is None and early["data_quality"].startswith("uncalibrated")
    missing = pc.calibrate_from_percentile(None, asof=ASOF, history=hist, calendar=DAYS)
    assert missing["p_up"] is None and missing["direction_probability"] is None
    assert missing["direction"] == "unknown"
    flat = pc.probability_event("up_1d", 0.51, asof=ASOF, engine_version="t", history=[], calendar=DAYS)
    assert flat["direction"] == "flat" and flat["direction_probability"] is None


@pytest.fixture
def board(tmp_path: Path, monkeypatch):
    log, wl = tmp_path / "log.jsonl", tmp_path / "watchlist.json"
    monkeypatch.setattr(pt, "_PATH", log)
    monkeypatch.setattr(pc, "_LOG", log)
    monkeypatch.setattr(ws, "_PATH", wl)
    store: dict = {}
    monkeypatch.setattr(fs, "cache_get", lambda k, allow_stale=False: store.get(k))
    monkeypatch.setattr(fs, "cache_set", lambda k, v: store.__setitem__(k, v))
    wl.write_text(json.dumps({"version": 1, "items": [{"instrument": "SH600183", "name": "a"},
                                                      {"instrument": "SZ300750", "name": "b"},
                                                      {"instrument": "SH600000", "name": "c"}]}))
    idx = pd.to_datetime(DAYS)
    closes = np.linspace(10, 12, len(idx))
    snap = pd.DataFrame({"$close": closes, "$volume": 100.0, "$change": 0.01}, index=idx)
    monkeypatch.setattr(fs, "get_leader_board", lambda *a, **k: {
        "asof": ASOF, "run_id": "prod", "market_state": {"regime": "bull"},
        "candidates": [{"instrument": "SH600183", "rank": 1, "name": "a"}]})
    monkeypatch.setattr(fs, "load_latest_day_scores", lambda uri: {
        "asof": ASOF, "run_id": "prod", "scores": {"SH600183": 2.0, "SZ000001": 1.0},
        "release_id": "rel-1", "model_version": "m-1"})
    monkeypatch.setattr(fs, "load_benchmark_closes", lambda a: None)
    monkeypatch.setattr(fs, "_load_focus_snapshot", lambda a, i: {"SH600183": snap})
    monkeypatch.setattr(fs, "_fetch_sina_quotes_many", lambda insts: {
        i: {"name": i, "close": 13.0, "change": 0.09, "quote_time": "2026-12-21 10:00:00"} for i in insts})
    monkeypatch.setattr(fs, "fetch_money_flow", lambda i: {"status": "missing"})
    monkeypatch.setattr(fs, "qlib_top_rule_health", lambda *a: {"status": "missing"})
    return log, wl


def test_reading_and_warming_board_leaves_records_untouched(board):
    log, wl = board
    pt._write_all(_history(0.5, 50.0, -0.01, 0.03))
    before = (log.read_bytes(), wl.read_bytes())
    from app.main import app

    with TestClient(app) as c:
        cold = c.get("/api/decision/focus").json()
        warm = c.get("/api/decision/focus").json()
        listed = c.get("/api/watchlist").json()
    assert (log.read_bytes(), wl.read_bytes()) == before
    assert "SZ300750" not in {x["instrument"] for x in listed}
    assert cold["release_id"] == warm["release_id"] == "rel-1"
    item = cold["leaders"][0]
    assert set(item["events"]) == {"up_1d", "up_5d", "ret5_rank"}
    assert item["horizon"]["event_id"] == "up_1d" and item["horizon"]["window"] == "T→T+1"
    assert item["calibration"]["event_id"] == "up_5d"
    assert item["horizon"]["p_up"] == item["events"]["up_1d"]["p_up"]
    assert item["events"]["ret5_rank"]["p_up"] is None
    assert item["events"]["ret5_rank"]["model_version"] == "m-1"
    assert item["price_time"] == "2026-12-21 10:00:00"
    bare = next(x for x in cold["watchlist_items"] if x["instrument"] == "SH600000")
    assert bare["horizon"]["p_up"] is None and bare["horizon"]["direction"] == "unknown"


def test_next_session_quote_does_not_move_the_event(board, monkeypatch):
    _, rows_a = fs._focus_board("u", refresh=True)
    monkeypatch.setattr(fs, "_fetch_sina_quotes_many", lambda insts: {
        i: {"name": i, "close": 11.0, "change": -0.09} for i in insts})
    _, rows_b = fs._focus_board("u", refresh=True)
    assert rows_a[0]["events"]["up_1d"]["raw_p_up"] == rows_b[0]["events"]["up_1d"]["raw_p_up"]


def test_explicit_recording_is_identified_and_frozen(board):
    out = fs.record_focus_predictions("u", job="test_job", now=datetime(2026, 12, 18, 21, 0))
    assert out["ok"] and out["added"] == 1 and out["pruned_watchlist"] == ["SZ300750"]
    row = pt._read_all()[0]
    assert row["recorded_by"] == "test_job" and row["release_id"] == "rel-1"
    assert row["events"]["up_1d"]["raw_p_up"] is not None
    again = fs.record_focus_predictions("u", job="other", now=datetime(2026, 12, 19, 9, 0))
    assert again["added"] == 0 and pt._read_all()[0]["recorded_by"] == "test_job"
    late = fs.record_focus_predictions("u", job="late", now=datetime(2026, 12, 21, 9, 31))
    assert not late["ok"] and late["reason"].startswith("outside_recording_window")
    with pytest.raises(ValueError):
        fs.record_focus_predictions("u", job="")


def test_backfill_counts_trading_sessions(tmp_path, monkeypatch):
    monkeypatch.setattr(pt, "_PATH", tmp_path / "l.jsonl")
    pt._write_all([{"asof": "2026-12-01", "instrument": "SH600000", "stance": "BUY"}])
    days = pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07", "2026-12-08",
                           "2026-12-09"])
    vals = [100.0, np.nan, 101.0, 102.0, 103.0, 105.0, 150.0]
    df = pd.DataFrame({"$close": vals}, index=pd.MultiIndex.from_product([["SH600000"], days]))
    q, c, d = (types.ModuleType(n) for n in ("qlib", "qlib.constant", "qlib.data"))
    q.init, c.REG_CN = (lambda **k: None), "cn"
    d.D = types.SimpleNamespace(features=lambda *a, **k: df, calendar=lambda **k: days)
    for m in (q, c, d):
        monkeypatch.setitem(sys.modules, m.__name__, m)
    pt.backfill_prediction_outcomes()
    row = pt._read_all()[0]
    assert "actual_return_1d" not in row
    assert row["actual_return_5d"] == pytest.approx(0.05) and row["actual_return_5d_end"] == "2026-12-08"
