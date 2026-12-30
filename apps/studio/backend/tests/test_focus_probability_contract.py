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


def _rec(d: str, inst: str, *, raw=0.5, pct=60.0, r1=-0.01, r5=0.03, e1="t", e5=pc.ENGINE_5D, model=None):
    i = DAYS.index(d)
    evs, book = {}, {}
    for k, p_, e, r in (("up_1d", raw, e1, r1), ("up_5d", pc._sigmoid_p(pct), e5, r5)):
        spec = pc.EVENTS[k]
        t = DAYS[i + spec["horizon"]]
        evs[k] = {"event_id": k, "raw_p_up": p_, "engine_version": e, "outcome_field": spec["outcome"],
                  "target_session": t}
        book[k] = [{"rev": 0, "value": r, "target_session": t, "available_at": f"{t} 20:00:00",
                    "data_version": "dv", "reason": "initial"}]
    row = {"asof": d, "instrument": inst, "percentile": pct, "record_kind": "formal", "model_bundle": model,
           "generated_at": f"{d} 21:00:00", "committed_at": f"{d} 21:00:01",
           "deadline": f"{DAYS[i + 1]} 09:30:00", "events": evs, "settlements": book,
           "actual_return_1d": r1, "actual_return_5d": r5, "actual_return_t1_t5": -0.02}
    row["record_id"] = pt.record_id(row)
    return row


def _history(raw: float, pct: float, r1: float, r5: float, n: int = 40) -> list[dict]:
    return [_rec(DAYS[k % 10], f"SH60{k:04d}", raw=raw, pct=pct, r1=r1, r5=r5) for k in range(n)]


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
    early = pc.probability_event("up_5d", pc._sigmoid_p(60.0), asof=DAYS[4], engine_version=pc.ENGINE_5D, history=hist,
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
        "release_id": "rel-1", "model_version": "m-1", "scores_release_id": "rel-1",
        "scores_status": "official", "published_at": "2026-12-18 20:00:00"})
    monkeypatch.setattr(fs, "market_sessions", lambda: DAYS + [str(d.date()) for d in pd.bdate_range("2026-12-21", periods=10)])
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
    assert row["record_kind"] == "formal" and row["committed_at"] == "2026-12-18 21:00:00"
    assert row["events"]["up_1d"]["target_session"] == "2026-12-21"
    assert row["events"]["up_5d"]["target_session"] == "2026-12-25"
    assert [r["record_kind"] for r in pt._read_all()] == ["formal", "diagnostic"]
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


def _one(hist, **kw):
    args = dict(asof=ASOF, engine_version="t", calendar=DAYS, generated_at=f"{ASOF} 21:00:00")
    return pc.probability_event("up_1d", 0.5, history=hist, **{**args, **kw})


def test_strict_samples_exclude_every_contaminated_kind():
    good = _history(0.5, 60.0, -0.01, 0.03)
    legacy = [{"asof": DAYS[k % 10], "instrument": f"SZ00{k:04d}", "percentile": 60.0, "actual_return_5d": 0.02}
              for k in range(80)]
    five = pc.calibrate_from_percentile(60.0, asof=ASOF, history=legacy, calendar=DAYS)
    assert five["calibrated_p_up"] is None and five["admitted_samples"] == 0
    assert five["excluded"] == {"legacy_percentile": 80} and five["calibration_reason"] == "insufficient_samples"
    assert pc._raw_of("up_5d", legacy[0]) is not None

    d = DAYS[12]
    other = _rec(DAYS[0], good[0]["instrument"], e1="other")
    late = {**_rec(d, "SZ000001"), "committed_at": f"{DAYS[13]} 09:30:02"}
    unknown = {**_rec(d, "SZ000002"), "committed_at": None}
    diag = {**_rec(d, "SZ000003"), "record_kind": "diagnostic"}
    wrong = _rec(d, "SZ000004")
    wrong["events"]["up_1d"] = dict(wrong["events"]["up_5d"])
    immature = {**_rec(d, "SZ000005"), "settlements": {}}
    model = _rec(d, "SZ000006", model="m2")
    ev = _one([*good, good[0], other, late, unknown, diag, wrong, immature, model, *legacy[:3]])
    assert ev["admitted_samples"] == 40
    assert ev["excluded"] == {"diagnostic_record": 1, "duplicate": 1, "immature": 1, "late": 1,
                              "legacy_percentile": 3, "other_version": 2, "time_unknown": 1, "wrong_event": 1}
    assert _one(good, engine_version="new")["calibration_status"] == "uncalibrated"


def test_future_outcomes_cannot_move_a_frozen_calibrator():
    hist = _history(0.5, 60.0, -0.01, 0.03)
    day = DAYS[20]
    before = _one(hist, asof=day, generated_at=f"{day} 21:00:00")
    revised = json.loads(json.dumps(hist))
    for r in revised:
        r["settlements"]["up_1d"].append({**r["settlements"]["up_1d"][0], "rev": 1, "value": 0.05,
                                          "available_at": f"{DAYS[25]} 20:00:00"})
    revised += [_rec(DAYS[22], f"SZ10{k:04d}", r1=0.05) for k in range(40)]
    after = _one(revised, asof=day, generated_at=f"{day} 21:00:00")
    assert before["calibration_version"] == after["calibration_version"]
    assert before["calibrated_p_up"] == after["calibrated_p_up"]
    later_view = _one(revised, asof=day, generated_at=f"{DAYS[30]} 21:00:00")
    assert later_view["calibration_version"] == before["calibration_version"]


def test_calibration_report_uses_one_held_out_set():
    hist = [_rec(DAYS[k % 40], f"SH60{k:04d}", r1=0.01 if k % 3 else -0.01) for k in range(200)]
    rep = pc.calibration_report("up_1d", hist, asof=ASOF, cutoff=f"{ASOF} 21:00:00", engine_version="t",
                                model_version=None, calendar=DAYS, draws=100)
    assert rep["status"] == "measured" and rep["held_out"] < rep["admitted"]
    assert set(rep["brier"]) == {"raw", "calibrated", "base_rate"}
    assert sum(b["n"] for b in rep["buckets"]) == rep["held_out"]
    assert rep["dates"] >= pc.MIN_DATES and rep["instruments"] == rep["held_out"]
    empty = pc.calibration_report("up_1d", [], asof=ASOF, cutoff=f"{ASOF} 21:00:00", engine_version="t",
                                  model_version=None)
    assert empty["status"] == "insufficient_sample"


def test_commit_after_the_open_is_only_diagnostic(board):
    ticks = iter([datetime(2026, 12, 21, 9, 29, 58), datetime(2026, 12, 21, 9, 29, 59),
                  datetime(2026, 12, 21, 9, 30, 2)])
    out = fs.record_focus_predictions("u", job="j", clock=lambda: next(ticks))
    assert not out["ok"] and out["added"] == 0 and out["diagnostic_added"] == 1
    row = pt._read_all()[0]
    assert row["record_kind"] == "diagnostic" and row["started_at"] == "2026-12-21 09:29:58"
    assert row["committed_at"] == "2026-12-21 09:30:02"


def test_recording_requires_calendar_and_official_scores(board, monkeypatch):
    early = fs.record_focus_predictions("u", job="j", now=datetime(2026, 12, 18, 19, 0))
    assert early["reason"].startswith("outside_recording_window:2026-12-18 20:00:00")
    monkeypatch.setattr(fs, "load_latest_day_scores", lambda uri: {
        "asof": ASOF, "scores": {"SH600183": 2.0, "SZ000001": 1.0}, "release_id": "rel-1", "model_version": "m-1"})
    assert fs.record_focus_predictions("u", job="j", now=datetime(2026, 12, 18, 21))["reason"] == "unofficial_scores:unknown"
    monkeypatch.setattr(fs, "market_sessions", lambda: [])
    assert fs.record_focus_predictions("u", job="j", now=datetime(2026, 12, 18, 21))["reason"] == "calendar_unknown"


def test_versions_coexist_and_settlements_are_revised(tmp_path, monkeypatch):
    monkeypatch.setattr(pt, "_PATH", tmp_path / "l.jsonl")
    monkeypatch.setattr(pt, "_provider_version", lambda: "dv2")
    a, b = _rec(DAYS[0], "SH600000"), _rec(DAYS[0], "SH600000", e1="v2")
    a["settlements"].pop("up_1d")
    a.pop("actual_return_1d")
    assert pt.append_predictions([a, b, a]) == 2
    assert pt.pending_events(pt._read_all()[0]) == ["up_1d", "ret5_rank"]
    days = pd.to_datetime(DAYS[:7])
    vals = [100.0, 101, 102, 103, 104, 105, 106]
    df = pd.DataFrame({"$close": vals}, index=pd.MultiIndex.from_product([["SH600000"], days]))
    q, c, d = (types.ModuleType(n) for n in ("qlib", "qlib.constant", "qlib.data"))
    q.init, c.REG_CN = (lambda **k: None), "cn"
    d.D = types.SimpleNamespace(features=lambda *a, **k: df, calendar=lambda **k: days)
    for m in (q, c, d):
        monkeypatch.setitem(sys.modules, m.__name__, m)
    pt.backfill_prediction_outcomes()
    row = pt._read_all()[0]
    assert row["settlements"]["up_1d"][0]["value"] == pytest.approx(0.01)
    assert row["settlements"]["up_1d"][0]["data_version"] == "dv2"
    assert len(row["settlements"]["up_5d"]) == 1 and row["actual_return_5d"] == 0.03
    pt.backfill_prediction_outcomes(force_recompute=True, reason="data_fix")
    row2 = pt._read_all()[0]
    assert [x["reason"] for x in row2["settlements"]["up_5d"]] == ["initial", "data_fix"]
    assert row2["events"] == row["events"]


def test_concurrent_appends_keep_one_record(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setattr(pt, "_PATH", tmp_path / "l.jsonl")
    with ThreadPoolExecutor(8) as ex:
        n = list(ex.map(lambda _: pt.append_predictions([_rec(DAYS[0], "SH600000")]), range(16)))
    assert sum(n) == 1 and len(pt._read_all()) == 1


def test_calibration_report_command(board, monkeypatch):
    import importlib.util

    script = Path(__file__).resolve().parents[2] / "scripts" / "production_pipeline.py"
    spec = importlib.util.spec_from_file_location("pipeline_cli_cal", script)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    shown = []
    monkeypatch.setattr(cli, "load_pipeline_config", lambda: {})
    monkeypatch.setattr(cli, "_print", shown.append)
    assert cli.main(["calibration-report", ASOF]) == 0
    assert [r["event_id"] for r in shown[0]] == ["up_1d", "up_5d"]
