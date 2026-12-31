from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest
import yaml

from app.services.production import intraday_quotes as iq
from app.services.production import weekly_replay as wr
from app.services.production.backtest_contract import BacktestBlocked

DAY = "2026-12-25"
CODES = [f"SH6000{i:02d}" for i in range(20)]


@pytest.fixture()
def cfg(tmp_path):
    prov, state = tmp_path / "prov", tmp_path / "state"
    (prov / "calendars").mkdir(parents=True)
    (prov / "instruments").mkdir()
    state.mkdir()
    (prov / "calendars" / "day.txt").write_text("2026-12-23\n2026-12-24\n")
    (prov / "calendars" / "day_future.txt").write_text(f"2026-12-23\n2026-12-24\n{DAY}\n2026-12-28\n")
    rows = [f"{c}\t2020-01-01\t2026-12-24" for c in CODES] + ["SZ300001\t2020-01-01\t2026-12-24",
                                                               "SH601000\t2020-01-01\t2026-12-23"]
    (prov / "instruments" / "csi800.txt").write_text("\n".join(rows) + "\n")
    (state / "industry_map.json").write_text(json.dumps(
        {"items": {c: {"name": "x", "l1": "A", "l2": "B"} for c in CODES}, "updated_at": "2026-12-20"}))
    return {"paths": {"provider_uri": str(prov), "state_dir": str(state)},
            "market": {"execution_instruments": "csi800"}}


def at(hhmm, day=DAY):
    return lambda: datetime.fromisoformat(f"{day} {hhmm}")


def feed(hhmm="14:43:00", **over):
    def fetch(cs):
        return {c: {"name": f"n{c}", "close": 10.1, "prev": 10.0, "change": 0.01, "quote_time": f"{DAY} {hhmm}",
                    **over.get(c, {})} for c in cs}
    return fetch


def cap(cfg, stage="plan", hhmm="14:43:00", fetch=None, now=None):
    return iq.capture(cfg, stage, fetch=fetch or feed(hhmm), now=now or at(hhmm), pause=0)


def test_capture_seals_both_stages_once(cfg):
    res = cap(cfg)
    assert res["status"] == "sealed" and res["n_quotes"] == len(CODES) + 1
    root = iq.store_root(cfg)
    body, man = iq.load_stage(root, DAY, "plan")
    assert "SH601000" in body and "SZ300001" not in body
    q = body[CODES[0]]
    assert q["received_at"] == f"{DAY} 14:43:00" and q["source"] == iq.SOURCE and q["timezone"] == "Asia/Shanghai"
    assert man["scope"]["previous_session"] == "2026-12-24" and man["window"][1] == f"{DAY} 14:45:00"
    assert "name" not in iq.load_industry(root, DAY)[CODES[0]]

    again = cap(cfg, hhmm="14:44:00", fetch=feed("14:44:00", **{CODES[0]: {"close": 99.0}}))
    assert again["status"] == "duplicate" and iq.load_stage(root, DAY, "plan")[0][CODES[0]]["close"] == 10.1
    assert iq.status(cfg)["incomplete_days"] == [DAY]
    assert cap(cfg, "review", "14:48:00")["status"] == "sealed"
    st = iq.status(cfg)
    assert st["state"] == "ok" and st["complete_days"] == 1 and st["latest_day"] == DAY


@pytest.mark.parametrize("stage,when,reason", [
    ("plan", at("14:20:00"), "before_window"),
    ("plan", at("14:45:00"), "after_cutoff"),
    ("review", at("14:44:00"), "before_window"),
    ("review", at("14:51:00"), "after_cutoff"),
    ("plan", at("14:43:00", "2027-01-08"), "unknown_calendar"),
])
def test_capture_outside_its_window_writes_nothing(cfg, stage, when, reason):
    res = cap(cfg, stage, now=when)
    assert not res["ok"] and res["reason"] == reason
    assert not iq.store_root(cfg).exists()


def test_holiday_is_skipped(cfg):
    assert cap(cfg, now=at("14:43:00", "2026-12-26"))["status"] == "no_session"


def test_fetch_finishing_after_cutoff_is_not_sealed(cfg):
    ticks = iter([at("14:44:50")()])
    res = cap(cfg, now=lambda: next(ticks, at("14:45:10")()))
    assert not res["ok"] and iq.manifest(iq.store_root(cfg), DAY, "plan") is None


def test_outage_is_refused_and_a_retry_can_still_seal(cfg):
    res = cap(cfg, fetch=lambda cs: {})
    assert res["reason"] == "insufficient_quotes" and res["rejected_counts"] == {"no_response": 21}
    assert cap(cfg)["status"] == "sealed"


def test_unusable_quotes_are_left_out_with_reasons(cfg):
    cfg["capabilities"] = {"portfolio": {"weekly_replay": {"intraday_min_response": 0.5}}}
    f = feed(**{CODES[0]: {"quote_time": "2026-12-24 15:00:00"}, CODES[1]: {"quote_time": f"{DAY} 10:00:00"},
                CODES[2]: {"change": None}, CODES[3]: {"quote_time": ""},
                CODES[4]: {"suspended": True, "close": 0.0, "change": None, "quote_time": f"{DAY} 09:25:00"},
                CODES[5]: {"name": "*ST甲", "change": 0.1}})
    assert cap(cfg, fetch=f)["status"] == "sealed"
    root = iq.store_root(cfg)
    body, man = iq.load_stage(root, DAY, "plan")
    assert man["rejected"] == {CODES[0]: "other_session", CODES[1]: "stale_quote", CODES[2]: "no_change",
                               CODES[3]: "quote_time_missing"}
    assert body[CODES[4]]["suspended"] and body[CODES[4]]["close"] == 0.0
    assert body[CODES[5]]["st"] and body[CODES[5]]["status"] == "limit_up"
    got = wr.check_quote_time(wr.file_quotes(root)(DAY, "plan", [CODES[4], CODES[5]]), f"{DAY} 14:45:00", "plan")
    assert wr._block_reason(got[CODES[4]], "SELL") == "suspended_or_no_quote"
    assert wr._block_reason(got[CODES[5]], "BUY") == "st_risk"


def test_missing_inputs_fail_capture(cfg):
    (Path(cfg["paths"]["state_dir"]) / "industry_map.json").unlink()
    assert cap(cfg)["reason"] == "industry_map_missing"
    cfg["market"]["execution_instruments"] = "none"
    assert cap(cfg)["reason"] == "scope_unknown"


def test_reader_refuses_unsealed_altered_or_early_quotes(cfg):
    cap(cfg)
    root = iq.store_root(cfg)
    used: dict[str, str] = {}
    wr.file_quotes(root, used)(DAY, "plan", CODES[:2])
    assert used == {f"{DAY}/plan": iq.manifest(root, DAY, "plan")["sha256"]}
    f = root / DAY / "plan.json"
    f.write_text(f.read_text().replace("10.1", "11.1"))
    with pytest.raises(BacktestBlocked, match="quote_digest_mismatch"):
        wr.file_quotes(root)(DAY, "plan", CODES[:2])
    (root / DAY / "review.json").write_text("{}")
    with pytest.raises(BacktestBlocked, match="quote_unsealed"):
        wr.file_quotes(root)(DAY, "review", CODES[:2])
    early = {CODES[0]: {"close": 10.0, "change": 0.0, "ts": f"{DAY} 14:44:00", "received_at": f"{DAY} 14:44:00",
                        "stage": "review", "session": DAY, "source": "t"}}
    iq.seal_stage(root, DAY, "review", early, {"items": {CODES[0]: {"l2": "B"}}}, {})
    with pytest.raises(BacktestBlocked, match="quote_before_window"):
        wr.file_quotes(root)(DAY, "review", CODES[:1])
    for p in (root / "industry").iterdir():
        p.unlink()
    with pytest.raises(BacktestBlocked, match="quote_industry_missing"):
        iq.load_industry(root, DAY)


def test_cli_alerts_on_failure(cfg, monkeypatch):
    from app.services.production import alerts, config

    seen = []
    monkeypatch.setattr(config, "load_pipeline_config", lambda: cfg)
    monkeypatch.setattr(iq, "capture", lambda c, s: {"ok": False, "status": "failed", "reason": "after_cutoff",
                                                     "session": DAY})
    monkeypatch.setattr(alerts, "raise_alert", lambda *a, **k: seen.append(k))
    assert iq.main(["plan"]) == 1 and seen[0]["stage"] == "intraday_quotes.plan"
    monkeypatch.setattr(iq, "clock", at("14:43:00", "2026-12-24"))
    assert iq.main(["plan", "--rebalance-day-only"]) == 0 and len(seen) == 1


def test_sina_quotes_are_matched_by_symbol(monkeypatch):
    from app.services import leader_service as ls

    def line(sym, px):
        parts = ["n", "10", "10", str(px)] + ["0"] * 26 + [DAY, "14:43:00", "00"]
        parts[8] = "100"
        return f'var hq_str_{sym}="{",".join(parts)}";'

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return line("sh600001", 11).encode("gbk")

    monkeypatch.setattr(ls.urllib.request, "urlopen", lambda *a, **k: Resp())
    ls.forget_quotes(["SH600000", "SH600001"])
    got = ls._fetch_sina_quotes_many(["SH600000", "SH600001"])
    ls.forget_quotes(["SH600000", "SH600001"])
    assert got["SH600000"] == {} and got["SH600001"]["close"] == 11.0


def test_production_config_schedules_the_weekly_replay():
    from app.services.production import research

    raw = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs/production/pipeline.yaml").read_text())
    assert research.weekly_plan(raw) == "standalone"
    assert "weekly_replay" in raw["evolution"]["isolation"]["stages"]


def test_decision_job_uses_the_sealed_quotes(cfg, monkeypatch):
    from app.db import database
    from app.services import rebalance_service as rs
    from app.services.production import alerts

    assert iq.decision_job(cfg, "plan", DAY) == 0
    cap(cfg)
    seen, alerts_seen = [], []
    monkeypatch.setattr(database, "create_tables", lambda: None)
    monkeypatch.setattr(alerts, "raise_alert", lambda *a, **k: alerts_seen.append(k))
    monkeypatch.setattr(rs, "record_scheduled_decision", lambda db, *a, **k: seen.append(a) or {"ok": True})
    assert iq.decision_job(cfg, "plan", DAY) == 0
    stage, day, quotes, industry, sha = seen[0]
    assert (stage, day, sha) == ("plan", DAY, iq.manifest(iq.store_root(cfg), DAY, "plan")["sha256"])
    assert CODES[0] in quotes and industry[CODES[0]]["l2"] == "B"
    monkeypatch.setattr(rs, "record_scheduled_decision", lambda db, *a, **k: 1 / 0)
    assert iq.decision_job(cfg, "plan", DAY) == 1 and alerts_seen[0]["reason"] == "ZeroDivisionError"
    assert iq.status(cfg)["last_decision"]["reason"] == "ZeroDivisionError"


def test_production_config_has_complete_release_terms():
    from app.services.production import candidates, evolve, online

    raw = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs/production/pipeline.yaml").read_text())
    terms = candidates.acceptance_terms(evolve._evo_cfg(raw))
    assert terms["ready"], (terms["missing"], terms["errors"])
    assert terms["promotion"]["weekly_evidence"] == "strict"
    blend = {"coverage_loss": 11, "coverage": 0.986, "intersection": 789, "union": 800, "session": DAY}
    online._check_coverage(raw, blend)
    assert blend["coverage_gate"] == raw["ensemble"]["min_member_coverage"]


@pytest.fixture()
def desk(cfg, tmp_path, monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from app.db import database
    from app.services import rebalance_service as rs

    eng = create_engine(f"sqlite:///{tmp_path / 'desk.db'}", connect_args={"check_same_thread": False})
    database.Base.metadata.create_all(eng)
    make = sessionmaker(autocommit=False, autoflush=False, bind=eng)
    clock = {"now": at("14:43:10")()}
    ranked = [{"instrument": c, "score": 9.0 - i, "rank": i + 1, "percentile": 99.0, "total_universe": 20}
              for i, c in enumerate(CODES)]
    monkeypatch.setattr(database, "SessionLocal", make)
    monkeypatch.setattr(database, "create_tables", lambda: None)
    monkeypatch.setattr(rs, "_now", lambda: clock["now"])
    monkeypatch.setattr(rs, "_session_days", lambda: ["2026-12-24", DAY])
    monkeypatch.setattr(rs, "_plan_dir", lambda: tmp_path / "plans")
    monkeypatch.setattr(rs, "_release_id", lambda: "rel-1")
    monkeypatch.setattr(rs, "load_signal_snapshot", lambda r=None: ("rel-1", "2026-12-24", ranked))
    monkeypatch.setattr(rs, "signal_owner", lambda r, a: {"scores_release_id": "o-1", "scores_status": "official"})
    monkeypatch.setattr(rs, "load_vol_20d", lambda i, a: {})
    monkeypatch.setattr(rs, "_load_reference_prices", lambda i, a: {})
    monkeypatch.setattr(rs, "screen_fundamentals_batch", lambda *a, **k: {})
    monkeypatch.setattr(rs, "screen_events_batch", lambda *a, **k: {})
    monkeypatch.setattr(rs, "compute_regime_exposure",
                        lambda *a, **k: rs.classify_regime_exposure(None, None, None, None))
    with make() as s:
        rs.update_portfolio_config(s, {"cash_balance": 300000})
    plan = cap(cfg)
    assert iq.decision_job(cfg, "plan", DAY) == 0
    review = cap(cfg, "review", "14:48:00")

    def run(hms):
        clock["now"] = at(hms)()
        assert iq.decision_job(cfg, "review", DAY) == 0
        with make() as s:
            return iq.status(cfg)["last_decision"], rs.list_decisions(s, day=DAY)[0]["body"]

    return run, plan["sha256"], review["sha256"]


def test_decision_job_reviews_sealed_quotes_in_time(desk):
    run, plan_sha, review_sha = desk
    job, body = run("14:48:20")
    assert job.get("review_status") == body["review_status"] == "passed" and job["passed"] > 0
    assert (body["plan_quote_sha256"], body["quote_sha256"]) == (plan_sha, review_sha)
    assert body["orders"][0]["received_at"] == f"{DAY} 14:48:00"


def test_late_decision_job_is_archived_as_late(desk):
    run, _, _ = desk
    job, body = run("14:51:00")
    assert job["passed"] == 0 and job.get("review_blocked") == "review_expired" and job["late"] is True
    assert body["reviewed_at"] == f"{DAY} 14:51:00"
    assert {o["reason"] for o in body["orders"]} == {"review_expired"}


def test_tampered_sealed_quotes_never_reach_review(cfg, desk):
    (iq.store_root(cfg) / DAY / "review.json").write_text("{}")
    assert iq.decision_job(cfg, "review", DAY) == 1
    assert iq.status(cfg)["last_decision"]["reason"] == "BacktestBlocked"
