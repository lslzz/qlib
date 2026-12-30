"""Shared page caches, invalidation and read-only prewarming."""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path

import pytest
from page_world import CODES, ledger_dump, make_world, publish

from app.db.models import PortfolioPosition
from app.services import board_cache as bc
from app.services import focus_service as fs
from app.services import leader_service as ls
from app.services import rebalance_service as rs
from app.services import watchlist_store as ws
from app.services.production import alerts, ops_state, prewarm
from app.services.settings_store import get_mlflow_tracking_uri

BACKEND = Path(__file__).resolve().parents[1]


@pytest.fixture
def world(tmp_path, monkeypatch):
    return make_world(tmp_path, monkeypatch)


def _age(key: str, seconds: float) -> None:
    path = bc._disk_path(key)
    body = json.loads(path.read_text())
    body["ts"] -= seconds
    tmp = path.with_suffix(".x")
    tmp.write_text(json.dumps(body))
    tmp.replace(path)


def _dash(world, **kw):
    with world.make() as db:
        return rs.cached_dashboard(db, **kw)


def _dkey(world):
    with world.make() as db:
        return rs.dashboard_key(db)


def test_entries_are_shared_between_processes():
    child = (f"import sys; sys.path.insert(0, {str(BACKEND)!r})\n"
             "from app.services import board_cache as bc\n"
             "exec(sys.argv[1])")
    bc.cache_set("mp", {"v": 1})
    subprocess.run([sys.executable, "-c", child, "bc.cache_set('mp', {'v': 2})"], check=True, env=os.environ)
    assert bc.cache_get("mp") == {"v": 2}
    subprocess.run([sys.executable, "-c", child, "bc.cache_clear()"], check=True, env=os.environ)
    assert bc.cache_get("mp") is None and bc.cache_age("mp") is None


def test_prewarm_writes_only_caches_and_pages_then_hit(world):
    before = (ledger_dump(world.make), world.wl.read_bytes())
    out = prewarm.prewarm_pages(world.cfg, session=world.make)
    assert out["ok"], out
    assert [p["page"] for p in out["pages"]] == ["dashboard", "focus", "leaders"]
    assert (ledger_dump(world.make), world.wl.read_bytes()) == before and not world.log.exists()
    with world.make() as db:
        uri = get_mlflow_tracking_uri(db)
        dash = rs.cached_dashboard(db)
        board = fs.get_focus_board(uri, db=db)
    assert dash["cache"]["state"] == board["cache"]["state"] == "fresh"
    assert dash["release_id"] == board["release_id"] == world.release


def test_leader_board_built_earlier_in_the_run_counts_but_older_ones_do_not(world, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(prewarm.time, "time", lambda: clock[0])
    bc.cache_set("leaders-x", {"v": 1})
    monkeypatch.setattr(bc, "cache_age", lambda k: clock[0] - 1000.0)

    def view(_db):
        clock[0] += 0.5
        return {}

    clock[0] += 30
    late = prewarm._page("leaders", world.make, view, lambda _db: "leaders-x", None, versioned=False, since=999.0)
    assert late["ok"]
    old = prewarm._page("leaders", world.make, view, lambda _db: "leaders-x", None, versioned=False, since=1020.0)
    assert old["reason"] == "not_cached"
    assert prewarm._written_since("leaders-x", 999.0) and not prewarm._written_since("leaders-x", 1020.0)


def test_expired_entries_are_labelled_stale_and_failed_refresh_is_reported(world, monkeypatch):
    _dash(world)
    fs.get_focus_board("u")
    _age(_dkey(world), bc.DEFAULT_TTL + 1)
    _age(fs.focus_key("u", None), bc.DEFAULT_TTL + 1)
    done = threading.Event()

    def boom(*a, **k):
        done.set()
        raise RuntimeError("x")

    monkeypatch.setattr(rs, "get_portfolio_dashboard", boom)
    assert _dash(world)["cache"]["state"] == "stale"
    assert done.wait(5)
    for _ in range(100):
        if bc.cache_meta(_dkey(world), hit=True)["error"]:
            break
        threading.Event().wait(0.02)
    monkeypatch.setattr(bc, "refresh_in_background", lambda *a, **k: False)
    again = _dash(world)
    assert again["cache"]["state"] == "stale" and again["cache"]["error"] == "refresh_failed:RuntimeError"
    monkeypatch.setattr(fs, "refresh_in_background", lambda *a, **k: False)
    board = fs.get_focus_board("u")
    assert board["stale"] and board["cache"]["state"] == "stale"


def test_positions_watchlist_and_release_invalidate(world):
    with world.make() as db:
        rs.update_portfolio_config(db, {})
    _dash(world)
    with world.make() as db:
        db.add(PortfolioPosition(instrument=CODES[1], shares=100, avg_cost=10.0))
        db.commit()
    view = _dash(world)
    assert view["cache"]["state"] == "computed" and view["plan"]["summary"]["position_count"] == 1
    assert _dash(world)["cache"]["state"] == "fresh"

    fs.get_focus_board("u")
    assert fs.get_focus_board("u")["cache"]["state"] == "fresh"
    ws.add_watchlist(CODES[2], name="d")
    board = fs.get_focus_board("u")
    assert board["cache"]["state"] == "computed"
    assert CODES[2] in {i["instrument"] for i in board["watchlist_items"]}

    new = publish(world.cfg, shift=1)
    assert _dash(world)["release_id"] == new
    assert fs.get_focus_board("u")["release_id"] == new


def test_live_check_bypasses_cache_and_forgets_quotes(world):
    _dash(world)
    stored = {p.name: p.read_bytes() for p in world.cache.glob("*.json")}
    ls._QUOTE_CACHE[CODES[0]] = (1e12, {"close": 1.0})
    world.quotes.time = "2026-12-18 14:44:50"
    view = _dash(world, live_check=True)
    assert view["cache"]["state"] == "live" and view["plan"]["live_checked"]
    assert CODES[0] not in ls._QUOTE_CACHE
    assert view["plan"]["buys"][0]["price_time"] == "2026-12-18 14:44:50"
    assert {p.name: p.read_bytes() for p in world.cache.glob("*.json")} == stored

    world.clock.now = datetime(2026, 12, 18, 14, 59)
    world.quotes.time = "2026-12-18 14:58:50"
    later = _dash(world)
    assert later["cache"]["state"] == "computed" and later["plan"]["buys"][0]["price_time"] == "2026-12-18 14:58:50"


def test_focus_quotes_refresh_on_a_cache_hit(world):
    fs.get_focus_board("u")
    world.quotes.time = "2026-12-18 14:44:59"
    board = fs.get_focus_board("u")
    assert board["cache"]["state"] == "fresh"
    assert board["watchlist_items"][0]["price_time"] == "2026-12-18 14:44:59"


def test_failed_prewarm_alerts_and_recovers(world, monkeypatch):
    state = world.cfg["paths"]["state_dir"]
    real = rs.get_portfolio_dashboard
    monkeypatch.setattr(rs, "get_portfolio_dashboard", lambda *a, **k: 1 / 0)
    out = prewarm.prewarm_pages(world.cfg, session=world.make)
    assert not out["ok"] and out["pages"][0]["reason"] == "failed" and out["pages"][1]["ok"]
    assert [a["stage"] for a in alerts.active_alerts(state)] == ["prewarm"]
    monkeypatch.setattr(rs, "get_portfolio_dashboard", lambda *a, **k: {"release_id": "other"})
    assert prewarm.prewarm_pages(world.cfg, session=world.make)["pages"][0]["reason"] == "release_mismatch"
    monkeypatch.setattr(rs, "get_portfolio_dashboard", real)
    assert prewarm.prewarm_pages(world.cfg, session=world.make)["ok"]
    assert alerts.active_alerts(state) == []
    with (ops_state.ops_dir(state) / prewarm.LOCK).open("a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        assert prewarm.prewarm_pages(world.cfg, session=world.make)["status"] == "busy"


def test_detached_prewarm_honours_the_off_switch_and_runs_the_script(world, monkeypatch, tmp_path):
    assert prewarm.launch_prewarm(world.cfg)["reason"] == "disabled"
    fake = tmp_path / "py"
    fake.write_text("#!/bin/sh\necho \"$@\" > \"$OUT\"\n[ \"$1\" = -m ] && exit 0\necho 5\n")
    fake.chmod(0o755)
    script = BACKEND.parent / "scripts" / "prewarm_pages.sh"
    env = {**os.environ, "QLIB_PYTHON": str(fake), "OUT": str(tmp_path / "o")}
    assert subprocess.run([str(script)], env=env).returncode == 0
    assert (tmp_path / "o").read_text().strip() == "-m app.services.production.prewarm"
    fake.write_text("#!/bin/sh\n[ \"$1\" = -m ] && sleep 5\necho \"$@\" >> \"$OUT\"\n")
    assert subprocess.run([str(script)], env={**env, "PREWARM_TIMEOUT_SEC": "0.2"}).returncode == 124
    assert "alert prewarm timeout" in (tmp_path / "o").read_text()


@pytest.mark.parametrize("cmd,flag,expected", [
    (["/s/daily_cn_data_update.sh"], True, 1),
    (["/s/daily_cn_data_update.sh", "--retry-release"], True, 1),
    (["python", "scripts/production_pipeline.py", "weekly"], True, 0),
    (["/s/daily_cn_data_update.sh"], False, 0),
])
def test_supervisor_prewarms_after_daily_jobs_only(world, monkeypatch, cmd, flag, expected):
    import importlib.util

    from app.services.production import jobs, research

    spec = importlib.util.spec_from_file_location("ops_cli", BACKEND.parent / "scripts" / "ops.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    cfg = {**world.cfg, "ops": {"prewarm_after_daily": flag}}
    launched = []
    monkeypatch.delenv("LOCK_FILE", raising=False)
    monkeypatch.delenv("JOB_NAME", raising=False)
    monkeypatch.setattr(cli, "load_pipeline_config", lambda: cfg)
    monkeypatch.setattr(research, "launch_detached", lambda c: {"status": "idle"})
    monkeypatch.setattr(prewarm, "launch_prewarm", lambda c: launched.append(c) or {"status": "launched", "pid": 1})
    monkeypatch.setattr(jobs, "supervise", lambda c, **kw: kw["after"]() or 0)
    assert cli.main(["supervise", *cmd]) == 0
    assert len(launched) == expected


def test_only_the_daily_job_bootstraps_the_industry_map(world, monkeypatch, tmp_path):
    from app.services import industry_service as isvc
    from app.services.production import evolve, online

    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps({"items": {f"SH60{i:04d}": {"l1": "x", "l2": "y"} for i in range(120)}}))
    monkeypatch.setattr(isvc, "_TMP_SEED_PATH", seed)
    monkeypatch.setattr(isvc, "refresh_industry_map", lambda **k: (_ for _ in ()).throw(RuntimeError("offline")))
    target = Path(world.cfg["paths"]["state_dir"]) / "industry_map.json"
    assert isvc.load_industry_map(target)[1]["source"] == "missing" and not target.exists()

    world.cfg.update(evolution={"sync_instruments_on_daily": False, "daily_portfolio_refresh": False},
                     loop={"backfill_on_daily": False})
    monkeypatch.setattr(online, "run_online_step", lambda c: {"ok": True})
    monkeypatch.setattr(evolve, "run_evolve_steps", lambda *a, **k: {})
    monkeypatch.setattr(rs, "record_daily_nav_snapshot", lambda db: {"ok": True})
    out = evolve.run_evolve_daily(world.cfg)
    assert out["industry_map"]["count"] == 120 and target.is_file()
    assert out["release_id"] == world.release


@pytest.mark.parametrize("state", ["none", "zero", "held"])
def test_prewarm_leaves_every_account_state_alone(world, state):
    with world.make() as db:
        if state != "none":
            rs.update_portfolio_config(db, {"cash_balance": 0.0 if state == "zero" else 50000.0})
        if state == "held":
            rs.upsert_position(db, instrument=CODES[0], shares=100, avg_cost=10.0)
    before = ledger_dump(world.make)
    out = prewarm.prewarm_pages(world.cfg, session=world.make)
    assert out["ok"] and out["business_unchanged"], out
    assert ledger_dump(world.make) == before
    dash, focus, leaders = out["pages"]
    assert dash["scores_release_id"] == focus["scores_release_id"] == world.release
    assert (dash["account_version"] is None) == (state == "none")
    assert focus["watchlist_version"] and leaders["asof"] == "2026-12-17" and dash["cache_key"]


def test_prewarm_detects_mismatched_pages_and_release_changes(world, monkeypatch):
    real = rs.cached_dashboard

    def wrong_account(db, **kw):
        view = real(db, **kw)
        bc.cache_set(rs.dashboard_key(db), {**view, "account_version": "acct-other"})
        return view

    monkeypatch.setattr(rs, "cached_dashboard", wrong_account)
    assert prewarm.prewarm_pages(world.cfg, session=world.make)["pages"][0]["reason"] == "account_mismatch"

    def switching(db, **kw):
        view = real(db, **kw)
        publish(world.cfg, shift=2)
        return view

    monkeypatch.setattr(rs, "cached_dashboard", switching)
    out = prewarm.prewarm_pages(world.cfg, session=world.make)
    assert not out["ok"] and "all:release_changed" in out["failures"]


def test_stale_dashboard_never_offers_a_fill(world, monkeypatch):
    with world.make() as db:
        rs.update_portfolio_config(db, {})
    fresh = _dash(world)
    assert fresh["plan"]["binding"]["plan_id"] and fresh["plan"]["buys"][0]["executable"]
    monkeypatch.setattr(bc, "refresh_in_background", lambda *a, **k: False)
    _age(_dkey(world), bc.DEFAULT_TTL - 60)
    assert _dash(world)["cache"]["state"] == "fresh"
    _age(_dkey(world), 61)
    old = _dash(world)
    assert old["cache"]["stale_reason"] == "older_than_900s" and old["cache"]["computed_at"]
    assert old["plan"]["binding"]["plan_id"] is None
    assert not any(o["executable"] for o in old["plan"]["buys"])
    board = fs.get_focus_board("u")
    with world.make() as db:
        board = fs.with_account_intent(board, db)
    assert not any(i["account_intent"]["executable"] for i in board["watchlist_items"])


def test_latency_sample_keeps_failures(world, monkeypatch):
    monkeypatch.setattr(bc, "refresh_in_background", lambda *a, **k: False)
    key = _dkey(world)
    _dash(world)
    res = {
        "cold": prewarm.measure_latency(lambda: _dash(world), bc.cache_clear, n=3, release_id=world.release,
                                        expect="computed"),
        "refresh": prewarm.measure_latency(lambda: _dash(world, refresh=True), lambda: None, n=3,
                                           release_id=world.release, expect="computed"),
        "hit": prewarm.measure_latency(lambda: _dash(world), lambda: None, n=5, release_id=world.release,
                                       expect="fresh"),
    }
    _age(key, bc.DEFAULT_TTL + 1)
    res["stale"] = prewarm.measure_latency(lambda: _dash(world), lambda: None, n=3, release_id=world.release,
                                           expect="fresh")
    assert res["hit"]["correct_version_rate"] == 1.0 and res["stale"]["correct_version_rate"] == 0.0
    assert res["cold"]["correct_version_rate"] == res["refresh"]["correct_version_rate"] == 1.0
    bad = prewarm.measure_latency(lambda: 1 / 0, lambda: None, n=2, release_id=None, expect="fresh")
    assert bad["errors"] == 2 and bad["n"] == 2
