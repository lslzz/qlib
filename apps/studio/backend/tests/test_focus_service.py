"""Diagnosis stays per stock; account actions come only from the desk plan."""

from __future__ import annotations

import json
from datetime import date

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from page_world import ASOF, CODES, OUTSIDE, make_world, publish

from app.db.database import get_db
from app.db.models import PortfolioPosition
from app.services import focus_service as fs
from app.services import rebalance_service as rs
from app.services.signal_gate import intent_from_plan


@pytest.fixture
def world(tmp_path, monkeypatch):
    return make_world(tmp_path, monkeypatch)


_REAL_SHADOW = rs._load_shadow_curves


def _plan(positions=(), cash=300000.0, changes=None, live=False, suspended=()):
    rows = rs.rank_cross_section(pd.Series({c: 3.0 - i * 0.2 for i, c in enumerate(CODES)}))
    quotes = {c: {"close": 0.0 if c in suspended else 10.0, "change": (changes or {}).get(c, 0.0)} for c in CODES}
    ind = {c: {"name": c, "l1": c, "l2": c} for c in CODES}
    held = [{"instrument": c, "shares": 10000, "avg_cost": 10.0, "entry_date": "2026-12-01"} for c in positions]
    return rs.build_rebalance_plan(
        ranked_rows=rows, positions=held, cash_balance=cash, total_capital=300000.0, topk=2, n_drop=1,
        max_per_l2=1, target_exposure=1.0, use_inverse_vol=False, industry_map=ind, vol_map={}, quotes=quotes,
        live_check=live, signal_asof=ASOF, today=date(2026, 12, 18))


def _intent(inst, plan):
    return intent_from_plan(inst, plan, in_pool=inst in CODES, has_score=True)


def test_same_rank_gives_different_actions_by_account_state():
    top, weak, mid = CODES[0], CODES[-1], CODES[1]
    assert _intent(top, _plan())["action"] == "ENTER"
    full = _plan((top, mid), cash=0.0)
    assert _intent(weak, full)["status"] == "no_change"
    assert _intent(mid, full)["action"] == "EXIT"
    partial = _plan((mid,))
    assert _intent(mid, partial)["held_shares"] == 10000 and _intent(top, partial)["action"] == "ENTER"
    assert _intent(weak, _plan((weak,), cash=0.0, live=True, changes={weak: -0.1}))["status"] == "untradable"
    assert _intent(weak, _plan((weak,), live=True, suspended=(weak,)))["status"] == "untradable"
    assert _intent(top, _plan(suspended=(top,)))["status"] == "untradable"
    assert _intent(top, _plan(live=True, changes={top: 0.1}))["status"] == "untradable"
    assert _intent(OUTSIDE, _plan())["status"] == "out_of_pool"
    assert intent_from_plan(OUTSIDE, _plan(), in_pool=False, has_score=False)["status"] == "no_signal"


def _items(board):
    return {x["instrument"]: x for x in board["watchlist_items"]}


def test_missing_signal_text_names_no_fixed_universe():
    from app.services.signal_gate import resolve_action

    out = resolve_action(qlib_bias="missing", ensemble_side="flat", ensemble_strong=False, missing_pred=True)
    assert out["gate"] == "missing_pred" and "CSI" not in out["detail"]


def test_without_an_account_only_rank_and_evidence_are_shown(world):
    with world.make() as db:
        board = fs.get_focus_board("u", db=db)
    items = _items(board)
    assert board["account_context"]["state"] == "no_context"
    assert {i["account_intent"]["status"] for i in items.values()} == {"no_context"}
    assert all(i["account_intent"]["action"] is None for i in items.values())
    assert items[CODES[0]]["strategy"]["rank"] == 1 and items[CODES[0]]["strategy"]["size"] == len(CODES)
    assert items[CODES[0]]["strategy"]["release_id"] == world.release
    assert items[OUTSIDE]["strategy"]["status"] == "out_of_pool"
    assert items["SH600999"]["strategy"]["status"] == "no_signal"
    assert "BUY" not in items[CODES[0]]["advice"] and items[CODES[0]]["diagnosis"] == "诊断偏强"
    assert _items(fs.get_focus_board("u"))[CODES[0]]["account_intent"]["status"] == "no_context"


def test_intent_matches_the_desk_item_by_item(world):
    with world.make() as db:
        rs.update_portfolio_config(db, {"topk": 2, "n_drop": 1, "cash_balance": 100000.0})
        db.add(PortfolioPosition(instrument=CODES[-1], name="w", shares=5000, avg_cost=10.0, entry_date="2026-11-01"))
        db.commit()
    from app.main import app

    def dep():
        with world.make() as s:
            yield s

    app.dependency_overrides[get_db] = dep
    try:
        with TestClient(app) as c:
            desk = c.get("/api/portfolio/dashboard").json()
            board = c.get("/api/decision/focus").json()
    finally:
        app.dependency_overrides.pop(get_db, None)
    assert board["account_context"]["state"] == "ok"
    assert board["account_context"]["checked_at"] == desk["plan"]["checked_at"]
    ctx = _items(board)
    order = next(o for o in desk["plan"]["buys"] if o["instrument"] == CODES[0])
    got = ctx[CODES[0]]["account_intent"]
    assert (got["action"], got["order_shares"], got["price"]) == (order["action"], order["order_shares"], order["price"])
    assert ctx[CODES[0]]["strategy"]["rank"] == order["rank"]
    assert ctx[CODES[0]]["strategy"]["percentile"] == order["percentile"]
    assert ctx[OUTSIDE]["account_intent"]["status"] == "out_of_pool"
    assert ctx["SH600999"]["account_intent"]["status"] == "no_signal"
    assert board["cache"]["state"] == "computed"


def test_mismatched_desk_release_is_refused(world):
    board = fs.get_focus_board("u")
    with world.make() as db:
        rs.update_portfolio_config(db, {})
        publish(world.cfg, shift=1)
        out = fs.with_account_intent(board, db)
    assert out["account_context"]["state"] == "unavailable"
    assert _items(out)[CODES[0]]["account_intent"]["status"] == "unavailable"


def test_opposite_events_keep_their_own_direction(world, monkeypatch):
    real = fs.probability_event

    def event(name, raw, **kw):
        return {**real(name, raw, **kw), "p_up": 0.2, "direction": "down"}

    real5 = fs.calibrate_from_percentile
    monkeypatch.setattr(fs, "probability_event", event)
    monkeypatch.setattr(fs, "calibrate_from_percentile",
                        lambda pct, **kw: {**real5(pct, **kw), "p_up": 0.8, "direction": "up"})
    ev = _items(fs.get_focus_board("u"))[CODES[0]]["events"]
    assert (ev["up_1d"]["direction"], ev["up_5d"]["direction"]) == ("down", "up")
    assert ev["ret5_rank"].get("p_up") is None and ev["ret5_rank"]["window"] == "T+1→T+5"


def test_shadow_disclosure_separates_gross_net_and_provenance(world, tmp_path):
    w = world
    out = tmp_path / "report_dir" / "portfolio_topk_dropout"
    out.mkdir()
    idx = pd.bdate_range("2026-12-01", periods=3)
    pd.DataFrame({"return": [0.05, 0.02, 0.01], "cost": [0.01, 0.001, 0.002], "bench": 0.0}, index=idx).to_pickle(
        out / "report_normal.pkl")
    try:
        rs._SHADOW_CACHE["data"] = None
        d = _REAL_SHADOW()["disclosure"]
        assert d["kind"] == "legacy_unverified" and d["deal_price"] is None and d["n_days"] == 2
        assert d["gross_return"] == pytest.approx(1.02 * 1.01 - 1)
        assert d["net_return"] == pytest.approx(1.019 * 1.008 - 1)
        assert d["cost_rate_sum"] == pytest.approx(0.003)

        (out / "summary.json").write_text(json.dumps({
            "finished_at": "2026-12-18 21:00:00", "execution": {"deal_price": "close"},
            "signal": {"kind": "research_replay", "release_id": w.release, "forward_dates": 0, "replay_dates": 3}}))
        rs._SHADOW_CACHE["data"] = None
        d = _REAL_SHADOW()["disclosure"]
        assert (d["kind"], d["release_id"], d["deal_price"], d["replay_dates"]) == (
            "research_replay", w.release, "close", 3)
    finally:
        rs._SHADOW_CACHE["data"] = None


def test_one_frozen_release_reads_the_same_everywhere(world, monkeypatch):
    from datetime import datetime

    world.cfg["market"] = {"instruments": "csi300", "execution_instruments": "csi800"}
    with world.make() as db:
        rs.update_portfolio_config(db, {"topk": 2, "n_drop": 1, "cash_balance": 100000.0})
        desk = rs.cached_dashboard(db)
        board = fs.get_focus_board("u", db=db)
    plan = desk["plan"]
    item = _items(board)[CODES[0]]
    for k, v in board["provenance"].items():
        assert plan["provenance"][k] == v == item["strategy"][k], k
    assert item["strategy"]["pool"] == plan["universe"]["label"] == "CSI800 主板执行池"
    assert item["strategy"]["size"] == plan["universe"]["size"] == len(CODES)
    assert item["strategy"]["asof"] == plan["signal_asof"] == ASOF
    ctx = board["account_context"]
    assert ctx["account_version"] == desk["account_version"] and ctx["plan_id"] == plan["binding"]["plan_id"]
    issued = json.loads((rs._plan_dir() / f"{ctx['plan_id']}.json").read_text())
    assert issued["scores_release_id"] == board["provenance"]["scores_release_id"] == world.release
    assert all(p["evidence"] is None and p["evidence_missing"] == "no_report" for p in desk["presets"])

    # 14:50 recheck fetches new quotes and cancels the order that hit the limit.
    world.clock.now = datetime(2026, 12, 18, 14, 50)
    world.quotes.time = "2026-12-18 14:49:58"
    real = rs._fetch_sina_quotes_many
    monkeypatch.setattr(rs, "_fetch_sina_quotes_many",
                        lambda i: {k: {**q, "change": 0.1 if k == CODES[0] else 0.0} for k, q in real(i).items()})
    with world.make() as db:
        again = rs.cached_dashboard(db, live_check=True)["plan"]
    assert again["release_id"] == plan["release_id"] and again["signal_asof"] == plan["signal_asof"]
    assert CODES[0] not in {o["instrument"] for o in again["buys"]}
    assert _intent(CODES[0], again)["status"] == "untradable"
    assert json.loads((rs._plan_dir() / f"{ctx['plan_id']}.json").read_text()) == issued


def test_valuation_prices_do_not_light_up_fills(world):
    from datetime import datetime

    world.clock.now = datetime(2026, 12, 18, 21, 0)
    world.quotes.time = "2026-12-18 15:00:01"
    with world.make() as db:
        rs.update_portfolio_config(db, {"cash_balance": 100000.0})
        db.add(PortfolioPosition(instrument=CODES[0], name="a", shares=1000, avg_cost=10.0, entry_date="2026-11-01"))
        db.commit()
        plan = rs.cached_dashboard(db)["plan"]
        board = fs.get_focus_board("u", db=db)
    assert plan["binding"]["plan_id"] is None and plan["binding"]["blocked"] == "closed"
    assert not any(o["executable"] for o in (*plan["buys"], *plan["sells"], *plan["holds"]))
    assert not _items(board)[CODES[0]]["account_intent"]["executable"]
    hold = next(h for h in plan["holds"] if h["instrument"] == CODES[0])
    assert hold["valuation_use"] == "close" and hold["price_code"] == "closed"


def test_desk_ranking_follows_the_execution_pool(world):
    from pathlib import Path

    world.cfg["market"] = {"execution_instruments": "csi800"}
    d = Path(world.cfg["paths"]["provider_uri"]) / "instruments"
    d.mkdir(parents=True)
    (d / "csi800.txt").write_text("".join(f"{c}\t2020-01-01\t2099-12-31\n" for c in CODES[2:]))
    _, asof, rows = rs.load_signal_snapshot()
    assert asof == ASOF and [r["instrument"] for r in rows] == CODES[2:]
    with world.make() as db:
        assert rs.get_portfolio_dashboard(db)["plan"]["universe"]["membership"] == "verified"
    (d / "csi800.txt").write_text(f"{CODES[0]}\t2020-01-01\t2021-01-01\n")
    assert len(rs.load_signal_snapshot()[2]) == len(CODES)
    assert rs._SIGNAL_CACHE["scope"]["membership"] == "membership_expired"
