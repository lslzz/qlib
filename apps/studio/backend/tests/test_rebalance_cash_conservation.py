"""Paper ledger conservation, shared order rules and fill provenance."""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker

from app.db.database import Base, get_db, migrate_trade_columns
from app.db.models import PortfolioConfig, PortfolioNavSnapshot, PortfolioPosition, PortfolioTrade
from app.services import order_rules as rules
from app.services import rebalance_service as rs

DAY = "2026-12-18"


def test_order_rules_include_commission():
    assert rules.affordable_shares(10.0, 1000.0) == 0
    assert rules.affordable_shares(10.0, 1005.0, 300) == 100
    with pytest.raises(ValueError, match="现金不足"):
        rules.settle("BUY", 100, 10.0, cash=1000.0, held=0, clip=False)
    fill = rules.settle("BUY", 300, 10.0, cash=2010.0, held=0, clip=True)
    assert fill.shares == 200 and fill.clipped and fill.cash_after == pytest.approx(5.0)
    with pytest.raises(ValueError, match="可卖持仓不足"):
        rules.settle("SELL", 200, 10.0, cash=0.0, held=100, clip=False)


def _plan(cash, positions=(), quotes=None, **kw):
    ranked = [{"instrument": "SH600183", "score": 2.0, "rank": 1, "percentile": 100.0}]
    ind = {"SH600183": {"name": "a", "l1": "x", "l2": "y"}, "SH600000": {"name": "b", "l1": "z", "l2": "w"}}
    return rs.build_rebalance_plan(
        ranked_rows=ranked, positions=list(positions), cash_balance=cash, total_capital=300000.0, topk=1, n_drop=1,
        max_per_l2=1, target_exposure=1.0, use_inverse_vol=False, industry_map=ind, vol_map={},
        quotes=quotes if quotes is not None else {"SH600183": {"close": 10.0, "change": 0.0}},
        signal_asof="2026-12-17", today=date(2026, 12, 18), **kw)


def test_plan_never_spends_more_than_cash():
    assert _plan(1000.0)["buys"] == []
    p = _plan(2000.0)
    assert p["buys"][0]["order_shares"] == 100 and p["summary"]["post_cash_balance"] == pytest.approx(995.0)
    empty = _plan(0.0)
    assert empty["summary"]["total_equity"] == 0 and empty["buys"] == []
    held = [{"instrument": "SH600183", "shares": 100, "avg_cost": 10.0}]
    add = _plan(3003.0, held)
    assert add["summary"]["post_cash_balance"] >= 0


def test_reference_prices_do_not_create_orders():
    held = [{"instrument": "SH600000", "shares": 1000, "avg_cost": 10.0}]
    p = _plan(100000.0, held, quotes={}, fallback_prices={"SH600183": 10.0})
    assert p["buys"] == [] and p["sells"] == []
    assert p["holds"][0]["price_source"] == "avg_cost" and not p["holds"][0]["executable"]
    assert p["summary"]["valuation"] == "reference"
    fresh = _plan(100000.0, quotes={}, fallback_prices={"SH600183": 10.0})
    assert fresh["buys"] == [] and fresh["skipped_candidates"][0]["tag"] == "NO_EXECUTABLE_PRICE"


def test_quote_freshness():
    now = datetime(2026, 12, 18, 14, 45)
    ok = rs.classify_quote({"close": 10.0, "quote_time": f"{DAY} 14:44:00"}, session=DAY, now=now, phase="trading")
    assert ok["executable"]
    for q in ({"close": 10.0}, {"close": 10.0, "quote_time": "2026-12-17 15:00:00"},
              {"close": 10.0, "quote_time": f"{DAY} 14:00:00"}, {"close": 0.0, "quote_time": f"{DAY} 14:44:00"}):
        assert not rs.classify_quote(q, session=DAY, now=now, phase="trading")["executable"]
    late = datetime(2026, 12, 19, 10, 0)
    close = rs.classify_quote({"close": 10.0, "quote_time": f"{DAY} 15:00:01"}, session=DAY, now=late,
                              phase=rs.market_phase(late, [DAY, "2026-12-21"]))
    assert not close["executable"] and close["valuation"] == "close" and close["code"] == "holiday"


@pytest.fixture
def ledger(tmp_path: Path, monkeypatch):
    eng = create_engine(f"sqlite:///{tmp_path / 'p.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(eng)
    make = sessionmaker(autocommit=False, autoflush=False, bind=eng)
    quotes = {i: {"name": i, "close": 10.0, "change": 0.0, "quote_time": f"{DAY} 14:44:30"}
              for i in ("SH600183", "SH600000", "SH000300")}
    monkeypatch.setattr(rs, "_now", lambda: datetime(2026, 12, 18, 14, 45))
    monkeypatch.setattr(rs, "_session_days", lambda: ["2026-12-17", DAY])
    monkeypatch.setattr(rs, "_fetch_sina_quotes_many", lambda i: {x: quotes.get(x, {}) for x in i})
    monkeypatch.setattr(rs, "load_industry_map", lambda auto_refresh=True: ({}, {}))
    monkeypatch.setattr(rs, "load_latest_signal_rankings", lambda: ("2026-12-17", [
        {"instrument": "SH600183", "score": 2.0, "rank": 1, "percentile": 100.0, "total_universe": 1}]))
    monkeypatch.setattr(rs, "load_vol_20d", lambda i, a: {})
    monkeypatch.setattr(rs, "compute_regime_exposure", lambda *a, **k: rs.classify_regime_exposure(None, None, None, None))
    monkeypatch.setattr(rs, "_load_reference_prices", lambda i, a: {})
    monkeypatch.setattr(rs, "_load_shadow_curves", lambda: {"available": False, "curves": [], "summary": {}})
    monkeypatch.setattr(rs, "screen_fundamentals_batch", lambda *a, **k: {})
    monkeypatch.setattr(rs, "screen_events_batch", lambda *a, **k: {})
    monkeypatch.setattr(rs, "_release_id", lambda: "rel-9")
    monkeypatch.setattr(rs, "signal_owner", lambda r, a: {"scores_release_id": "owner-1", "scores_status": "official"})
    monkeypatch.setattr(rs, "_plan_dir", lambda: tmp_path / "plans")
    monkeypatch.setattr(rs, "_corporate_actions", lambda since, day: [])

    def dep():
        s = make()
        try:
            yield s
        finally:
            s.close()

    from app.main import app

    app.dependency_overrides[get_db] = dep
    try:
        with TestClient(app) as c:
            yield c, make, quotes
    finally:
        app.dependency_overrides.pop(get_db, None)


def _order(side="BUY", shares=100, price=10.0, inst="SH600183", **kw):
    return {"instrument": inst, "side": side, "shares": shares, "price": price, **kw}


_N = iter(range(10**6))


def _issue(make, orders, asof="2026-12-17"):
    """A server plan offering exactly ``orders``."""
    with make() as s:
        cfg = rs.get_config(s)
        plan = {"signal_asof": asof, "sells": [], "buys": []}
        for o in orders:
            plan["sells" if o["side"] == "SELL" else "buys"].append(
                {"instrument": o["instrument"], "order_shares": o["shares"], "executable": True})
        b = rs.issue_plan(plan, account_key=rs.DEFAULT_ACCOUNT, release_id=rs._release_id(),
                          owner=rs.signal_owner(rs._release_id(), asof), version=rs.account_version(s, cfg))
    assert b["plan_id"], b
    return {**rs.binding_of({"binding": b}), "orders": orders, "idempotency_key": f"auto-key-{next(_N):04d}"}


def _sim(c, make, *orders):
    return c.post("/api/portfolio/execute", json=_issue(make, list(orders)))


def _state(make):
    with make() as s:
        cfg = s.query(PortfolioConfig).one()
        pos = {p.instrument: p.shares for p in s.query(PortfolioPosition)}
        return cfg.cash_balance, pos, s.query(PortfolioTrade).order_by(PortfolioTrade.id).all()


def test_uninitialized_account_is_read_only(ledger):
    c, make, _ = ledger
    body = c.get("/api/portfolio/dashboard").json()
    assert body["config"]["initialized"] is False and body["plan"]["summary"]["preview"] is True
    assert all(p["backtest_ref"] is None and p["evidence"] is None for p in body["presets"])
    assert c.post("/api/portfolio/execute", json={"orders": [_order()]}).status_code == 400
    assert c.post("/api/portfolio/snapshot").status_code == 409
    with make() as s:
        assert s.query(PortfolioConfig).count() == 0
    assert c.put("/api/portfolio/config", json={"cash_balance": 0}).json()["config"]["initialized"] is True
    zero = c.get("/api/portfolio/dashboard").json()["plan"]
    assert zero["summary"]["total_equity"] == 0 and zero["buys"] == []
    c.put("/api/portfolio/config", json={"total_capital": 200000})
    assert _state(make)[0] == 0


def test_simulated_fills_use_live_quotes_and_clip(ledger):
    c, make, _ = ledger
    c.put("/api/portfolio/config", json={"cash_balance": 2500})
    r = _sim(c, make, _order(shares=200, price=1.0), _order(shares=200, inst="SH600000"))
    out = r.json()
    assert r.status_code == 200 and out["executed_count"] == 1
    t = out["executed"][0]
    assert (t["price"], t["source"], t["price_source"], t["release_id"]) == (10.0, "simulated", "sina_quote", "rel-9")
    assert out["skipped"][0]["instrument"] == "SH600000"
    cash, pos, _ = _state(make)
    assert cash == pytest.approx(495.0) and pos == {"SH600183": 200}


def test_manual_fill_rules_are_atomic(ledger):
    c, make, quotes = ledger
    c.put("/api/portfolio/config", json={"cash_balance": 1000})
    r = c.post("/api/portfolio/execute", json={"source": "manual", "trade_date": DAY, "orders": [_order()]})
    assert r.status_code == 400 and "现金不足" in r.json()["detail"]
    c.put("/api/portfolio/config", json={"cash_balance": 3000})
    r = c.post("/api/portfolio/execute", json={"source": "manual", "trade_date": DAY, "orders": [_order(shares=200), _order(shares=100)]})
    assert r.status_code == 400
    assert _state(make)[:2] == (3000.0, {})
    r = c.post("/api/portfolio/execute", json={"source": "manual", "idempotency_key": "manual-0001",
                                               "trade_date": "2026-12-17", "orders": [
        _order(shares=200, price=9.5, commission=0.0, filled_at="2026-12-17 10:00:00")]})
    assert r.status_code == 200
    quotes["SH600183"]["close"] = 12.0
    c.post("/api/portfolio/snapshot", json=None, params={"snap_date": DAY})
    cash, pos, trades = _state(make)
    assert cash == pytest.approx(1100.0) and pos == {"SH600183": 200}
    t = trades[0]
    assert (t.price, t.commission, t.source, t.price_source, t.filled_at) == (9.5, 0.0, "manual", "user_input",
                                                                              "2026-12-17 10:00:00")
    r = c.post("/api/portfolio/execute", json={"source": "manual", "trade_date": DAY, "orders": [_order("SELL", 300)]})
    assert r.status_code == 400
    r = c.post("/api/portfolio/execute", json={"source": "manual", "trade_date": DAY, "orders": [_order("SELL", 50)]})
    cash, pos, trades = _state(make)
    assert pos == {"SH600183": 150}
    flow = sum((t.amount if t.side == "SELL" else -t.amount) - t.commission for t in trades)
    assert cash == pytest.approx(3000 + flow)


def test_dedupe_key_replays_and_conflicts(ledger):
    c, make, _ = ledger
    c.put("/api/portfolio/config", json={"cash_balance": 10000})
    body = _issue(make, [_order()])
    assert c.post("/api/portfolio/execute", json=body).json()["executed_count"] == 1
    again = c.post("/api/portfolio/execute", json=body).json()
    assert again["duplicate"] and again["executed_count"] == 0
    clash = c.post("/api/portfolio/execute", json={**body, "orders": [_order(shares=200)]})
    assert clash.status_code == 409
    auto = {"source": "manual", "trade_date": DAY, "orders": [_order(inst="SH600000")]}
    c.post("/api/portfolio/execute", json=auto)
    assert c.post("/api/portfolio/execute", json=auto).json()["duplicate"]
    assert len(_state(make)[2]) == 2


def test_stale_quotes_block_fills_and_valuation(ledger):
    c, make, quotes = ledger
    c.put("/api/portfolio/config", json={"cash_balance": 10000})
    _sim(c, make, _order())
    quotes["SH600000"]["quote_time"] = "2026-12-17 15:00:00"
    r = _sim(c, make, _order(inst="SH600000"))
    assert r.status_code == 400 and "过期" in r.json()["detail"]
    del quotes["SH600183"]
    r = c.post("/api/portfolio/execute", json={"source": "manual", "trade_date": DAY, "orders": [_order(inst="SH600000")]})
    assert r.json()["total_equity"] is None and r.json()["nav_snapshot"]["instruments"] == ["SH600183", "SH600000"]
    assert c.post("/api/portfolio/snapshot").status_code == 409
    with make() as s:
        assert s.query(PortfolioNavSnapshot).count() == 0


def test_preset_evidence_requires_matching_report(tmp_path, monkeypatch):
    from app.services.production.weekly_replay import PROTOCOL

    monkeypatch.setattr(rs, "load_pipeline_config", lambda: {"paths": {"state_dir": str(tmp_path)}})
    run = {"annualized_return": 0.1, "max_drawdown": -0.05, "total_fees": 1.0, "start": "a", "end": "b",
           "n_rebalances": 3, "total_return": 0.2, "n_filled": 7}
    rep = {"ok": True, "protocol": PROTOCOL, "finished_at": "t", "signal": {"kind": "research_replay"},
           "params": {"topk": 10, "n_drop": 3, "max_per_l2": 2, "rebalance_weekday": 4},
           "runs": {"dynamic": run, "frozen": run}}
    (tmp_path / "last_weekly_replay.json").write_text(json.dumps(rep))
    by = {p["id"]: p for p in rs.presets_with_evidence()}
    assert by["top10"]["evidence"] is None and by["top10"]["evidence_missing"]
    (tmp_path / "last_weekly_replay.json").write_text(json.dumps({**rep, "protocol": "old"}))
    assert all(p["evidence_missing"] == "protocol:old" for p in rs.presets_with_evidence())


def test_trade_column_migration_is_idempotent(tmp_path):
    eng = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    with eng.begin() as conn:
        conn.execute(text("CREATE TABLE portfolio_trades (id INTEGER PRIMARY KEY, side TEXT)"))
        conn.execute(text("INSERT INTO portfolio_trades (side) VALUES ('BUY')"))
    migrate_trade_columns(eng)
    migrate_trade_columns(eng)
    assert "dedupe_key" in {c["name"] for c in inspect(eng).get_columns("portfolio_trades")}
    with eng.connect() as conn:
        assert conn.execute(text("SELECT source FROM portfolio_trades")).scalar() is None


def test_fills_stay_bound_to_the_reviewed_release(ledger, monkeypatch):
    c, make, _ = ledger
    c.put("/api/portfolio/config", json={"cash_balance": 10000})
    body = _issue(make, [_order()])
    assert c.post("/api/portfolio/execute", json=body).json()["executed"][0]["release_id"] == "rel-9"
    monkeypatch.setattr(rs, "_release_id", lambda: "rel-10")
    assert c.post("/api/portfolio/execute", json=body).json()["duplicate"]
    assert c.post("/api/portfolio/execute", json={**body, "idempotency_key": "rel-batch-2"}).status_code == 409
    bad = {"source": "manual", "trade_date": DAY, "release_id": "../x", "orders": [_order()]}
    assert c.post("/api/portfolio/execute", json=bad).status_code == 400
    assert len(_state(make)[2]) == 1


def _manual(c, order, day=DAY):
    return c.post("/api/portfolio/execute", json={"source": "manual", "trade_date": day, "orders": [order]})


def test_same_day_buys_cannot_be_sold(ledger):
    c, make, _ = ledger
    c.put("/api/portfolio/config", json={"cash_balance": 10000})
    assert _sim(c, make, _order(shares=200)).status_code == 200
    before = _state(make)[:2]
    r = _sim(c, make, _order("SELL", 200))
    assert r.status_code == 400 and "T+1" in r.json()["detail"]
    r = _manual(c, _order("SELL", 100))
    assert r.status_code == 400 and "T+1" in r.json()["detail"]
    # A backdated sale cannot release them either.
    assert _manual(c, _order("SELL", 100), "2026-12-17").status_code == 400
    assert _state(make)[:2] == before and len(_state(make)[2]) == 1


def test_only_settled_shares_are_sellable(ledger):
    c, make, _ = ledger
    c.put("/api/portfolio/config", json={"cash_balance": 10000})
    assert _manual(c, _order(shares=100), "2026-12-17").status_code == 200
    assert _sim(c, make, _order(shares=200)).status_code == 200
    r = _manual(c, _order("SELL", 200))
    assert r.status_code == 400 and "今日可卖 100 股" in r.json()["detail"]
    assert _sim(c, make, _order("SELL", 300), _order("SELL", 100)).status_code == 400
    out = _sim(c, make, _order("SELL", 300)).json()
    assert out["clipped"][0]["filled"] == 100
    r = _sim(c, make, _order("SELL", 100))
    assert r.status_code == 400 and "T+1" in r.json()["detail"]
    assert _state(make)[1] == {"SH600183": 200}


def test_shares_settle_on_the_next_day(ledger, monkeypatch):
    c, make, quotes = ledger
    c.put("/api/portfolio/config", json={"cash_balance": 10000})
    _sim(c, make, _order())
    nxt = "2026-12-21"
    monkeypatch.setattr(rs, "_now", lambda: datetime(2026, 12, 21, 14, 45))
    monkeypatch.setattr(rs, "_session_days", lambda: [DAY, nxt])
    for q in quotes.values():
        q["quote_time"] = f"{nxt} 14:44:30"
    assert c.post("/api/portfolio/execute", json=_issue(make, [_order("SELL", 100)], DAY)).json()["executed_count"] == 1
    assert _state(make)[1] == {}


def test_plan_does_not_sell_locked_shares(ledger):
    held = [{"instrument": "SH600000", "shares": 1000, "avg_cost": 10.0, "locked_shares": 1000}]
    quotes = {i: {"close": 10.0, "change": 0.0} for i in ("SH600183", "SH600000")}
    p = _plan(0.0, held, quotes=quotes)
    assert p["sells"] == [] and p["buys"] == [] and "T+1" in p["holds"][0]["note"]
    big = [{"instrument": "SH600183", "shares": 2000, "avg_cost": 10.0, "locked_shares": 1000}]
    ranked = [{"instrument": "SH600183", "score": 2.0, "rank": 1, "percentile": 100.0}]
    kw = dict(ranked_rows=ranked, positions=big, cash_balance=0.0, total_capital=20000.0, topk=1, n_drop=0,
              max_per_l2=1, target_exposure=0.2, use_inverse_vol=False, industry_map={}, vol_map={},
              quotes=quotes, signal_asof="2026-12-17", today=date(2026, 12, 18))
    trim = rs.build_rebalance_plan(**kw)["sells"][0]
    assert (trim["order_shares"], trim["target_shares"]) == (1000, 1000)

    c, make, _ = ledger
    c.put("/api/portfolio/config", json={"cash_balance": 30000, "topk": 1, "n_drop": 1})
    _sim(c, make, _order(shares=1000, inst="SH600000"))
    plan = c.get("/api/portfolio/dashboard").json()["plan"]
    assert plan["sells"] == [] and plan["holds"][0]["sellable_shares"] == 0


@pytest.mark.parametrize("now,quote,code", [
    ("2026-12-18 21:00:00", "2026-12-18 15:00:01", "closed"),
    ("2026-12-18 12:00:00", "2026-12-18 11:30:00", "lunch"),
    ("2026-12-18 09:20:00", "2026-12-18 09:19:00", "pre_open"),
    ("2026-12-19 10:00:00", "2026-12-18 15:00:00", "holiday"),
    ("2026-12-18 10:00:00", "2026-12-18 10:01:00", "future_quote"),
    ("2026-12-18 13:01:00", "2026-12-18 11:29:00", "quote_too_old"),
    ("2026-12-18 09:31:00", "2026-12-18 09:25:00", "other_window"),
    ("2026-12-22 10:00:00", "2026-12-21 15:00:00", "calendar_unknown"),
])
def test_quotes_outside_trading_cannot_fill(now, quote, code):
    t = datetime.fromisoformat(now)
    days = ["2026-12-17", DAY, "2026-12-21"]
    session = [d for d in days if f"{d} 09:15:00" <= now][-1]
    out = rs.classify_quote({"close": 10.0, "quote_time": quote}, session=session, now=t,
                            phase=rs.market_phase(t, days))
    assert not out["executable"] and out["code"] == code and out["display"]


def test_suspension_and_side_limits_block_fills(ledger):
    from app.services.leader_service import _parse_sina_payload

    parts = ["x", "0.000", "10.0", "10.0", "0", "0", "0", "0", "0", "0"] + ["0"] * 20 + [DAY, "10:00:00", "03", ""]
    assert _parse_sina_payload(",".join(parts))["suspended"]
    parts[1], parts[8], parts[32] = "10.0", "1000", "00"
    assert not _parse_sina_payload(",".join(parts))["suspended"]
    c, make, quotes = ledger
    c.put("/api/portfolio/config", json={"cash_balance": 10000})
    quotes["SH600183"]["suspended"] = True
    assert "suspended" in _sim(c, make, _order()).json()["detail"]
    quotes["SH600183"].update(suspended=False, change=0.1)
    assert "涨停" in _sim(c, make, _order()).json()["detail"]
    quotes["SH600183"]["change"] = None
    assert "涨跌幅" in _sim(c, make, _order()).json()["detail"]
    assert _state(make)[2] == []


def test_simulated_fills_require_the_issued_plan(ledger, monkeypatch):
    c, make, _ = ledger
    c.put("/api/portfolio/config", json={"cash_balance": 100000, "topk": 1, "n_drop": 1})
    plan = c.get("/api/portfolio/dashboard").json()["plan"]
    o = plan["buys"][0]
    body = {**rs.binding_of(plan), "orders": [_order(shares=o["order_shares"])], "idempotency_key": "plan-key-01"}
    assert body["scores_release_id"] == "owner-1" and body["review_deadline"] == f"{DAY} 14:55:00"
    post = lambda b: c.post("/api/portfolio/execute", json=b)  # noqa: E731
    for k in (*rs.BINDING, "idempotency_key"):
        assert post({x: v for x, v in body.items() if x != k}).status_code == 400, k
    assert post({**body, "signal_asof": "2026-12-16"}).status_code == 409
    assert post({**body, "scores_release_id": "other"}).status_code == 409
    assert post({**body, "plan_id": "plan-unknown"}).status_code == 409
    assert post({**body, "orders": [_order(shares=o["order_shares"] - 100)]}).status_code == 400
    assert post({**body, "orders": [_order(inst="SH600000")]}).status_code == 400
    monkeypatch.setattr(rs, "_now", lambda: datetime(2026, 12, 18, 14, 55))
    assert "截止" in post(body).json()["detail"]
    monkeypatch.setattr(rs, "_now", lambda: datetime(2026, 12, 18, 14, 45))
    c.put("/api/portfolio/config", json={"cash_balance": 90000})
    assert "账户已变化" in post(body).json()["detail"]
    assert _state(make)[2] == []
    plan = c.get("/api/portfolio/dashboard").json()["plan"]
    o = plan["buys"][0]
    ok = post({**rs.binding_of(plan), "orders": [_order(shares=o["order_shares"])], "idempotency_key": "plan-key-02"})
    assert ok.status_code == 200 and ok.json()["executed"][0]["signal_asof"] == "2026-12-17"


def test_no_plan_is_issued_without_owner_or_outside_hours(ledger, monkeypatch):
    c, make, quotes = ledger
    c.put("/api/portfolio/config", json={"cash_balance": 100000})
    monkeypatch.setattr(rs, "signal_owner", lambda r, a: {"scores_release_id": None, "scores_status": "legacy_unverified"})
    b = c.get("/api/portfolio/dashboard?refresh=true").json()["plan"]["binding"]
    assert b["plan_id"] is None and b["blocked"] == "owner:legacy_unverified"
    monkeypatch.setattr(rs, "signal_owner", lambda r, a: {"scores_release_id": "o", "scores_status": "official"})
    monkeypatch.setattr(rs, "_now", lambda: datetime(2026, 12, 18, 21, 0))
    for q in quotes.values():
        q["quote_time"] = f"{DAY} 15:00:01"
    plan = c.get("/api/portfolio/dashboard").json()["plan"]
    assert plan["binding"]["plan_id"] is None and plan["binding"]["blocked"] == "closed"
    # The evening view still drafts orders for review and manual entry, none of them fillable.
    assert plan["buys"] and all(not o["executable"] and o["price_code"] == "closed" for o in plan["buys"])
    o = plan["buys"][0]
    sim = c.post("/api/portfolio/execute", json={**rs.binding_of(plan), "orders": [_order(shares=o["order_shares"])],
                                                 "idempotency_key": "evening-01"})
    assert sim.status_code == 400 and _state(make)[2] == []
    assert _manual(c, _order(shares=100)).json()["executed"][0]["source"] == "manual"


def test_off_session_preview_needs_a_current_session_quote():
    now = datetime(2026, 12, 18, 21, 0)
    held = [{"instrument": "SH600000", "shares": 1000, "avg_cost": 10.0, "entry_date": "2026-11-01"}]

    def plan(stamp):
        quotes = {i: {"close": 10.0, "change": 0.0, "quote_time": stamp} for i in ("SH600183", "SH600000")}
        pricing = {i: rs.classify_quote(q, session=DAY, now=now, phase="closed") for i, q in quotes.items()}
        return _plan(100000.0, held, quotes=quotes, pricing=pricing)

    ok = plan(f"{DAY} 15:00:01")
    assert [o["instrument"] for o in ok["sells"]] == ["SH600000"] and [o["instrument"] for o in ok["buys"]] == ["SH600183"]
    assert not any(o["executable"] for o in ok["sells"] + ok["buys"])
    stale = plan("2026-12-17 15:00:00")
    assert stale["sells"] == [] and stale["buys"] == []


def test_manual_fills_need_their_own_date_and_source(ledger):
    c, make, _ = ledger
    c.put("/api/portfolio/config", json={"cash_balance": 10000})
    assert c.post("/api/portfolio/execute", json={"source": "manual", "orders": [_order()]}).status_code == 400
    mixed = {"source": "manual", "trade_date": DAY, "orders": [_order(), _order(source="simulated")]}
    assert c.post("/api/portfolio/execute", json=mixed).status_code == 400
    t = _manual(c, _order()).json()["executed"][0]
    assert t["source"] == "manual" and t["release_id"] is None and t["dedupe_key"].startswith("manual:")


def _race(make, calls):
    import threading

    gate, out = threading.Barrier(len(calls)), [None] * len(calls)

    def run(i, fn):
        with make() as s:
            gate.wait()
            try:
                out[i] = fn(s)
            except Exception as e:  # noqa: BLE001
                out[i] = e

    ts = [threading.Thread(target=run, args=(i, f)) for i, f in enumerate(calls)]
    [t.start() for t in ts]
    [t.join(30) for t in ts]
    return out


def test_concurrent_requests_on_separate_connections(ledger, monkeypatch):
    import contextlib

    c, make, _ = ledger
    c.put("/api/portfolio/config", json={"cash_balance": 1500})
    monkeypatch.setattr(rs, "_LEDGER_LOCK", contextlib.nullcontext())

    def manual(key, shares=100, side="BUY", day=DAY):
        return lambda s: rs.execute_rebalance_orders(s, [_order(side, shares)], source="manual", trade_date=day,
                                                     idempotency_key=key)

    res = _race(make, [manual("same-key-1", day="2026-12-17")] * 4)
    assert sorted(r["duplicate"] for r in res) == [False, True, True, True]
    assert len(_state(make)[2]) == 1
    res = _race(make, [manual("same-key-1", 200, day="2026-12-17"), manual("same-key-1", day="2026-12-17")])
    assert isinstance(res[0], rs.LedgerConflict) and res[1]["duplicate"]

    res = _race(make, [manual(f"sell-key-{i}", side="SELL") for i in range(4)])
    assert sum(isinstance(r, dict) for r in res) == 1
    res = _race(make, [manual(f"buy-key-{i}") for i in range(4)])
    assert sum(isinstance(r, dict) for r in res) == 1
    with make() as s:
        rec = rs.reconcile_ledger(s)
    assert rec["ok"] and rec["difference"] == 0 and rec["cash_balance"] >= 0


def test_failed_batch_rolls_back_request_and_journal(ledger, monkeypatch):
    from app.db.models import PortfolioLedgerEvent, PortfolioOrderRequest

    c, make, _ = ledger
    c.put("/api/portfolio/config", json={"cash_balance": 10000})
    with make() as s:
        n = s.query(PortfolioLedgerEvent).count()
    real = rs._journal

    def boom(*a, **k):
        real(*a, **k)
        raise RuntimeError("crash")

    monkeypatch.setattr(rs, "_journal", boom)
    body = _issue(make, [_order()])
    with make() as s, pytest.raises(RuntimeError):
        rs.execute_rebalance_orders(s, body.pop("orders"), **body)
    with make() as s:
        assert s.query(PortfolioOrderRequest).count() == 0 and s.query(PortfolioLedgerEvent).count() == n
    assert _state(make)[:2] == (10000.0, {})


def test_nav_is_rebuilt_from_the_valuation_day(ledger, monkeypatch):
    from app.db.models import PortfolioNavRevision

    c, make, quotes = ledger
    thu, mon = "2026-12-17", "2026-12-21"
    monkeypatch.setattr(rs, "_session_days", lambda: [thu, DAY, mon])
    monkeypatch.setattr(rs, "_now", lambda: datetime(2026, 12, 17, 16, 0))
    c.put("/api/portfolio/config", json={"cash_balance": 10000})
    monkeypatch.setattr(rs, "_now", lambda: datetime(2026, 12, 18, 14, 45))
    assert _sim(c, make, _order(shares=500)).status_code == 200

    monkeypatch.setattr(rs, "_now", lambda: datetime(2026, 12, 18, 21, 0))
    for q in quotes.values():
        q["quote_time"] = f"{DAY} 15:00:01"
    fri = c.post("/api/portfolio/snapshot").json()
    assert fri["snap_date"] == DAY and fri["position_count"] == 1 and fri["total_equity"] == pytest.approx(9995.0)
    assert c.post("/api/portfolio/snapshot").json()["unchanged"]

    monkeypatch.setattr(rs, "_now", lambda: datetime(2026, 12, 21, 10, 0))
    back = c.post(f"/api/portfolio/snapshot?snap_date={thu}").json()
    assert back["position_count"] == 0 and back["cash_balance"] == 10000.0 and back["benchmark_status"] == "unavailable"
    assert c.post(f"/api/portfolio/snapshot?snap_date={mon}").status_code == 409
    with make() as s:
        assert rs.record_daily_nav_snapshot(s, snap_date=mon)["reason"] == "session_not_closed"
    monkeypatch.setattr(rs, "_load_reference_prices", lambda i, a: {x: {"price": 11.0, "time": DAY} for x in i})
    again = c.post(f"/api/portfolio/snapshot?snap_date={DAY}").json()
    assert again["revision"] == 1 and again["total_equity"] == pytest.approx(10495.0)
    with make() as s:
        revs = s.query(PortfolioNavRevision).filter_by(snap_date=DAY).order_by(PortfolioNavRevision.revision).all()
        assert [r.source for r in revs] == ["close_valuation", "close_valuation"]
        assert json.loads(revs[0].body)["total_equity"] == pytest.approx(9995.0)
    assert c.get("/api/portfolio/reconcile").json()["ok"]


def test_unreconstructible_and_stale_valuations(ledger, monkeypatch):
    c, make, quotes = ledger
    monkeypatch.setattr(rs, "_session_days", lambda: ["2026-12-16", "2026-12-17", DAY])
    monkeypatch.setattr(rs, "_now", lambda: datetime(2026, 12, 17, 16, 0))
    c.put("/api/portfolio/config", json={"cash_balance": 10000})
    c.post("/api/portfolio/positions", json={"instrument": "SH600183", "shares": 100, "avg_cost": 10.0})
    monkeypatch.setattr(rs, "_now", lambda: datetime(2026, 12, 18, 16, 0))
    with make() as s:
        assert rs.record_daily_nav_snapshot(s, snap_date="2026-12-16")["detail"] == "before_journal"
        monkeypatch.setattr(rs, "_corporate_actions", lambda since, day: ["SH600183"])
        assert rs.record_daily_nav_snapshot(s)["detail"] == "corporate_action_unbooked"
    r = c.post("/api/portfolio/corporate-actions", json={"instrument": "SH600183", "day": DAY, "cash": 20.0})
    assert r.json()["cash_balance"] == 10020.0
    monkeypatch.setattr(rs, "_corporate_actions", lambda since, day: [i for i, d in since.items() if d < day])
    monkeypatch.setattr(rs, "_load_reference_prices", lambda i, a: {"SH600183": {"price": 9.0, "time": "2026-12-17"}})
    with make() as s:
        out = rs.record_daily_nav_snapshot(s)
        assert out["stale_marks"] == {"SH600183": "2026-12-17"} and out["total_equity"] == 10920.0
        assert rs.reconcile_ledger(s)["corporate_actions"] == 20.0
        s.query(PortfolioPosition).one().shares = 300
        s.commit()
        assert rs.record_daily_nav_snapshot(s)["detail"] == "journal_mismatch"


def test_booked_and_refused_batches_keep_their_decision(ledger):
    c, make, quotes = ledger
    assert c.post("/api/portfolio/execute", json={"orders": [_order()]}).status_code == 400
    assert c.get("/api/portfolio/decisions").json()["items"] == []
    c.put("/api/portfolio/config", json={"cash_balance": 2500})
    c.get("/api/portfolio/dashboard?live_check=true")
    assert c.get("/api/portfolio/decisions").json()["items"] == []

    body = _issue(make, [_order(shares=200), _order(shares=200, inst="SH600000")])
    quotes["SH600000"]["change"] = 0.1
    for _ in range(2):
        assert c.post("/api/portfolio/execute", json=body).status_code == 400
    quotes["SH600000"]["change"] = 0.0
    assert c.post("/api/portfolio/execute", json=body).status_code == 200
    assert c.post("/api/portfolio/execute", json=body).json()["duplicate"]
    for f in rs._plan_dir().glob("plan-*.json"):
        f.unlink()

    booked, refused = c.get("/api/portfolio/decisions").json()["items"]
    assert refused["kind"] == "order_refused" and "涨停" in refused["body"]["reason"]
    assert refused["body"]["plan"]["release_id"] == "rel-9" and refused["body"]["cash"] == 2500
    assert booked["kind"] == "order_booked" and booked["plan_id"] == body["plan_id"]
    assert booked["body"]["plan"]["decision"]["buys"][0]["order_shares"] == 200
    assert booked["body"]["skipped"][0]["instrument"] == "SH600000"
    assert booked["body"]["holdings"] == {"SH600183": 200}


def test_scheduled_decision_is_kept_without_fills(ledger, monkeypatch):
    c, make, _ = ledger
    monkeypatch.setattr(rs, "load_signal_snapshot", lambda r=None: ("rel-9", *rs.load_latest_signal_rankings()))
    q = {"SH600183": {"name": "a", "close": 10.0, "change": 0.0, "ts": f"{DAY} 14:44:00"}}

    def rec(stage, quotes=q):
        with make() as s:
            return rs.record_scheduled_decision(s, stage, DAY, quotes, {}, "sha")

    assert rec("plan")["reason"] == "account_not_initialized"
    c.put("/api/portfolio/config", json={"cash_balance": 100000})
    assert rec("review")["reason"] == "scheduled_plan_missing"
    first = rec("plan")
    assert first["ok"] and first["orders"] == 1 and first["blocked"] is None
    assert rec("plan")["duplicate"]
    up = {"SH600183": {**q["SH600183"], "change": 0.1}}
    assert rec("review", up)["cancelled"] == 1
    review, plan = c.get(f"/api/portfolio/decisions?day={DAY}").json()["items"]
    assert plan["kind"] == "scheduled_plan" and plan["body"]["decision"]["buys"][0]["instrument"] == "SH600183"
    assert review["body"]["plan_event"] == plan["event_key"] and review["body"]["orders"][0]["reason"] == "limit_up"
    assert _state(make)[:2] == (100000.0, {})


def test_scheduled_decision_without_orders_is_still_recorded(ledger, monkeypatch):
    c, make, _ = ledger
    monkeypatch.setattr(rs, "load_signal_snapshot", lambda r=None: ("rel-9", *rs.load_latest_signal_rankings()))
    c.put("/api/portfolio/config", json={"cash_balance": 0})
    with make() as s:
        out = rs.record_scheduled_decision(s, "plan", DAY, {}, {}, "sha")
        assert out["ok"] and out["orders"] == 0
        assert rs.list_decisions(s)[0]["body"]["decision"]["skipped_candidates"]
