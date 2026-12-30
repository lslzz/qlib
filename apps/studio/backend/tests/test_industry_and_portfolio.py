"""Unit & API tests for industry_service, rebalance_service, and /api/portfolio endpoints."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.database import Base, get_db
from app.main import app


# ---------------------------------------------------------------------------
# 1. Industry Service Tests
# ---------------------------------------------------------------------------

def test_industry_normalize_and_parse():
    from app.services.industry_service import (
        get_industry,
        normalize_instrument,
        parse_em_industry_string,
    )

    assert normalize_instrument("600183") == "SH600183"
    assert normalize_instrument("600183.SH") == "SH600183"
    assert normalize_instrument("sz002938") == "SZ002938"
    assert normalize_instrument("002938") == "SZ002938"
    assert normalize_instrument("430047.BJ") == "BJ430047"

    parsed = parse_em_industry_string("电子设备-电子元件-印制电路板")
    assert parsed["l1"] == "电子设备"
    assert parsed["l2"] == "电子元件"
    assert parsed["l3"] == "印制电路板"

    ind_map = {"SH600183": {"name": "生益科技", **parsed}}
    assert get_industry("600183", ind_map)["l2"] == "电子元件"
    assert get_industry("SZ000001", ind_map)["l2"] == "其他"


def test_industry_refresh_and_cache_load(tmp_path: Path, monkeypatch):
    from app.services import industry_service as isvc

    cache_file = tmp_path / "industry_map.json"
    monkeypatch.setattr(isvc, "_TMP_SEED_PATH", tmp_path / "missing_seed.json")
    monkeypatch.setattr(
        isvc,
        "fetch_em_industry_map",
        lambda timeout=12, page_size=500: {
            "SH600183": {"name": "生益科技", "l1": "电子设备", "l2": "电子元件", "l3": "电子元件", "raw": "电子设备-电子元件-电子元件"},
            "SZ002938": {"name": "鹏鼎控股", "l1": "电子设备", "l2": "电子元件", "l3": "电子元件", "raw": "电子设备-电子元件-电子元件"},
        },
    )

    res = isvc.refresh_industry_map(cache_path=cache_file)
    assert res["ok"] is True
    assert res["count"] == 2
    assert cache_file.exists()

    items, meta = isvc.load_industry_map(cache_path=cache_file)
    assert meta["count"] == 2
    assert items["SH600183"]["l2"] == "电子元件"
    assert items["SZ002938"]["name"] == "鹏鼎控股"


# ---------------------------------------------------------------------------
# 2. Pure Regime, Inverse-Vol & Weekly TopkDropout Engine Tests
# ---------------------------------------------------------------------------

def test_regime_exposure_4_tiers_and_override():
    from app.services.rebalance_service import classify_regime_exposure

    bull = classify_regime_exposure(4100, 4000, 3900, 0.65, use_market_regime=True)
    assert bull["regime"] == "bull"
    assert bull["target_exposure"] == pytest.approx(0.95)

    cons = classify_regime_exposure(4020, 4000, 4050, 0.52, use_market_regime=True)
    assert cons["regime"] == "constructive"
    assert cons["target_exposure"] == pytest.approx(0.70)

    defn = classify_regime_exposure(3950, 4000, 3900, 0.42, use_market_regime=True)
    assert defn["regime"] == "defensive"
    assert defn["target_exposure"] == pytest.approx(0.45)

    bear = classify_regime_exposure(3700, 3850, 3950, 0.25, use_market_regime=True)
    assert bear["regime"] == "bear"
    assert bear["target_exposure"] == pytest.approx(0.30)

    # Disabled regime switch -> always 95%
    off = classify_regime_exposure(3700, 3850, 3950, 0.25, use_market_regime=False)
    assert off["regime"] == "full"
    assert off["target_exposure"] == pytest.approx(0.95)


def test_inverse_vol_weights_favor_lower_vol_and_respect_cap():
    from app.services.rebalance_service import compute_inverse_vol_weights

    insts = ["SH600001", "SH600002", "SH600003", "SH600004", "SH600005"]
    vols = {
        "SH600001": 0.010,  # very low vol
        "SH600002": 0.020,
        "SH600003": 0.030,
        "SH600004": 0.040,
        "SH600005": 0.060,  # high vol
    }
    w = compute_inverse_vol_weights(insts, vols, use_inverse_vol=True)
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-6)
    assert w["SH600001"] >= w["SH600002"] > w["SH600003"] > w["SH600005"]
    # Cap for n=5 is min(0.25, 1.8/5) = 0.25
    assert max(w.values()) <= 0.25 + 1e-6

    eq = compute_inverse_vol_weights(insts, vols, use_inverse_vol=False)
    assert all(v == pytest.approx(0.20) for v in eq.values())


def test_rebalance_plan_enforces_l2_cap_limit_up_skip_limit_down_lock_and_board_lots():
    from app.services.rebalance_service import build_rebalance_plan

    ranked = [
        {"instrument": "SH600183", "score": 3.0, "rank": 1, "percentile": 100.0},  # PCB #1
        {"instrument": "SZ002938", "score": 2.9, "rank": 2, "percentile": 90.0},   # PCB #2
        {"instrument": "SZ001389", "score": 2.8, "rank": 3, "percentile": 80.0},   # PCB #3 -> must skip (L2<=2)
        {"instrument": "SH600519", "score": 2.7, "rank": 4, "percentile": 70.0},   # Limit-up -> must skip when live_check=True
        {"instrument": "SZ000858", "score": 2.6, "rank": 5, "percentile": 60.0},   # Liquor -> should enter
        {"instrument": "SH601318", "score": 2.5, "rank": 6, "percentile": 50.0},   # Insurance -> should enter
        {"instrument": "SH600036", "score": 2.0, "rank": 7, "percentile": 40.0},   # Bank (held)
        {"instrument": "SH600000", "score": 1.0, "rank": 8, "percentile": 30.0},   # Held weak -> exit
        {"instrument": "SZ000001", "score": 0.5, "rank": 9, "percentile": 20.0},   # Held weakest -> limit-down locked!
    ]
    ind_map = {
        "SH600183": {"name": "生益科技", "l1": "电子", "l2": "电子元件", "l3": "PCB"},
        "SZ002938": {"name": "鹏鼎控股", "l1": "电子", "l2": "电子元件", "l3": "PCB"},
        "SZ001389": {"name": "广合科技", "l1": "电子", "l2": "电子元件", "l3": "PCB"},
        "SH600519": {"name": "白酒龙头A", "l1": "消费", "l2": "白酒", "l3": "白酒"},
        "SZ000858": {"name": "五粮液", "l1": "消费", "l2": "白酒", "l3": "白酒"},
        "SH601318": {"name": "中国平安", "l1": "金融", "l2": "保险", "l3": "保险"},
        "SH600036": {"name": "招商银行", "l1": "金融", "l2": "银行", "l3": "银行"},
        "SH600000": {"name": "浦发银行", "l1": "金融", "l2": "银行", "l3": "银行"},
        "SZ000001": {"name": "平安银行", "l1": "金融", "l2": "银行", "l3": "银行"},
    }
    quotes = {
        "SH600183": {"name": "生益科技", "close": 30.0, "change": 0.02},
        "SZ002938": {"name": "鹏鼎控股", "close": 40.0, "change": 0.01},
        "SZ001389": {"name": "广合科技", "close": 50.0, "change": 0.03},
        "SH600519": {"name": "白酒龙头A", "close": 25.0, "change": 0.10},  # limit up!
        "SZ000858": {"name": "五粮液", "close": 35.0, "change": 0.01},
        "SH601318": {"name": "中国平安", "close": 45.0, "change": -0.01},
        "SH600036": {"name": "招商银行", "close": 38.0, "change": 0.005},
        "SH600000": {"name": "浦发银行", "close": 10.0, "change": -0.02},
        "SZ000001": {"name": "平安银行", "close": 12.0, "change": -0.10},  # limit down!
    }
    positions = [
        {"instrument": "SH600183", "name": "生益科技", "shares": 2000, "avg_cost": 28.0, "entry_date": "2026-12-10"},
        {"instrument": "SH600036", "name": "招商银行", "shares": 1500, "avg_cost": 36.0, "entry_date": "2026-12-10"},
        {"instrument": "SH600000", "name": "浦发银行", "shares": 5000, "avg_cost": 10.5, "entry_date": "2026-12-10"},
        {"instrument": "SZ000001", "name": "平安银行", "shares": 4000, "avg_cost": 13.0, "entry_date": "2026-12-10"},
        {"instrument": "SH601318", "name": "中国平安", "shares": 1000, "avg_cost": 44.0, "entry_date": "2026-12-10"},
    ]

    plan = build_rebalance_plan(
        ranked_rows=ranked,
        positions=positions,
        cash_balance=100000.0,
        total_capital=400000.0,
        topk=5,
        n_drop=2,
        max_per_l2=2,
        target_exposure=0.95,
        use_inverse_vol=True,
        industry_map=ind_map,
        vol_map={"SH600183": 0.02, "SZ002938": 0.025, "SZ000858": 0.02},
        quotes=quotes,
        live_check=True,
        signal_asof="2026-12-17",
        today=date(2026, 12, 18),  # Friday
        rebalance_weekday=4,
    )

    assert plan["schedule"]["is_rebalance_day"] is True
    # SH600000 exits, while SZ000001 is limit-down locked and stays in holds!
    exit_insts = {s["instrument"] for s in plan["sells"] if s["action"] == "EXIT"}
    assert "SH600000" in exit_insts
    assert "SZ000001" not in exit_insts
    locked_holds = [h for h in plan["holds"] if h["instrument"] == "SZ000001"]
    assert len(locked_holds) == 1
    assert locked_holds[0]["limit_status"] == "LIMIT_DOWN_LOCKED"

    # Only 1 open slot (since 4 kept including locked SZ000001) -> SZ002938 enters as 2nd 电子元件
    enter_buys = [b for b in plan["buys"] if b["action"] == "ENTER"]
    assert [b["instrument"] for b in enter_buys] == ["SZ002938"]
    # All buy order shares must be exact multiples of 100
    for b in plan["buys"]:
        assert b["order_shares"] % 100 == 0
        assert b["order_shares"] >= 100

    # Test empty-account L2 cap + limit-up skip together (topk=4 -> SH600183, SZ002938, skip SZ001389 L2 cap, skip SH600519 limit-up, enter SZ000858 & SH601318)
    plan_fresh = build_rebalance_plan(
        ranked_rows=ranked,
        positions=[],
        cash_balance=300000.0,
        total_capital=300000.0,
        topk=4,
        n_drop=2,
        max_per_l2=2,
        target_exposure=0.95,
        use_inverse_vol=True,
        industry_map=ind_map,
        vol_map={},
        quotes=quotes,
        live_check=True,
        signal_asof="2026-12-17",
        today=date(2026, 12, 18),
    )
    entered = [b["instrument"] for b in plan_fresh["buys"]]
    assert entered == ["SH600183", "SZ002938", "SZ000858", "SH601318"]
    skip_tags = {s["instrument"]: s["tag"] for s in plan_fresh["skipped_candidates"]}
    assert skip_tags["SZ001389"] == "INDUSTRY_CAP"
    assert skip_tags["SH600519"] == "LIMIT_UP_SKIP"


# ---------------------------------------------------------------------------
# 3. End-to-End FastAPI /api/portfolio/* Tests (Isolated SQLite DB)
# ---------------------------------------------------------------------------

@pytest.fixture()
def portfolio_client(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "test_portfolio.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def _override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    from app.services import rebalance_service as rs

    ranked_mock = [
        {"instrument": "SH600183", "score": 2.91, "rank": 1, "total_universe": 5, "percentile": 100.0},
        {"instrument": "SZ002938", "score": 2.89, "rank": 2, "total_universe": 5, "percentile": 75.0},
        {"instrument": "SZ001389", "score": 2.69, "rank": 3, "total_universe": 5, "percentile": 50.0},
        {"instrument": "SZ000858", "score": 2.40, "rank": 4, "total_universe": 5, "percentile": 25.0},
        {"instrument": "SH601318", "score": 2.10, "rank": 5, "total_universe": 5, "percentile": 0.0},
    ]
    ind_mock = {
        "SH600183": {"name": "生益科技", "l1": "电子", "l2": "电子元件", "l3": "电子元件", "raw": "电子-电子元件-电子元件"},
        "SZ002938": {"name": "鹏鼎控股", "l1": "电子", "l2": "电子元件", "l3": "电子元件", "raw": "电子-电子元件-电子元件"},
        "SZ001389": {"name": "广合科技", "l1": "电子", "l2": "电子元件", "l3": "电子元件", "raw": "电子-电子元件-电子元件"},
        "SZ000858": {"name": "五粮液", "l1": "消费", "l2": "白酒", "l3": "白酒", "raw": "消费-白酒-白酒"},
        "SH601318": {"name": "中国平安", "l1": "金融", "l2": "保险", "l3": "保险", "raw": "金融-保险-保险"},
    }
    quotes_mock = {
        "SH600183": {"name": "生益科技", "close": 30.0, "change": 0.01},
        "SZ002938": {"name": "鹏鼎控股", "close": 40.0, "change": 0.02},
        "SZ001389": {"name": "广合科技", "close": 50.0, "change": 0.01},
        "SZ000858": {"name": "五粮液", "close": 120.0, "change": -0.01},
        "SH601318": {"name": "中国平安", "close": 50.0, "change": 0.005},
    }

    monkeypatch.setattr(rs, "load_latest_signal_rankings", lambda: ("2026-12-17", ranked_mock))
    monkeypatch.setattr(rs, "load_industry_map", lambda auto_refresh=True: (ind_mock, {"count": 5, "source": "mock", "updated_at": "2026-12-18"}))
    for q in quotes_mock.values():
        q["quote_time"] = "2026-12-18 14:44:00"
    monkeypatch.setattr(rs, "_now", lambda: __import__("datetime").datetime(2026, 12, 18, 14, 45))
    monkeypatch.setattr(rs, "_load_reference_prices", lambda i, a: {})
    monkeypatch.setattr(rs, "_session_days", lambda: ["2026-12-17", "2026-12-18"])
    monkeypatch.setattr(rs, "_fetch_sina_quotes_many", lambda insts: {i: quotes_mock.get(i, {}) for i in insts})
    monkeypatch.setattr(rs, "load_vol_20d", lambda insts, asof: {i: 0.025 for i in insts})
    monkeypatch.setattr(
        rs,
        "compute_regime_exposure",
        lambda asof, use_market_regime=True, sample_instruments=None: rs.classify_regime_exposure(
            4050.0, 4000.0, 3950.0, 0.58, use_market_regime=use_market_regime
        ),
    )
    monkeypatch.setattr(rs, "_load_shadow_curves", lambda: {"available": False, "curves": [], "summary": {}})
    monkeypatch.setattr(
        rs,
        "screen_fundamentals_batch",
        lambda insts, industry_map=None, force_refresh=False: {
            i: {
                "level": "GREEN",
                "label": "财务健康",
                "report_name": "2026三季报",
                "notice_date": "2026-10-30",
                "roe": 18.5,
                "net_profit_yi": 12.0,
                "profit_yoy": 25.0,
                "deduct_yoy": 22.0,
                "debt_ratio": 42.0,
                "pledge_ratio": 1.2,
                "flags": [],
                "summary": "2026三季报 · ROE 18.5% · 净利同比 +25.0%",
            }
            for i in insts
        },
    )
    monkeypatch.setattr(
        rs,
        "screen_events_batch",
        lambda insts, stock_names=None, force_refresh=False, ref_date=None: {
            i: {
                "level": "YELLOW" if i == "SH600183" else "GREEN",
                "label": "事件提示" if i == "SH600183" else "近7日无雷",
                "flags": ["指数成分调整：重要指数调整，今日盘后生效（12-18）"] if i == "SH600183" else [],
                "events": (
                    [
                        {
                            "severity": "YELLOW",
                            "category": "INDEX_ADJUST",
                            "category_label": "指数成分调整",
                            "date": "2026-12-18",
                            "title": "重要指数调整，今日盘后生效",
                            "source": "新浪资讯",
                            "url": "https://finance.sina.com.cn/example",
                        }
                    ]
                    if i == "SH600183"
                    else []
                ),
                "checked_count": 3,
                "summary": "指数成分调整：重要指数调整，今日盘后生效（12-18）" if i == "SH600183" else "近 7 日无重大负面事件",
            }
            for i in insts
        },
    )

    app.dependency_overrides[get_db] = _override_get_db
    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.pop(get_db, None)


def test_portfolio_api_full_lifecycle(portfolio_client: TestClient, monkeypatch):
    # 1. Initial dashboard uses default top10 preset & 300k capital
    r = portfolio_client.get("/api/portfolio/dashboard")
    assert r.status_code == 200
    body = r.json()
    assert body["config"]["preset"] == "top10"
    assert body["config"]["total_capital"] == pytest.approx(300000.0)
    assert body["regime"]["target_exposure"] == pytest.approx(0.95)
    # SZ001389 should be filtered by L2<=2 industry cap
    assert any(s["instrument"] == "SZ001389" and s["tag"] == "INDUSTRY_CAP" for s in body["plan"]["skipped_candidates"])

    # 2. Switch preset to top5 & set capital to 200k
    r_cfg = portfolio_client.put(
        "/api/portfolio/config",
        json={"preset": "top5", "total_capital": 200000, "use_market_regime": True},
    )
    assert r_cfg.status_code == 200
    assert r_cfg.json()["config"]["topk"] == 5
    assert r_cfg.json()["config"]["n_drop"] == 2
    assert r_cfg.json()["config"]["cash_balance"] == pytest.approx(200000.0)

    # 3. Reject non-main-board position (ChiNext 300750)
    r_bad = portfolio_client.post(
        "/api/portfolio/positions",
        json={"instrument": "SZ300750", "shares": 100, "avg_cost": 200.0},
    )
    assert r_bad.status_code == 400

    # 4. Execute buy orders -> updates positions, deducts cash, records trade & NAV snapshot
    r_exec = portfolio_client.post(
        "/api/portfolio/execute",
        json={
            "trade_date": "2026-12-18",
            "signal_asof": "2026-12-17",
            "source": "manual",
            "orders": [
                {"instrument": "SH600183", "name": "生益科技", "side": "BUY", "shares": 1000, "price": 30.0, "reason": "建仓"},
                {"instrument": "SZ000858", "name": "五粮液", "side": "BUY", "shares": 300, "price": 120.0, "reason": "建仓"},
            ],
        },
    )
    assert r_exec.status_code == 200
    ex = r_exec.json()
    assert ex["executed_count"] == 2
    assert ex["position_count"] == 2
    assert ex["cash_balance"] < 200000.0 - 66000.0  # principal + commissions

    # 5. Dashboard reflects new positions, trades & account NAV
    r_after = portfolio_client.get("/api/portfolio/dashboard?live_check=true")
    assert r_after.status_code == 200
    after = r_after.json()
    assert after["plan"]["live_checked"] is True
    assert after["plan"]["summary"]["position_count"] == 2
    assert len(after["trades"]) == 2
    assert after["account_nav"] == []

    # 6. Rankings endpoint marks held stocks
    r_rk = portfolio_client.get("/api/portfolio/rankings?limit=10")
    assert r_rk.status_code == 200
    rk_items = {x["instrument"]: x for x in r_rk.json()["items"]}
    assert rk_items["SH600183"]["is_held"] is True
    assert rk_items["SZ002938"]["is_held"] is False

    # 7. Delete manual position
    r_del = portfolio_client.delete("/api/portfolio/positions/SZ000858")
    assert r_del.status_code == 200

    # 8. Daily NAV snapshot endpoint is idempotent per date
    from datetime import datetime

    from app.services import rebalance_service as rs

    assert portfolio_client.post("/api/portfolio/snapshot?snap_date=2026-12-18").status_code == 409
    fetch = rs._fetch_sina_quotes_many
    monkeypatch.setattr(rs, "_now", lambda: datetime(2026, 12, 18, 15, 30))
    monkeypatch.setattr(rs, "_fetch_sina_quotes_many", lambda i: {
        k: {**v, "quote_time": "2026-12-18 15:00:00"} for k, v in fetch(i).items()})
    r_s1 = portfolio_client.post("/api/portfolio/snapshot?snap_date=2026-12-18")
    assert r_s1.status_code == 200
    assert r_s1.json()["ok"] is True
    r_s2 = portfolio_client.post("/api/portfolio/snapshot?snap_date=2026-12-18")
    assert r_s2.status_code == 200
    assert r_s2.json()["snap_date"] == "2026-12-18" and r_s2.json()["unchanged"]
    assert len(portfolio_client.get("/api/portfolio/dashboard").json()["account_nav"]) == 1

    # 9. Webhook notify dry-run renders markdown with event risk alert; missing URL fails with 400
    r_dry = portfolio_client.post("/api/portfolio/notify", json={"live_check": True, "dry_run": True})
    assert r_dry.status_code == 200
    dry = r_dry.json()
    assert dry["ok"] is True
    assert dry["dry_run"] is True
    assert "生益科技" in dry["markdown"]
    assert "重要指数调整" in dry["markdown"]

    r_no_url = portfolio_client.post("/api/portfolio/notify", json={"live_check": False, "dry_run": False})
    assert r_no_url.status_code == 400


# ---------------------------------------------------------------------------
# 4. Fundamental Risk Screening & Industry-Relative Factor Gate Tests
# ---------------------------------------------------------------------------

def test_fundamental_risk_levels_and_financial_sector_exemption():
    from app.services.fundamental_risk import evaluate_fundamental_risk

    green = evaluate_fundamental_risk(
        {
            "report_name": "2026三季报",
            "parent_net_profit": 6.7e9,
            "deduct_net_profit": 6.3e9,
            "profit_yoy": 175.0,
            "deduct_yoy": 168.0,
            "roe": 34.5,
            "debt_ratio": 45.0,
            "pledge_ratio": 0.5,
        },
        l1_industry="电子设备",
    )
    assert green["level"] == "GREEN"
    assert green["flags"] == []

    yellow = evaluate_fundamental_risk(
        {
            "report_name": "2026三季报",
            "parent_net_profit": 2.0e8,
            "deduct_net_profit": 1.5e8,
            "profit_yoy": -48.0,
            "roe": 5.0,
            "debt_ratio": 55.0,
            "pledge_ratio": 25.0,
        },
        l1_industry="机械设备",
    )
    assert yellow["level"] == "YELLOW"
    assert len(yellow["flags"]) >= 2

    red = evaluate_fundamental_risk(
        {
            "report_name": "2026三季报",
            "parent_net_profit": -5.0e8,
            "deduct_net_profit": -6.0e8,
            "profit_yoy": -120.0,
            "debt_ratio": 88.0,
            "pledge_ratio": 45.0,
        },
        l1_industry="化工",
    )
    assert red["level"] == "RED"
    assert any("双亏损" in f for f in red["flags"])
    assert any("高负债" in f for f in red["flags"])
    assert any("高比例股权质押" in f for f in red["flags"])

    # Banks naturally run >90% debt ratio -> must NOT trigger debt red flag
    bank = evaluate_fundamental_risk(
        {
            "report_name": "2026三季报",
            "parent_net_profit": 80.0e9,
            "deduct_net_profit": 79.0e9,
            "profit_yoy": 3.5,
            "roe": 12.0,
            "debt_ratio": 91.5,
            "pledge_ratio": 0.0,
        },
        l1_industry="金融",
        l2_industry="银行",
    )
    assert bank["level"] == "GREEN"


def test_industry_relative_factors_and_dual_window_gate():
    import numpy as np
    import pandas as pd
    from app.services.production.industry_factors import (
        compute_industry_relative_frame,
        evaluate_factor_dual_window,
    )

    dates = pd.bdate_range("2025-01-02", periods=90)
    insts = [f"SH600{i:03d}" for i in range(40)]
    ind_map = {
        inst: {"l1": "行业A" if i < 20 else "行业B", "l2": "细分A" if i < 20 else "细分B"}
        for i, inst in enumerate(insts)
    }
    rng = np.random.default_rng(42)
    rows = []
    for inst in insts:
        prices = 10.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.02, size=len(dates)))
        vols = rng.uniform(1e6, 5e6, size=len(dates))
        for d, p, v in zip(dates, prices, vols):
            rows.append((inst, d, p, v))
    panel = pd.DataFrame(rows, columns=["instrument", "datetime", "close", "volume"]).set_index(
        ["instrument", "datetime"]
    )
    factors = compute_industry_relative_frame(panel, ind_map)
    assert {"ind_rel_ret_5d", "ind_rel_rev_5d", "ind_mom_20d", "ind_rel_neg_vol_z_20d"} <= set(factors.keys())

    # A perfectly constant IC has no defined ICIR; a strong noisy label must pass
    f = factors["ind_rel_rev_5d"].dropna()
    assert evaluate_factor_dual_window(f, f * 0.5 + 0.01, short_days=20, long_days=60)["reason"] == "icir_undefined"
    noisy = f * 0.5 + 0.01 + rng.normal(0, 1e-5, size=len(f))
    ev = evaluate_factor_dual_window(f, noisy, short_days=20, long_days=60)
    assert ev["passed"] is True
    assert ev["long_252d"]["ic_mean"] > 0.99


# ---------------------------------------------------------------------------
# 5. Event / Announcement Risk Screening & Webhook Notification Tests
# ---------------------------------------------------------------------------

def test_event_risk_rules_and_false_positive_guards():
    from app.services.event_risk import evaluate_event_risk

    ref = date(2026, 12, 18)

    # 1. Benign announcements + negative-reduction/positive-earnings/futures noise -> GREEN
    clean = evaluate_event_risk(
        {
            "announcements": [
                {"date": "2026-12-17", "title": "关于控股股东承诺不减持公司股份的公告", "columns": []},
                {"date": "2026-12-16", "title": "关于部分限制性股票回购注销完成的公告", "columns": []},
                {"date": "2026-12-15", "title": "2026年度业绩预增公告", "columns": []},
                {"date": "2026-12-01", "title": "关于股东减持计划预披露公告（超过7天前）", "columns": []},
            ],
            "unlocks": [
                {"date": "2026-12-25", "free_ratio": 0.002, "market_cap_wan": 5000.0, "share_type": "股权激励限售股份"},
            ],
            "news": [
                {"date": "2026-12-18", "title": "富时中国A50指数期货开盘涨0.41%", "url": "https://example.com/1"},
            ],
        },
        stock_name="三花智控",
        ref_date=ref,
    )
    assert clean["level"] == "GREEN"
    assert clean["events"] == []

    # 2. Index adjustment external news (like today's 生益科技 FTSE A50 shock) -> YELLOW
    idx_warn = evaluate_event_risk(
        {
            "announcements": [],
            "unlocks": [],
            "news": [
                {
                    "date": "2026-12-18",
                    "title": "重要指数调整，今日盘后生效，涉多只热门股",
                    "url": "https://finance.sina.com.cn/doc-123",
                }
            ],
        },
        stock_name="生益科技",
        ref_date=ref,
    )
    assert idx_warn["level"] == "YELLOW"
    assert idx_warn["events"][0]["category"] == "INDEX_ADJUST"

    # 3. Direct exclusion naming stock + shareholder reduction + large unlock -> RED
    severe = evaluate_event_risk(
        {
            "announcements": [
                {"date": "2026-12-17", "title": "关于持股5%以上股东减持股份预披露公告", "columns": []},
                {"date": "2026-12-16", "title": "关于收到中国证监会立案告知书的公告", "columns": []},
            ],
            "unlocks": [
                {"date": "2026-12-22", "free_ratio": 0.085, "market_cap_wan": 320000.0, "share_type": "首发原股东限售股份"},
            ],
            "news": [
                {"date": "2026-12-18", "title": "富时A50季调生效：生益科技被剔除出指数成分股", "url": "https://example.com/2"},
            ],
        },
        stock_name="生益科技",
        ref_date=ref,
    )
    assert severe["level"] == "RED"
    cats = {e["category"] for e in severe["events"]}
    assert {"REGULATORY", "REDUCTION", "UNLOCK", "INDEX_ADJUST"} <= cats


def test_webhook_payload_adapters():
    from app.services.notify_service import build_webhook_payload

    fs = build_webhook_payload("https://open.feishu.cn/open-apis/bot/v2/hook/abc", "标题", "内容")
    assert fs["msg_type"] == "interactive"

    wc = build_webhook_payload("https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=abc", "标题", "内容")
    assert wc["msgtype"] == "markdown"

    dt = build_webhook_payload("https://oapi.dingtalk.com/robot/send?access_token=abc", "标题", "内容")
    assert dt["msgtype"] == "markdown"
    assert dt["markdown"]["title"] == "标题"

