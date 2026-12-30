"""Isolated page fixtures: one signal release, a ledger and stubbed market inputs."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.database import Base
from app.db import models as dbm
from app.services import board_cache as bc
from app.services import focus_service as fs
from app.services import industry_service as isvc
from app.services import leader_service as ls
from app.services import prediction_tracker as pt
from app.services import probability_calibrate as pc
from app.services import rebalance_service as rs
from app.services import watchlist_store as ws
from app.services.production import config as pcfg
from app.services.production import publication as pub
from app.services.production import universe

ASOF = "2026-12-17"
DAY = "2026-12-18"
CODES = [f"SH6001{i:02d}" for i in range(12)]
OUTSIDE = "SH609999"


def publish(cfg, asof=ASOF, shift=0):
    scores = {c: 3.0 - i * 0.2 for i, c in enumerate(CODES[shift:] + CODES[:shift])}
    scores[OUTSIDE] = 5.0
    idx = pd.MultiIndex.from_tuples([(pd.Timestamp(asof), c) for c in scores], names=["datetime", "instrument"])
    return pub.publish_release(cfg, pd.DataFrame({"score": list(scores.values())}, index=idx), {"asof": asof},
                               producer="test")["release_id"]


def ledger_dump(make) -> list:
    with make() as s:
        return [[tuple(getattr(r, c.name) for c in m.__table__.columns) for r in s.query(m).order_by(m.id)]
                for m in (dbm.PortfolioConfig, dbm.PortfolioPosition, dbm.PortfolioTrade, dbm.PortfolioNavSnapshot, dbm.PortfolioLedgerEvent,
                       dbm.PortfolioOrderRequest, dbm.PortfolioNavRevision, dbm.PortfolioDecisionEvent)]


def make_world(tmp_path: Path, monkeypatch) -> SimpleNamespace:
    monkeypatch.setattr(universe, "filter_pred_tradeable",
                        lambda pred, cfg: pred[pred.index.get_level_values("instrument") != OUTSIDE])
    paths = {k: str(tmp_path / k) for k in ("signal_dir", "report_dir", "state_dir")}
    for p in paths.values():
        Path(p).mkdir(parents=True)
    cfg = {"paths": {**paths, "qlib_root": str(tmp_path), "provider_uri": str(tmp_path / "provider")}}
    for mod in (pcfg, rs, isvc):
        monkeypatch.setattr(mod, "load_pipeline_config", lambda *a, **k: cfg)
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setattr(bc, "_DISK_DIR", cache)
    bc.cache_clear()

    eng = create_engine(f"sqlite:///{tmp_path / 'p.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(eng)
    make = sessionmaker(autocommit=False, autoflush=False, bind=eng)

    quotes = SimpleNamespace(time=f"{DAY} 14:44:00", calls=0, change=0.0)

    def fetch(insts):
        quotes.calls += 1
        return {i: {"name": i, "close": 10.0, "change": quotes.change, "quote_time": quotes.time} for i in insts}

    clock = SimpleNamespace(now=datetime(2026, 12, 18, 14, 45))
    monkeypatch.setattr(rs, "_now", lambda: clock.now)
    monkeypatch.setattr(rs, "_session_days", lambda: [ASOF, DAY])
    monkeypatch.setattr(rs, "_fetch_sina_quotes_many", fetch)
    monkeypatch.setattr(rs, "load_industry_map", lambda auto_refresh=True: ({}, {}))
    monkeypatch.setattr(rs, "load_vol_20d", lambda i, a: {})
    monkeypatch.setattr(rs, "compute_regime_exposure", lambda *a, **k: rs.classify_regime_exposure(None, None, None, None))
    monkeypatch.setattr(rs, "_load_reference_prices", lambda i, a: {})
    monkeypatch.setattr(rs, "_load_shadow_curves", lambda: {"available": False, "curves": [], "summary": {}})
    monkeypatch.setattr(rs, "screen_fundamentals_batch", lambda *a, **k: {})
    monkeypatch.setattr(rs, "screen_events_batch", lambda *a, **k: {})

    log, wl = tmp_path / "log.jsonl", tmp_path / "watchlist.json"
    monkeypatch.setattr(pt, "_PATH", log)
    monkeypatch.setattr(pc, "_LOG", log)
    monkeypatch.setattr(ws, "_PATH", wl)
    wl.write_text(json.dumps({"version": 1, "items": [{"instrument": CODES[0], "name": "a"},
                                                      {"instrument": OUTSIDE, "name": "b"},
                                                      {"instrument": "SH600999", "name": "c"}]}))
    idx = pd.bdate_range("2026-10-01", ASOF)
    snap = pd.DataFrame({"$close": np.linspace(10, 12, len(idx)), "$volume": 100.0, "$change": 0.01}, index=idx)

    def leaders(uri, topk=2, refresh=False):
        hit = None if refresh else bc.cache_get(ls.leader_key(uri, topk))
        if hit is not None:
            return hit
        out = {"asof": ASOF, "run_id": "prod", "market_state": {"regime": "bull"}, "candidates": []}
        bc.cache_set(ls.leader_key(uri, topk), out)
        return out

    monkeypatch.setattr(fs, "get_leader_board", leaders)
    monkeypatch.setattr(ls, "get_leader_board", leaders)
    monkeypatch.setattr(fs, "load_benchmark_closes", lambda a: None)
    monkeypatch.setattr(fs, "_load_focus_snapshot", lambda a, i: {x: snap for x in i})
    monkeypatch.setattr(fs, "_fetch_sina_quotes_many", fetch)
    monkeypatch.setattr(fs, "fetch_money_flow", lambda i: {"status": "missing"})
    monkeypatch.setattr(fs, "qlib_top_rule_health", lambda *a: {"status": "missing"})
    release = publish(cfg)
    return SimpleNamespace(cfg=cfg, make=make, quotes=quotes, clock=clock, release=release, log=log, wl=wl,
                           cache=cache)
