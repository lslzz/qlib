"""One synthetic market carried from strict splits to a published release and a booked trade."""

from __future__ import annotations

import hashlib
import json
import pickle
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from page_world import ledger_dump, make_world

from app.db.models import PortfolioTrade
from app.services import focus_service as fs
from app.services import rebalance_service as rs
from app.services import watchlist_store
from app.services.production import candidates as cand
from app.services.production import evaluate, evolve, online
from app.services.production import fitted_state as fit
from app.services.production import publication as pub
from app.services.production import snapshot_export as sx
from app.services.production import universe
from app.services.production.datasets import predict_to_frame
from app.services.production.evaluation_contract import compare_on_common_sample, last_mature_date
from app.services.production.time_contract import assert_strict, label_future_offsets, strict_segments
from app.services.production.train_ensemble import combine_ensemble

_REAL_FILTER = universe.filter_pred_tradeable
CAL = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-01-06", periods=230)]
CODES = [f"SH6000{i:02d}" for i in range(12)]
EXCLUDED = "SH609999"
BENCH = "SH000300"
LABEL = {"expression": "Ref($close, -5) / Ref($close, -1) - 1", "name": "RET5", "horizon_days": 5}
START = 190
FORWARD = 15
TERMS = {"min_forward_days": FORWARD, "min_label_coverage": 0.9, "min_weeks": 1, "min_net_gain": 0.0,
         "max_drawdown_worsening": 1.0}


def _write_market(root: Path) -> str:
    rng = np.random.default_rng(11)
    n = len(CAL)
    (root / "calendars").mkdir(parents=True, exist_ok=True)
    (root / "calendars" / "day_future.txt").write_text("\n".join(CAL) + "\n")
    (root / "instruments").mkdir()
    members = [*CODES, EXCLUDED]
    for pool, codes in (("all", [*members, BENCH]), ("pool", members)):
        (root / "instruments" / f"{pool}.txt").write_text("".join(f"{c}\t{CAL[0]}\t{CAL[-1]}\n" for c in codes))
    digest = hashlib.sha256()
    for c in [*members, BENCH]:
        d = root / "features" / c.lower()
        d.mkdir(parents=True)
        shock = np.zeros(n)
        for t in range(1, n):
            shock[t] = 0.95 * shock[t - 1] + rng.normal(0, 0.3)
        ret = 0.006 * np.roll(shock, 1) + rng.normal(0, 0.006, n)
        if c == BENCH:
            ret = ret * 0.3
        close = 10 * np.cumprod(1 + ret)
        fields = {"close": close, "open": close, "high": close * 1.01, "low": close * 0.99, "vwap": close,
                  "factor": np.ones(n), "volume": 1e6 * np.exp(shock),
                  "amount": 1e7 * np.exp(0.3 * shock + rng.normal(0, 1.5, n)),
                  "change": ret}
        for name, v in fields.items():
            blob = np.concatenate([[0.0], v]).astype("<f4").tobytes()
            digest.update(blob)
            (d / f"{name}.day.bin").write_bytes(blob)
    return digest.hexdigest()


class Market:
    def __init__(self, tmp: Path, monkeypatch):
        self.world = make_world(tmp, monkeypatch)
        monkeypatch.setattr(universe, "filter_pred_tradeable", _REAL_FILTER)
        self.cfg = self.world.cfg
        paths = self.cfg["paths"]
        self.root = Path(paths["provider_uri"])
        self.input_hash = _write_market(self.root)
        self.signals = Path(paths["signal_dir"])
        for p in self.signals.iterdir():  # drop the page world's placeholder release
            shutil.rmtree(p) if p.is_dir() else p.unlink()
        for k in ("signal_dir", "state_dir", "report_dir"):
            (tmp / "prod" / k).mkdir(parents=True)
            paths[k] = str(tmp / "prod" / k)
        self.signals = Path(paths["signal_dir"])
        paths["mlflow_uri"] = f"file:{tmp / 'mlruns'}"
        self.cfg.update({
            "label": dict(LABEL),
            "market": {"instruments": "pool", "benchmark": BENCH, "exclude_prefixes": ["609"]},
            "segments": {"train": [CAL[0], CAL[79]], "valid": [CAL[80], CAL[119]], "test_start": CAL[120]},
            "ensemble": {"norm": "zscore", "ema_span": 1},
            "evolution": {"lookback_days": 15, "long_lookback_days": 40, "promotion": dict(TERMS)},
            "capabilities": {"portfolio": {"weekly_replay": {"preset": "top5", "topk": 3, "n_drop": 2,
                                                             "max_per_l2": 1, "use_inverse_vol": False}}},
        })
        industry = {c: {"name": c, "l1": f"L{i}", "l2": f"L{i}"} for i, c in enumerate(CODES)}
        (Path(paths["state_dir"]) / "industry_map.json").write_text(json.dumps({"items": industry}))
        monkeypatch.setattr(rs, "load_industry_map", lambda auto_refresh=True: (industry, {"count": len(industry)}))
        monkeypatch.setenv("STUDIO_QLIB_KERNELS", "1")
        self.n = START
        monkeypatch.setattr(cand, "_now", lambda: f"{self.today} 21:00:00")
        monkeypatch.setattr(pub, "clock", lambda: f"{self.today} 21:00:00")
        self._calendar()
        self._intraday()
        seg = strict_segments(CAL, {"train": self.cfg["segments"]["train"], "valid": self.cfg["segments"]["valid"],
                                    "test": (CAL[120], self.today)},
                              max_future=label_future_offsets(LABEL["expression"])[1])
        self.contract = seg
        self.tmp = tmp
        self._patch_qlib(monkeypatch)

        old = self.fit(self.signals / "models", "$amount", "AMT")
        self.live = online.update_online_pred(self.cfg)
        self.old_version = pub.model_version(self.signals / "models")
        self.old_manifest = old["manifest"]

        watchlist_store._PATH.write_text(json.dumps({"version": 1, "items": [
            {"instrument": CODES[0], "name": "a"}, {"instrument": EXCLUDED, "name": "b"}]}))

    def _intraday(self):
        """Recorded 14:45 and 14:50 quotes for every Friday of the forward window."""
        from datetime import datetime

        from app.services.production import intraday_quotes as iq

        close = {c: np.fromfile(self.root / "features" / c.lower() / "close.day.bin", "<f4")[1:] for c in CODES}
        for k in range(START, len(CAL)):
            day = CAL[k]
            if pd.Timestamp(day).weekday() != 4:
                continue
            for stage, hhmm in (("plan", "14:44:00"), ("review", "14:49:00")):
                at = f"{day} {hhmm}"
                feed = {c: {"name": c, "close": float(v[k]), "prev": float(v[k - 1]),
                            "change": float(v[k] / v[k - 1] - 1), "quote_time": at} for c, v in close.items()}
                res = iq.capture(self.cfg, stage, fetch=lambda cs, f=feed: {c: f[c] for c in cs},
                                 now=lambda t=at: datetime.fromisoformat(t), source="test_feed", pause=0)
                assert res["status"] == "sealed", res

    def _patch_qlib(self, monkeypatch):
        import qlib

        real = qlib.init

        def once(*a, **k):
            k.pop("kernels", None)
            key = self.n
            k["provider_uri"] = str(self.root)
            if getattr(self, "_init", None) == key:
                return None
            self._init = key
            return real(*a, **k, kernels=1)

        monkeypatch.setattr(qlib, "init", once)

    @property
    def today(self) -> str:
        return CAL[self.n - 1]

    def _calendar(self):
        (self.root / "calendars" / "day.txt").write_text("\n".join(CAL[:self.n]) + "\n")

    def advance(self, days: int = 1, *, publish: bool = True, shadow: bool = True):
        out = None
        for _ in range(days):
            self.n += 1
            self._calendar()
            if publish:
                self.live = online.update_online_pred(self.cfg)
            if shadow:
                out = cand.advance(self.cfg)
        return out

    def fit(self, mdir: Path, expr: str, name: str) -> dict:
        from qlib.contrib.model.linear import LinearModel
        from qlib.data.dataset import DatasetH
        from qlib.data.dataset.handler import DataHandlerLP
        from qlib.data.dataset.processor import DropnaLabel, Fillna, ZScoreNorm

        from app.services.production.common import ensure_qlib

        ensure_qlib(self.cfg)
        segs = self.contract["effective"]
        handler = DataHandlerLP(
            instruments="pool", start_time=CAL[0], end_time=self.today,
            data_loader={"class": "QlibDataLoader", "kwargs": {"config": {
                "feature": ([expr], [name]), "label": ([LABEL["expression"]], ["RET5"])}}},
            infer_processors=[ZScoreNorm(fit_start_time=segs["train"][0], fit_end_time=segs["train"][1],
                                         fields_group="feature"), Fillna(fields_group="feature")],
            learn_processors=[DropnaLabel()])
        ds = DatasetH(handler=handler, segments={"train": tuple(segs["train"]), "valid": tuple(segs["valid"]),
                                                 "test": (segs["test"][0], self.today)})
        model = LinearModel(estimator="ols")
        model.fit(ds)
        mdir.mkdir(parents=True)
        (mdir / "linear.pkl").write_bytes(pickle.dumps(model))
        cutoff = CAL[CAL.index(segs["valid"][1]) + 5]
        built = {"handler_class": "DataHandlerLP", "instruments": "pool", "model_data_cutoff": cutoff,
                 "segments": {k: list(v) for k, v in ds.segments.items()}, "time_contract": self.contract}
        man = fit.write_manifest(mdir, dataset=ds, member_features={"linear": 1}, kind="Synthetic", built=built,
                                 label=LABEL, ensemble={"norm": "zscore", "ema_span": 1,
                                                        "weights": {"linear": 1.0}}, run_id=name)
        return {"manifest": man, "pred": combine_ensemble({"linear": predict_to_frame(model, ds)},
                                                          weights={"linear": 1.0}, norm="zscore", ema_span=1)}

    def candidate(self, expr="$volume", name="VOL") -> str:
        mdir = self.tmp / f"cand-{name}"
        got = self.fit(mdir, expr, name)
        m = got["manifest"]
        meta = {"label": LABEL, "instruments": "pool", "ensemble_weights": {"linear": 1.0},
                "ensemble_norm": "zscore", "ensemble_ema_span": 1, "time_contract": self.contract,
                "fitted_state": {"mode": "pinned", "fingerprint": m["fitted_fingerprint"],
                                 "members_digest": m["members_digest"],
                                 "feature_schema_sha256": m["feature_schema"]["sha256"], "members": ["linear"]}}
        return cand.stage(self.cfg, got["pred"], meta, source="retrain", models=mdir, move_models=True)[
            "candidate_id"]

    def desk_day(self):
        nxt = CAL[self.n]
        self.world.clock.now = datetime.fromisoformat(f"{nxt} 14:45:00")
        self.world.quotes.time = f"{nxt} 14:44:00"
        return nxt


@pytest.fixture
def market(tmp_path, monkeypatch):
    m = Market(tmp_path, monkeypatch)
    monkeypatch.setattr(rs, "_session_days", lambda: CAL)
    return m


def _hash(frame: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes()).hexdigest()


def _trades(make):
    with make() as db:
        return [rs._trade_dict(t) for t in db.query(PortfolioTrade).order_by(PortfolioTrade.id)]


def _serve(m: Market) -> dict:
    ev = evaluate.evaluate_production_signal(m.cfg)
    evolve.append_ic_history(m.cfg, ev)
    snap = sx.export_snapshot(m.cfg)
    m.desk_day()
    with m.world.make() as db:
        desk = rs.cached_dashboard(db)
        board = fs.get_focus_board("u", db=db)
    return {"eval": ev, "snapshot": snap, "desk": desk, "board": board}


def _check_traced(m: Market, view: dict):
    rel = pub.open_current(m.cfg)
    rid = rel.release_id
    assert view["eval"]["identity"]["release_id"] == rid
    assert view["eval"]["identity"]["model_version"] == rel.meta["model_version"]
    assert view["eval"]["range"]["end"] == last_mature_date(m.cfg)
    path, man = sx.read_current_snapshot(m.cfg)
    assert man["release_id"] == rid and man["model_version"] == rel.meta["model_version"]
    day = json.loads((path / "pred_latest_day.json").read_text())
    assert set(day["scores"]) == {c[2:] for c in CODES}
    owner = pub.open_release(m.cfg, rel.ledger()[day["asof"]])
    published = owner.load(pub.PRED)["score"].xs(pd.Timestamp(day["asof"]), level="datetime")
    assert day["scores_release_id"] == owner.release_id
    assert day["scores"][CODES[0][2:]] == pytest.approx(float(published[CODES[0]]))
    assert view["desk"]["release_id"] == view["desk"]["plan"]["release_id"] == view["board"]["release_id"] == rid
    items = {i["instrument"]: i for i in view["board"]["watchlist_items"]}
    assert day["scores_model_version"] == owner.meta["model_version"]
    assert items[CODES[0]]["events"]["ret5_rank"]["model_version"] == owner.meta["model_version"]
    assert items[EXCLUDED]["strategy"]["status"] == "out_of_pool"
    assert items[CODES[0]]["strategy"]["release_id"] == rid
    for o in view["desk"]["plan"]["buys"]:
        if o["instrument"] in items:
            assert items[o["instrument"]]["account_intent"]["order_shares"] == o["order_shares"]
    return rel


def _book_first(m: Market, desk: dict, key: str) -> dict:
    plan = desk["plan"]
    o = (plan["sells"] or plan["buys"])[0]
    order = {"instrument": o["instrument"], "side": "SELL" if plan["sells"] else "BUY",
             "shares": o["order_shares"], "price": o["price"]}
    kw = {**rs.binding_of(plan), "idempotency_key": key}
    with m.world.make() as db:
        first = rs.execute_rebalance_orders(db, [order], **kw)
    state = ledger_dump(m.world.make)
    with m.world.make() as db:
        again = rs.execute_rebalance_orders(db, [order], **kw)
        assert again["duplicate"] and again["executed_count"] == 0
        with pytest.raises(rs.LedgerConflict):
            rs.execute_rebalance_orders(db, [{**order, "shares": order["shares"] + 100}], **kw)
    after = ledger_dump(m.world.make)
    assert after[:-1] == state[:-1]
    assert after[-1][:len(state[-1])] == state[-1] and [e[4] for e in after[-1][len(state[-1]):]] == ["order_refused"]
    return first


def test_research_to_publication_and_booking(market):
    m = market
    assert_strict(CAL, m.contract["effective"], max_future=5)
    assert m.contract["trunc_days"] == 6 and len(m.input_hash) == 64
    rel0 = pub.open_current(m.cfg)
    assert rel0.meta["fitted_state"]["mode"] == "pinned"
    assert rel0.meta["fitted_state"]["fingerprint"] == m.old_manifest["fitted_fingerprint"]
    assert rel0.meta["label_id"] == pub.label_id(LABEL)
    assert EXCLUDED not in rel0.load(pub.OFFICIAL_TRADEABLE).index.get_level_values("instrument")

    with m.world.make() as db:
        rs.update_portfolio_config(db, {"topk": 3, "n_drop": 2, "max_per_l2": 1, "use_market_regime": False})
    v0 = _serve(m)
    _check_traced(m, v0)
    cash0 = 300000.0
    t0 = _book_first(m, v0["desk"], "e2e-first-batch")
    trade = _trades(m.world.make)[0]
    assert trade["release_id"] == rel0.release_id
    assert t0["cash_balance"] == pytest.approx(cash0 - trade["amount"] - trade["commission"], abs=0.01)

    cid = m.candidate()
    c = cand.open_candidate(m.cfg, cid, verify=True)
    weak = compare_on_common_sample(m.cfg, rel0.load(pub.PRED), cand._load(c["path"] / pub.PRED), lookback_days=15)
    assert weak["status"] == "ok" and weak["coverage"]["champion"] == weak["coverage"]["challenger"] == 1.0
    assert cand.submit(m.cfg, cid)["status"] == "shadow"
    assert pub.current_release_id(m.cfg) == rel0.release_id

    out = m.advance(FORWARD + 5)
    assert out["status"] == "awaiting_approval", out.get("reason")
    before = pub.open_current(m.cfg)
    history = before.load()
    report = json.loads((c["path"] / "acceptance.json").read_text())
    assert report["forward"]["range"]["start"] == CAL[START]
    assert report["forward"]["coverage"]["label_coverage"] >= 0.9
    wk = report["weekly"]
    assert wk["frozen_exposure"]["net_gain"] > 0 and wk["evidence_mode"] == "strict"
    assert all(d["paired"] for d in wk["decisions"]) and all(p["paired"] for p in report["pairs"])
    assert wk["intraday_quotes"] and wk["industry_basis"] == "captured_with_plan_quotes"
    det = c["path"] / "weekly_details" / wk["details"]["dir"] / "frozen_exposure_other.json"
    body = json.loads(det.read_text())
    assert body["ledger"][0]["orders"] and body["nav"]
    assert wk["frozen_exposure"]["other"]["pnl_contribution"]["by_l2"]
    kept = det.read_bytes()
    det.write_bytes(kept + b" ")
    assert cand.weekly_details_problem(c["path"] / "weekly_details", wk["details"]).startswith("weekly_details_altered")
    det.write_bytes(kept)
    assert report["long"]["range"]["end"] < report["forward"]["range"]["start"]
    assert report["forward"]["sessions"]["ic_valid"] == FORWARD

    # Real weekly inputs: unchanged now, and each revised source is named.
    from app.services.production import intraday_quotes as iq
    from app.services.production import weekly_replay as wr

    c = cand.open_candidate(m.cfg, cid)
    assert cand.forward_check(m.cfg, c, report)["kind"] == "unchanged"
    assert wk["inputs"]["quotes"] == sorted(wk["intraday_quotes"]) and wk["inputs"]["industry_days"]
    day, stage = wk["inputs"]["quotes"][0].split("/")
    store = iq.store_root(m.cfg)
    qf, mf = store / day / f"{stage}.json", store / day / f"{stage}.manifest.json"
    saved = qf.read_bytes(), mf.read_bytes()
    quotes = json.loads(saved[0])
    next(iter(quotes.values()))["close"] += 0.01
    qf.write_bytes(iq._bytes(quotes))
    assert cand.forward_check(m.cfg, c, report)["kind"] == "unverifiable"
    mf.write_bytes(iq._bytes({**json.loads(saved[1]), "sha256": iq._sha(qf.read_bytes())}))
    assert cand.forward_check(m.cfg, c, report)["changed"] == ["weekly.quotes"]
    qf.write_bytes(saved[0])
    mf.write_bytes(saved[1])
    with pytest.MonkeyPatch.context() as p:
        p.setattr(wr, "SELL_FEE_RATE", wr.SELL_FEE_RATE * 2)
        assert cand.forward_check(m.cfg, c, report)["changed"] == ["weekly.costs"]

    res = cand.approve(m.cfg, cid, approver="owner", acceptance=cand.open_candidate(m.cfg, cid)["state"].get("acceptance_version"))
    rel1 = pub.open_current(m.cfg)
    assert rel1.release_id == res["release_id"] and rel1.meta["model_version"] == c["manifest"]["model_version"]
    assert rel1.meta["approved_by"] == "owner" and rel1.meta["model_data_cutoff"] < CAL[120]
    assert _hash(rel1.load().loc[history.index]) == _hash(history)
    assert rel1.meta["official"]["conflicting_dates"] > 0
    # The switch day still trades the cross-section published before it.
    same_day = _check_traced(m, _serve(m))
    assert same_day.ledger()[m.today] == before.release_id

    m.advance(1, shadow=False)
    v1 = _serve(m)
    rel2 = _check_traced(m, v1)
    assert rel2.ledger()[m.today] == rel2.release_id and rel2.meta["model_version"] == rel1.meta["model_version"]
    assert rel2.meta["gate_report"]["candidate_id"] == cid
    assert _hash(rel2.load().loc[history.index]) == _hash(history)

    t1 = _book_first(m, v1["desk"], "e2e-second-batch")
    trades = _trades(m.world.make)
    assert trades[0] == trade
    assert trades[1]["release_id"] == rel2.release_id and t1["executed_count"] == 1

    back = cand.rollback(m.cfg, cid, by="owner")
    rel3 = pub.open_current(m.cfg)
    assert back["ok"] and rel3.meta["model_version"] == m.old_version
    assert _hash(rel3.load()) == _hash(rel2.load())
    assert _trades(m.world.make) == trades
    o = v1["desk"]["plan"]["buys"][-1]
    order = {"instrument": o["instrument"], "side": "BUY", "shares": 100, "price": o["price"]}
    with m.world.make() as db:
        kw = {"signal_asof": v1["desk"]["plan"]["signal_asof"], "release_id": rel2.release_id}
        day = m.world.clock.now.date().isoformat()
        with pytest.raises(rs.LedgerConflict):
            rs.execute_rebalance_orders(db, [order], idempotency_key="e2e-stale-plan", **rs.binding_of(v1["desk"]["plan"]))
        with pytest.raises(ValueError, match="未知"):
            rs.execute_rebalance_orders(db, [order], source="manual", trade_date=day, release_id="nope")
        manual = rs.execute_rebalance_orders(db, [order], source="manual", trade_date=day,
                                             idempotency_key="e2e-manual-1", **kw)
    assert manual["executed"][0]["release_id"] == rel2.release_id
    with pytest.raises(pub.PublishError, match="not bound"):
        sx.export_snapshot(m.cfg)
    assert sx.read_current_snapshot(m.cfg)[1]["release_id"] == rel2.release_id


def test_failures_upstream_leave_signal_snapshot_and_ledger_alone(market, monkeypatch):
    m = market
    with m.world.make() as db:
        rs.update_portfolio_config(db, {"topk": 3, "n_drop": 2, "max_per_l2": 1, "use_market_regime": False})
    view = _serve(m)
    rid = pub.current_release_id(m.cfg)
    ledger = ledger_dump(m.world.make)

    twin = m.candidate("$amount", "AMT")
    rejected = cand.submit(m.cfg, twin)
    assert rejected["status"] == "rejected" and "ic_lift" in rejected["reason"]
    with pytest.raises(pub.PublishError):
        cand.approve(m.cfg, twin, approver="owner", acceptance=cand.open_candidate(m.cfg, twin)["state"].get("acceptance_version"))

    model = m.signals / "models" / "linear.pkl"
    good = model.read_bytes()
    model.write_bytes(good + b"x")
    m.n += 1
    m._calendar()
    failed = online.run_online_step(m.cfg)
    assert not failed["ok"] and "update_failed" in failed["error"]
    assert pub.current_release_id(m.cfg) == rid and pub.publication_status(m.cfg)["ok"]
    model.write_bytes(good)

    with monkeypatch.context() as p:
        p.setattr(pub, "_atomic_copy", lambda *a: (_ for _ in ()).throw(OSError("mirror lost")))
        meta = online.update_online_pred(m.cfg)
    assert meta["receipt"]["mirror_error"] == "mirror lost"
    assert not pub.publication_status(m.cfg)["mirrors_in_sync"]
    assert rs.load_signal_snapshot()[0] == meta["release_id"] != rid
    pub.refresh_mirrors(m.cfg)
    assert pub.publication_status(m.cfg)["ok"]

    with pytest.raises(pub.PublishError, match="not bound"):
        sx.export_snapshot(m.cfg)
    assert sx.read_current_snapshot(m.cfg)[0].name == view["snapshot"]["snapshot_id"]

    with m.world.make() as db:
        stale = fs.with_account_intent(view["board"], db)
    assert stale["account_context"]["state"] == "unavailable"
    assert all(i["account_intent"]["action"] is None for i in stale["watchlist_items"])
    assert ledger_dump(m.world.make) == ledger


def _snapshot_files(m: Market) -> dict[str, str]:
    path, _ = sx.read_current_snapshot(m.cfg)
    return {f.name: f.read_text(encoding="utf-8") for f in sorted(path.iterdir())}


def test_two_release_timeline_with_late_shadow_and_broken_mirror(market, monkeypatch):
    import os

    m = market
    m.cfg["evolution"]["promotion"] = {**TERMS, "min_forward_days": 10}
    with m.world.make() as db:
        rs.update_portfolio_config(db, {"topk": 3, "n_drop": 2, "max_per_l2": 1, "use_market_regime": False})
    timeline: list[dict] = []

    def note(step: str, **kw):
        rel = pub.open_current(m.cfg)
        snap = sx.status(m.cfg)
        timeline.append({"step": step, "session": m.today, "release": rel.release_id,
                         "bundle": pub.release_bundle(rel.meta), "snapshot": snap.get("snapshot_id"),
                         "trades": len(_trades(m.world.make)), **kw})

    a = pub.open_current(m.cfg)
    day_a = m.today
    a_scores = a.load().loc[pd.Timestamp(day_a)].copy()
    evolve.snapshot_champion(m.cfg)
    evaluate.evaluate_production_signal(m.cfg)
    snap_a = sx.export_snapshot(m.cfg)
    cid = m.candidate()
    assert cand.submit(m.cfg, cid)["status"] == "shadow"
    note("A", official_owner=a.ledger()[day_a], official_digest=_hash(a_scores), candidate=cid)

    # B revises A's research scores; the official section of day A stays A's.
    m.advance(1, publish=False, shadow=False)
    day_b = m.today

    def revise(cfg, pred, meta, **kw):
        revised = pred.copy()
        on_a = revised.index.get_level_values("datetime") == pd.Timestamp(day_a)
        revised.loc[on_a, "score"] = -revised.loc[on_a, "score"]
        return pub.publish_release(cfg, revised, meta, **kw)

    with monkeypatch.context() as p:
        p.setattr(online, "publish_release", revise)
        b = pub.open_release(m.cfg, online.update_online_pred(m.cfg)["release_id"])
    assert b.meta["parent_release_id"] == a.release_id
    assert b.ledger()[day_a] == a.release_id and b.ledger()[day_b] == b.release_id
    assert _hash(b.load(pub.PRED).loc[pd.Timestamp(day_a)]) != _hash(a_scores)
    official = evaluate._pinned_signal(m.cfg, pub.current_signal_paths(m.cfg))
    pd.testing.assert_frame_equal(official.loc[pd.Timestamp(day_a)], a_scores)
    note("B", research_digest=_hash(b.load(pub.PRED).loc[pd.Timestamp(day_a)]),
         official_digest=_hash(official.loc[pd.Timestamp(day_a)]), official_owner=b.ledger()[day_a])

    with monkeypatch.context() as p:
        p.setattr(cand, "_now", lambda: f"{CAL[m.n]} 14:46:00")
        cand.advance(m.cfg)
    c = cand.open_candidate(m.cfg, cid)
    late = cand.shadow_manifest(c)["days"][day_b]
    note("late_shadow", shadow_session=day_b, persisted_at=late["persisted_at"], available_at=late["available_at"])

    evaluate.evaluate_production_signal(m.cfg)
    snap_b = sx.export_snapshot(m.cfg)
    path, man = sx.read_current_snapshot(m.cfg)
    assert man["provenance"]["container"] == man["provenance"]["scores_owner"] == b.release_id
    good = _snapshot_files(m)
    (path / "latest_eval.json").write_text("{broken")
    with pytest.raises(pub.PublishError, match="latest_eval.json"):
        sx.read_current_snapshot(m.cfg)
    note("broken_mirror", broken="latest_eval.json")
    assert sx.export_snapshot(m.cfg)["snapshot_id"] == snap_b["snapshot_id"] != snap_a["snapshot_id"]
    assert {k: v for k, v in _snapshot_files(m).items() if k != "manifest.json"} == \
        {k: v for k, v in good.items() if k != "manifest.json"}

    m.desk_day()
    with m.world.make() as db:
        desk = rs.cached_dashboard(db)
    plan = desk["plan"]
    o = plan["buys"][0]
    order = {"instrument": o["instrument"], "side": "BUY", "shares": o["order_shares"], "price": o["price"]}
    kw = {**rs.binding_of(plan), "idempotency_key": "timeline-retry"}
    fills = []
    for _ in range(3):
        with m.world.make() as db:
            fills.append(rs.execute_rebalance_orders(db, [order], **kw)["executed_count"])
    assert fills == [1, 0, 0]
    with m.world.make() as db:
        assert rs.reconcile_ledger(db)["ok"]
    trade = _trades(m.world.make)[0]
    assert trade["release_id"] == b.release_id
    note("repaired_and_booked", fills=fills, trade_release=trade["release_id"])

    out = m.advance(CAL.index(c["state"]["window"]["mature_on"]) + 1 - m.n)
    rep = json.loads((c["path"] / "acceptance.json").read_text())
    assert rep["unpaired"] == {day_b: ["shadow:late"]}
    assert out["status"] in ("insufficient", "rejected") and "unpaired_days" in out["reason"]
    wk = rep["weekly"]
    assert wk["evidence_mode"] == "strict" or wk.get("evidence_gap")
    assert wk["decisions"] and not any(d["paired"] and d["signal_asof"] == day_b for d in wk["decisions"])
    with pytest.raises(pub.PublishError):
        cand.approve(m.cfg, cid, approver="owner", acceptance=cand.open_candidate(m.cfg, cid)["state"].get("acceptance_version"))
    note("candidate_decided", status=out["status"], reason=out["reason"], unpaired=rep["unpaired"],
         weekly_evidence=rep["weekly"].get("evidence_mode"))

    before = pub.open_current(m.cfg)
    owners = before.ledger()
    back = evolve.restore_champion(m.cfg)
    after = pub.open_current(m.cfg)
    assert back["from_release"] == a.release_id and after.meta["republished_from"] == a.release_id
    assert pub.release_bundle(after.meta) == pub.release_bundle(a.meta)
    assert after.ledger() == owners and _hash(after.load()) == _hash(before.load())
    assert _trades(m.world.make) == [trade]
    note("restored_A", owners=len(owners), official_digest=_hash(after.load().loc[pd.Timestamp(day_a)]),
         official_owner=after.ledger()[day_a])
    if dest := os.environ.get("STUDIO_EVIDENCE_DIR"):
        (Path(dest) / "timeline.json").write_text(json.dumps({"input_hash": m.input_hash, "timeline": timeline},
                                                             ensure_ascii=False, indent=2, default=str))


CROSS_REPO = Path(__file__).with_name("fixtures") / "cross_repo_snapshots.json"


def _cross_repo_exports(root: Path, spec: dict, monkeypatch) -> list[dict]:
    """Deterministic exports of the shared cross-repo scenario."""
    from app.services.production import factor_promote
    from app.services.production.factor_contract import validate_factor

    provider = root / "cn"
    (provider / "calendars").mkdir(parents=True)
    (provider / "instruments").mkdir()
    cal = spec["calendar"]
    (provider / "calendars" / "day_future.txt").write_text("\n".join(cal) + "\n")
    (provider / "instruments" / "pool.txt").write_text(
        "".join(f"{c}\t{cal[0]}\t{cal[-1]}\n" for c in spec["codes"]))
    paths = {k: str(root / "prod" / k) for k in ("signal_dir", "report_dir", "state_dir")}
    for p in paths.values():
        Path(p).mkdir(parents=True)
    cfg = {"paths": {**paths, "qlib_root": str(root), "provider_uri": str(provider)},
           "label": dict(LABEL), "market": {"instruments": "pool", "benchmark": BENCH}}
    models = Path(paths["signal_dir"]) / "models"
    models.mkdir()
    (models / "linear.pkl").write_bytes(b"synthetic-member")
    fac = spec["factor"]
    factor_promote.promoted_path(cfg).write_text(
        f"version: 1\nfactors:\n- name: {fac['name']}\n  expression: '{fac['expression']}'\n")
    history: dict[str, list[float]] = {}
    out = []
    for step in spec["steps"]:
        day = step["asof"]
        (provider / "calendars" / "day.txt").write_text("\n".join(d for d in cal if d <= day) + "\n")
        monkeypatch.setattr(pub, "clock", lambda d=day: f"{d} 17:00:00")
        monkeypatch.setattr(pub, "_new_release_id", lambda producer, r=step["release_id"]: r)
        history[day] = step["scores"]
        idx = pd.MultiIndex.from_product([pd.to_datetime(list(history)), spec["codes"]],
                                         names=["datetime", "instrument"])
        pred = pd.DataFrame({"score": [v for row in history.values() for v in row]}, index=idx)
        pub.publish_release(cfg, pred, {"label": LABEL, "instruments": "pool"}, producer="online_update")
        version = pub.data_version(cfg)
        factor_promote.accepted_path(cfg).write_text(json.dumps([{
            **fac, "factor_id": validate_factor(fac["expression"]).factor_id, "ic_mean": 0.02, "icir": 0.16,
            "data_version": version if step["factor_bound"] else "stale"}]))
        ev = {"identity": evaluate.report_identity(cfg, {"release_id": step["release_id"]}), "label": LABEL,
              "range": {"start": cal[0], "end": cal[0]}, "ic_main_board": {"ic_mean": 0.03, "icir": 0.3},
              "topk_main_board": {"topk": 1, "hit_rate": 0.5}}
        (Path(paths["report_dir"]) / "latest_eval.json").write_text(json.dumps(ev))
        sx.export_snapshot(cfg)
        path, man = sx.read_current_snapshot(cfg)
        files = {f.name: f.read_text(encoding="utf-8") for f in sorted(path.iterdir())}
        files["manifest.json"] = sx._bytes({**man, "created_at": f"{day} 17:30:00"}).decode()
        out.append({"pointer": json.loads((path.parent / "CURRENT.json").read_text()), "files": files})
    return out


def test_cross_repo_fixture_matches_the_exporter(tmp_path, monkeypatch):
    fixture = json.loads(CROSS_REPO.read_text(encoding="utf-8"))
    got = _cross_repo_exports(tmp_path, fixture["input"], monkeypatch)
    assert got == fixture["snapshots"]
    first, second, third = (json.loads(s["files"]["manifest.json"]) for s in got)
    assert first["omitted_optional"] == {} and second["omitted_optional"] == {
        "accepted_factors.json": "other_data_version"}
    assert third["provenance"]["scores_owner"] == second["release_id"] != third["release_id"]
    for s in got:
        man = json.loads(s["files"]["manifest.json"])
        body = {"release_id": man["release_id"], "files": {f["name"]: f["sha256"] for f in man["files"]}}
        digest = hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]
        assert s["pointer"]["snapshot_id"] == f"{man['asof']}-{digest}"
