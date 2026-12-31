"""Booking a scheduled plan must consume the final review of that plan."""

from __future__ import annotations

import contextlib
import json
import shutil

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.models import (PortfolioDecisionEvent, PortfolioLedgerEvent, PortfolioNavRevision,
                           PortfolioOrderRequest, PortfolioTrade)
from app.services import rebalance_service as rs
from test_rebalance_cash_conservation import DAY, _Desk, _issue, _manual, _order, _race, _state, ledger  # noqa: F401

A, B = "SH600183", "SH600000"


class Book(_Desk):
    def __init__(self, ledger, monkeypatch, **kw):  # noqa: F811
        super().__init__(ledger, monkeypatch, **kw)
        self.live = ledger[2]
        self.plan_event = self.event("scheduled_plan")
        self.binding = {k: self.plan_event["body"]["binding"][k] for k in rs.BINDING}
        self.orders = [_order(o["side"], o["shares"], inst=o["instrument"])
                       for o in self.plan_event["body"]["original"]["plan"]["orders"]]
        self.n = 0

    def one(self, inst=A, **kw):
        return {**next(o for o in self.orders if o["instrument"] == inst), **kw}

    def body(self, orders=None, key=None, **kw):
        self.n += 1
        return {**self.binding, "orders": self.orders if orders is None else orders,
                "idempotency_key": key or f"sched-key-{self.n:03d}", **kw}

    def post(self, orders=None, key=None, **kw):
        return self.c.post("/api/portfolio/execute", json=self.body(orders, key, **kw))

    def ledger(self):
        with self.make() as s:
            return (rs.get_config(s).cash_balance, rs._holdings(s, rs.DEFAULT_ACCOUNT),
                    [(t.id, t.commission) for t in s.query(PortfolioTrade)],
                    s.query(PortfolioOrderRequest).count(), s.query(PortfolioLedgerEvent).count(),
                    s.query(PortfolioNavRevision).count(),
                    s.query(PortfolioDecisionEvent).filter_by(kind="order_booked").count())

    def refused(self, why, orders=None, **kw):
        before = self.ledger()
        r = self.post(orders, **kw)
        after = self.ledger()
        assert r.status_code in (400, 409), (r.status_code, r.json().get("executed_count"), after[:2])
        assert after == before
        assert why in r.json()["detail"], r.json()
        ev = self.c.get("/api/portfolio/decisions").json()["items"][0]
        assert ev["kind"] == "order_refused"
        assert ev["body"]["code"] and ev["body"]["reason"] == r.json()["detail"]
        assert ev["summary"]["stage"] == "refusal" and ev["summary"]["booked"] is None
        return ev

    def edit_review(self, fn, reseal=False, **cols):
        with self.make() as s:
            e = s.query(PortfolioDecisionEvent).filter_by(kind="scheduled_review").one()
            b = json.loads(e.body)
            raw = fn(b)
            if reseal:
                b["review_sha256"] = rs._review_digest(b)
            e.body = raw or json.dumps(b)
            for k, v in cols.items():
                setattr(e, k, v)
            s.commit()


@pytest.fixture
def d(ledger, monkeypatch):  # noqa: F811
    return Book(ledger, monkeypatch)


# ---- the three reviewed counterexamples ----

def test_cancelled_order_is_refused_with_its_reason(d):
    review = d.review(d.quotes(SH600183={"change": 0.10}))
    d.at("14:48:20")
    ev = d.refused("limit_up", [d.one(A)])
    assert ev["body"]["review_event"] == f"scheduled:{DAY}:review"
    assert ev["body"]["unexecuted"][0]["reason"] == "limit_up"
    d.untouched()
    assert d.event()["body"] == review and d.ledger()[-1] == 0


def test_booking_after_strategy_cutoff_is_refused(d):
    d.review()
    assert d.binding["review_deadline"] == f"{DAY} 14:53:00"
    d.at("14:51:00")
    d.refused("booking_expired", [d.one(A)])
    d.untouched()


def test_unreviewed_plan_is_refused(d):
    d.at("14:48:20")
    d.refused("review_missing", [d.one(A)])
    d.untouched()
    kinds = [x["kind"] for x in d.c.get("/api/portfolio/decisions").json()["items"]]
    assert kinds == ["order_refused", "scheduled_plan"]


# ---- normal controls ----

def test_reviewed_batch_books_once_and_names_its_review(d):
    review = d.review()
    d.at("14:48:20")
    r = d.post()
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["executed_count"] == 2
    cash, pos, trades = _state(d.make)
    assert pos == {o["instrument"]: o["shares"] for o in d.orders}
    assert cash == pytest.approx(100000 - sum(t.amount + t.commission for t in trades))
    assert all(t.commission > 0 and t.filled_at == f"{DAY} 14:48:20" for t in trades)
    ev = d.event("order_booked")
    ref = ev["body"]["review_ref"]
    assert ref["review_event"] == f"scheduled:{DAY}:review" and ref["review_sha256"] == review["review_sha256"]
    assert ref["quote_sha256"] == "sha-review"
    assert {f["order_id"] for f in ref["fills"]} == {o["order_id"] for o in review["orders"]}
    assert {f["trade_id"] for f in ref["fills"]} == {t.id for t in trades}
    assert ev["summary"]["origin"] == "scheduled" and ev["summary"]["booked"]["review_event"] == ref["review_event"]
    assert out["review_ref"] == ref
    with d.make() as s:
        assert rs.reconcile_ledger(s)["ok"]
        j = s.query(PortfolioLedgerEvent).filter_by(kind="trade").one()
        assert json.loads(j.detail)["review_event"] == ref["review_event"]


def test_partial_review_allows_only_the_passed_subset(d):
    d.review(d.quotes(SH600183={"change": 0.10}))
    d.at("14:48:20")
    ev = d.refused("limit_up")
    assert {u["instrument"]: u["reason"] for u in ev["body"]["unexecuted"]} == {A: "limit_up", B: "batch_refused"}
    r = d.post([d.one(B)])
    assert r.status_code == 200 and r.json()["executed_count"] == 1
    left = d.event("order_booked")["body"]["review_ref"]["not_booked"]
    assert [(x["instrument"], x["reason"]) for x in left] == [(A, "limit_up")]
    assert _state(d.make)[1] == {B: d.one(B)["shares"]}


def test_unsubmitted_passed_order_is_explained(d):
    d.review()
    assert d.post([d.one(A)]).status_code == 200
    left = d.event("order_booked")["body"]["review_ref"]["not_booked"]
    assert [(x["instrument"], x["reason"]) for x in left] == [(B, "not_submitted")]
    d.refused("plan_already_booked", [d.one(B)])


@pytest.mark.parametrize("make,why", [
    (lambda d: [d.one(A), d.one(A)], "duplicate_order"),
    (lambda d: [d.one(A, shares=d.one(A)["shares"] + 100)], "shares_mismatch"),
    (lambda d: [d.one(A, shares=100)], "shares_mismatch"),
    (lambda d: [d.one(A, side="SELL")], "not_in_original_plan"),
    (lambda d: [d.one(A), _order(inst="SH600999")], "not_in_original_plan"),
    (lambda d: [d.one(A, order_id=f"{d.binding['plan_id']}:9")], "order_id_mismatch"),
])
def test_orders_must_match_the_reviewed_set(d, make, why):
    d.review()
    d.refused(why, make(d))
    d.untouched()


def test_matching_order_id_is_accepted(d):
    review = d.review()
    ids = {o["instrument"]: o["order_id"] for o in review["orders"]}
    assert d.post([{**o, "order_id": ids[o["instrument"]]} for o in d.orders]).status_code == 200


# ---- time ----

@pytest.mark.parametrize("hms,ok", [("14:47:59", False), ("14:48:00", True), ("14:49:59", True),
                                    ("14:50:00", False)])
def test_booking_window(d, hms, ok):
    d.review()
    d.at(hms)
    if ok:
        assert d.post().status_code == 200
    else:
        d.refused("booking_before_review" if hms < "14:48" else "booking_expired")


def test_plan_ttl_before_cutoff_applies(ledger, monkeypatch):  # noqa: F811
    monkeypatch.setattr(rs, "PLAN_TTL_S", 360)
    d = Book(ledger, monkeypatch)
    d.review()
    d.at("14:49:00")
    d.refused("booking_expired")


def test_request_cannot_backfill_time(d):
    d.review()
    d.at("14:51:00")
    d.refused("booking_expired", trade_date=DAY)
    assert d.post([d.one(A, filled_at=f"{DAY} 14:48:30")]).status_code == 400
    d.at("14:48:30")
    d.refused("booking_other_session", trade_date="2026-12-17")
    d.at("14:48:30", day="2026-12-21")
    d.refused("booking_expired", trade_date=DAY)
    d.untouched()


def test_deadline_passing_while_quotes_load_rolls_back(d, monkeypatch):
    d.review()
    d.at("14:49:59")
    real = rs.executable_quotes

    def slow(*a, **k):
        out = real(*a, **k)
        d.at("14:50:00")
        return out

    monkeypatch.setattr(rs, "executable_quotes", slow)
    d.refused("booking_expired")
    d.untouched()


# ---- changes after review ----

@pytest.mark.parametrize("what,why", [("release", "release_changed"), ("account", "account_changed"),
                                      ("owner", "owner_changed"), ("illegal_owner", "owner_changed"),
                                      ("calendar", "not_trading")])
def test_change_after_review_is_refused(d, monkeypatch, what, why):
    d.review()
    d.at("14:48:20")
    if what == "release":
        monkeypatch.setattr(rs, "_release_id", lambda: "rel-10")
    elif what == "account":
        d.c.put("/api/portfolio/config", json={"cash_balance": 90000})
    elif what == "owner":
        monkeypatch.setattr(rs, "signal_owner", lambda r, a: {"scores_release_id": "owner-2", "scores_status": "official"})
    elif what == "illegal_owner":
        monkeypatch.setattr(rs, "signal_owner",
                            lambda r, a: {"scores_release_id": "owner-1", "scores_status": "legacy_unverified"})
    else:
        monkeypatch.setattr(rs, "_session_days", lambda: ["2026-12-17", "2026-12-21"])
    d.refused(why)


def test_new_risk_after_review_cancels(d):
    d.review()
    d.live[A]["change"] = 0.10
    ev = d.refused("limit_up")
    assert ev["body"]["code"] == "post_review_risk"
    d.live[A].update(change=0.0, quote_time=f"{DAY} 14:30:00")
    d.refused("quote_too_old")
    d.untouched()


def test_stale_review_quote_is_refused(d):
    d.review(d.quotes(SH600183={"ts": f"{DAY} 14:38:00"}))
    d.at("14:49:00")
    d.refused("review_quote_stale", [d.one(A)])
    assert d.post([d.one(B)]).status_code == 200


def test_blocked_review_is_refused(d, monkeypatch):
    monkeypatch.setattr(rs, "_release_id", lambda: "rel-10")
    d.review()
    monkeypatch.setattr(rs, "_release_id", lambda: "rel-9")
    d.refused("review_blocked:release_changed")


def test_fully_cancelled_review_is_refused(d):
    d.review(d.quotes(SH600183={"change": 0.1}, SH600000={"change": 0.1}))
    d.refused("limit_up")


@pytest.mark.parametrize("fn,why", [
    (lambda b: b.pop("original") and None, "original_plan_missing"),
    (lambda b: b.update(original_sha256="x"), "original_plan_corrupt"),
    (lambda b: b.update(quote_sha256="x"), "original_plan_mismatch"),
    (lambda b: b.update(decision=[]), "original_plan_corrupt"),
    (lambda b: "{broken", "original_plan_corrupt"),
])
def test_damaged_original_is_refused(d, fn, why):
    d.review()
    d.edit(fn)
    d.refused(why)


def _revive(b):
    for o in b["orders"]:
        o.update(review="passed", reason=None)
    b["review_status"] = "passed"


def _passed(b):
    return next(o for o in b["orders"] if o["review"] == "passed")


@pytest.mark.parametrize("fn,reseal,cols,why", [
    (_revive, False, {}, "review_corrupt"),
    (lambda b: "{broken", False, {}, "review_corrupt"),
    (lambda b: None, False, {"release_id": "rel-x"}, "review_mismatch"),
    (lambda b: None, False, {"plan_id": "plan-x"}, "review_mismatch"),
    (lambda b: b.update(original_sha256="x"), True, {}, "review_mismatch"),
    (lambda b: b.update(plan_quote_sha256="x"), True, {}, "review_mismatch"),
    (lambda b: b.update(quote_sha256=""), True, {}, "review_mismatch"),
    (lambda b: b.update(account_version="acct-x"), True, {}, "review_mismatch"),
    (lambda b: b.update(deadline=f"{DAY} 15:00:00"), True, {}, "review_mismatch"),
    (lambda b: b.update(plan_event="scheduled:x:plan"), True, {}, "review_mismatch"),
    (lambda b: _passed(b).update(shares=100), True, {}, "review_mismatch"),
    (lambda b: _passed(b).update(order_id="x"), True, {}, "review_mismatch"),
    (lambda b: b["orders"][0].update(order_id="x"), True, {}, "review_mismatch"),
    (lambda b: b["orders"].append(dict(_passed(b))), True, {}, "review_mismatch"),
    (lambda b: b["orders"].pop(0) and None, True, {}, "review_mismatch"),
    (lambda b: b.update(review_status="passed"), True, {}, "review_mismatch"),
    (lambda b: b.update(reviewed_at=f"{DAY} 14:50:00"), True, {}, "review_mismatch"),
])
def test_damaged_review_is_refused(d, fn, reseal, cols, why):
    d.review(d.quotes(SH600183={"change": 0.10}))
    d.edit_review(fn, reseal, **cols)
    d.refused(why, [d.one(B)])


# ---- origin ----

def test_origin_is_fixed_by_the_server(d):
    assert d.plan_event["body"]["original"]["plan"]["origin"] == "scheduled"
    assert d.plan_event["summary"]["origin"] == "scheduled"
    d.refused("review_missing", source="simulated", origin="desk")
    for r in (d.post(source="manual", trade_date=DAY), d.post([d.one(A, source="manual")], trade_date=DAY)):
        assert r.status_code == 400 and "手工补录" in r.json()["detail"]
    d.untouched()
    r = _manual(d.c, d.one(A))
    assert r.status_code == 200 and r.json()["executed"][0]["source"] == "manual"
    assert d.event("order_booked")["summary"]["origin"] == "manual"


def test_desk_plan_needs_no_scheduled_event(d):
    r = d.c.post("/api/portfolio/execute", json=_issue(d.make, [_order()]))
    assert r.status_code == 200
    ev = d.event("order_booked")
    assert ev["summary"]["origin"] == "desk" and ev["body"].get("review_ref") is None


def test_another_account_cannot_use_the_plan(d):
    d.review()
    body = d.body()
    with d.make() as s:
        rs.update_portfolio_config(s, {"cash_balance": 100000}, account_key="other")
        with pytest.raises(rs.LedgerConflict):
            rs.execute_rebalance_orders(s, body.pop("orders"), account_key="other", **body)
        assert rs.get_config(s, "other").cash_balance == 100000
        assert s.query(PortfolioTrade).count() == 0


def _rewrite(d, fn):
    f = rs._plan_dir() / f"{d.binding['plan_id']}.json"
    plan = json.loads(f.read_text())
    fn(plan)
    pid = rs._plan_id(plan)
    (rs._plan_dir() / f"{pid}.json").write_text(json.dumps(plan))
    return pid, plan


def test_legacy_plan_without_origin_is_read_only(d):
    pid, _ = _rewrite(d, lambda p: [p.pop(k, None) for k in ("origin", "purpose", "scheduled_event")])
    d.refused("plan_origin_unknown", plan_id=pid)


def test_legacy_scheduled_plan_is_read_only(d):
    pid, plan = _rewrite(d, lambda p: [p.pop(k, None) for k in ("origin", "purpose", "scheduled_event")])

    def downgrade(b):
        b["original"].update(plan=plan, plan_id=pid)
        b["binding"]["plan_id"] = pid
        b["original_sha256"] = rs._digest(b["original"])

    d.edit(downgrade, plan_id=pid)
    assert d.review()["review_status"] == "passed"
    assert d.event("scheduled_plan")["summary"]["origin"] == "legacy_unknown"
    d.refused("plan_origin_unknown", plan_id=pid)


def test_scheduled_plan_without_its_event_is_refused(d):
    with d.make() as s:
        s.query(PortfolioDecisionEvent).delete()
        s.commit()
    d.refused("scheduled_plan_missing")


def test_desk_origin_linked_to_a_scheduled_event_is_refused(d):
    pid, _ = _rewrite(d, lambda p: (p.pop("scheduled_event", None), p.update(origin="desk", purpose="desk_fill")) and None)
    d.edit(lambda b: None, plan_id=pid)
    d.refused("plan_origin_conflict", plan_id=pid)


# ---- durability ----

def test_restart_without_temporary_plan_files(d):
    shutil.rmtree(rs._plan_dir())
    d.review()
    eng = create_engine(d.make.kw["bind"].url, connect_args={"check_same_thread": False})
    body = d.body(key="restart-key")
    orders = body.pop("orders")
    with sessionmaker(autocommit=False, autoflush=False, bind=eng)() as s:
        first = rs.execute_rebalance_orders(s, orders, **body)
    eng.dispose()
    d.at("16:00:00")
    again = d.c.post("/api/portfolio/execute", json={**body, "orders": orders}).json()
    assert again["duplicate"] and again["executed_count"] == 0
    assert again["executed"] == first["executed"] and again["review_ref"] == first["review_ref"]
    assert len(_state(d.make)[2]) == 2


def test_concurrent_keys_book_once(d, monkeypatch):
    d.review()
    monkeypatch.setattr(rs, "_LEDGER_LOCK", contextlib.nullcontext())
    res = _race(d.make, [lambda s, i=i: rs.execute_rebalance_orders(
        s, d.orders, idempotency_key=f"race-key-{i}", **d.binding) for i in range(4)])
    assert sum(isinstance(r, dict) for r in res) == 1, res
    assert all(isinstance(r, (dict, rs.LedgerConflict)) for r in res)
    assert len(_state(d.make)[2]) == 2 and d.ledger()[3] == 1


def test_interrupted_booking_rolls_back_and_can_retry(d, monkeypatch):
    d.review()
    real, before = rs._decision, d.ledger()

    def crash(*a, **k):
        real(*a, **k)
        raise KeyboardInterrupt

    monkeypatch.setattr(rs, "_decision", crash)
    with d.make() as s, pytest.raises(KeyboardInterrupt):
        rs.execute_rebalance_orders(s, d.orders, idempotency_key="crash-key", **d.binding)
    assert d.ledger() == before
    monkeypatch.setattr(rs, "_decision", real)
    assert d.post(key="crash-key").json()["executed_count"] == 2
    with d.make() as s:
        assert rs.reconcile_ledger(s)["ok"]


def test_historical_booking_is_not_repeated(d):
    """A batch booked under the old rule replays its receipt and blocks a second booking."""
    body = d.body(key="history-key")
    with d.make() as s:
        cfg = rs.get_config(s)
        rows = [rs._normalize_order(o, "simulated") for o in d.orders]
        import hashlib
        ident = [DAY, "2026-12-17", [{k: o[k] for k in ("instrument", "side", "shares", "price", "source",
                                                         "commission", "filled_at")} for o in rows],
                 "rel-9", d.binding]
        fp = hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()
        rs._open_journal(s, cfg)
        s.add(PortfolioOrderRequest(account_key=rs.DEFAULT_ACCOUNT, request_key="history-key", request_hash=fp,
                                    source="simulated", plan_id=d.binding["plan_id"],
                                    binding=json.dumps(d.binding), recorded_at=f"{DAY} 14:48:00"))
        rs._book(s, cfg, rows, tdate=DAY, asof="2026-12-17", key="history-key", fingerprint=fp, now=rs._now(),
                 release="rel-9")
        s.commit()
    before = d.ledger()
    again = d.c.post("/api/portfolio/execute", json=body).json()
    assert again["duplicate"] and again["executed_count"] == 0 and len(again["executed"]) == 2
    assert d.ledger() == before
    d.refused("plan_already_booked")


@pytest.mark.parametrize("damage", [None, "plan", "review"])
def test_sealed_quote_store_is_rechecked(ledger, monkeypatch, tmp_path, damage):  # noqa: F811
    from app.services.production import intraday_quotes as iq

    root = tmp_path / "store"
    real = rs.record_scheduled_decision

    def sealed(db, stage, day, quotes, ind, sha):
        man = iq.seal_stage(root, day, stage, quotes, {"items": ind}, {})
        return real(db, stage, day, quotes, ind, man["sha256"], quote_store=str(root))

    monkeypatch.setattr(rs, "record_scheduled_decision", sealed)
    d = Book(ledger, monkeypatch)
    d.review()
    if damage:
        (root / DAY / f"{damage}.json").write_text("{}")
        d.refused("quote_source_changed")
    else:
        assert d.post().status_code == 200


def test_review_reports_remaining_booking_time(d):
    from datetime import datetime

    from app.services.production import intraday_quotes as iq

    d.at("14:48:30")
    out = d.rec()
    assert out["bookable_seconds"] == 90 and out["archive_only"] is False
    t = iq._timing({"started_at": f"{DAY} 14:48:00", "sealed_at": f"{DAY} 14:48:20"},
                   datetime(2026, 12, 18, 14, 48, 25), datetime(2026, 12, 18, 14, 48, 31), out["deadline"], 2)
    assert t["remaining_seconds"] == 89


def test_late_review_is_archive_only(d):
    d.at("14:50:05")
    out = d.rec()
    assert out["archive_only"] and out["bookable_seconds"] == 0 and out["late"]
    d.refused("booking_expired")


def test_review_expires_while_loading_quotes(d, monkeypatch):
    d.review(d.quotes(SH600183={"ts": f"{DAY} 14:38:30"}))
    d.at("14:48:29")
    real = rs.executable_quotes

    def slow(*a, **k):
        out = real(*a, **k)
        d.at("14:48:31")
        return out

    monkeypatch.setattr(rs, "executable_quotes", slow)
    d.refused("review_quote_stale", [d.one(A)])
    d.untouched()
