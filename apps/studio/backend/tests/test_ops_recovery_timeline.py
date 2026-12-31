"""One fault-recovery timeline from Wednesday night to the next Monday's daily run."""

from __future__ import annotations

import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import yaml
from page_world import ledger_dump
from test_production_isolation import INFO, FakeLauncher
from test_research_to_publication_contract import CAL, CODES, Market, _hash, _trades

from app.db import database
from app.services import focus_service as fs
from app.services import rebalance_service as rs
from app.services import watchlist_store as ws
from app.services.production import admission, alerts, jobs, online, ops_state, prewarm, research
from app.services.production import candidates as cand
from app.services.production import freshness as fr
from app.services.production import intraday_quotes as iq
from app.services.production import isolation as iso
from app.services.production import pipeline_status as ps
from app.services.production import provider_version as pv
from app.services.production import publication as pub
from app.services.production import weekly_replay as wr
from app.services.settings_store import get_mlflow_tracking_uri

THU, FRI, MON = CAL[208], CAL[209], CAL[210]


class Versions:
    """Sealed provider versions behind one atomically swapped entry."""

    def __init__(self, m: Market):
        self.m = m
        self.entry = m.tmp / "cn_data"
        self.base = m.root
        m.cfg["paths"]["provider_uri"] = str(self.entry)
        self.install(m.today)

    def install(self, day: str, *, revise: bool = False) -> Path:
        staged = self.m.tmp / f"staged-{len(list(pv.versions_dir(self.entry).glob('dv1-*')))}"
        shutil.copytree(self.entry.resolve() if self.entry.exists() else self.base, staged)
        (staged / "calendars" / "day.txt").write_text("\n".join(CAL[:CAL.index(day) + 1]) + "\n")
        if revise:
            f = staged / "features" / CODES[0].lower() / "amount.day.bin"
            v = np.fromfile(f, "<f4")
            v[CAL.index(day) + 1] *= 1.5
            v.tofile(f)
        parent = self.entry.resolve().name if self.entry.exists() else None
        tree = pv.seal(staged, self.entry, pv.build_manifest(staged, parent=parent))
        link = self.entry.with_name(".next")
        link.symlink_to(tree)
        os.replace(link, self.entry)
        self.m.root, self.m._init = tree, None
        return tree


def _amount(tree: Path, day: str) -> float:
    return float(np.fromfile(tree / "features" / CODES[0].lower() / "amount.day.bin", "<f4")[CAL.index(day) + 1])


def _runner(effects):
    def run(cmd, cfg, *, stage, run_id, env, state, workdir, cwd):
        conf = yaml.safe_load(Path(env["QLIB_STUDIO_PIPELINE_CONFIG"]).read_text())
        code = effects[stage](conf, env) or "pass"
        return iso.run_isolated([sys.executable, "-c", code], cfg, stage=stage, run_id=run_id, workdir=workdir,
                                cwd=cwd, env=env, state=state, launcher=FakeLauncher(), info=INFO, poll=0.05)
    return run


def _rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()] if path.is_file() else []


def test_fault_recovery_timeline(tmp_path, monkeypatch):
    from qlib.config import C

    from app.services.production import common

    # Research stages run in-process here and redirect the process-wide MLflow store.
    exp = C.__dict__["_default_config"]["exp_manager"]["kwargs"]
    monkeypatch.setitem(exp, "uri", exp["uri"])
    monkeypatch.setattr(common, "_pre_research_mlflow", None)
    for k in ("MLFLOW_TRACKING_URI", "QLIB_MLFLOW_URI"):
        monkeypatch.setenv(k, os.environ.get(k, exp["uri"]))
    monkeypatch.setattr(Market, "_intraday", lambda self: None)
    m = Market(tmp_path, monkeypatch)
    monkeypatch.setattr(rs, "_session_days", lambda: CAL)
    cfg, make = m.cfg, m.world.make
    cfg["capabilities"]["portfolio"]["weekly_replay"] = {"standalone": True, "preset": "top5",
                                                         "use_inverse_vol": False}
    cfg["evolution"]["isolation"] = {"grace_sec": 0.5}
    state = Path(cfg["paths"]["state_dir"])
    ops = state / "ops"
    lock = state / ops_state.CORE_LOCK
    sent: list[str] = []
    monkeypatch.setattr(alerts, "send_alert", lambda t, b, **k: sent.append(t) or {"ok": True, "sent": True})
    clock = {"now": f"{m.today} 21:00:00"}
    monkeypatch.setattr(ops_state, "now_s", lambda: clock["now"])
    monkeypatch.setattr(pub, "clock", lambda: clock["now"])
    monkeypatch.setattr(admission, "target_session", lambda c, now=None: {"target": m.today, "calendar_source": "t"})
    monkeypatch.setattr(database, "SessionLocal", make)
    monkeypatch.setattr(database, "create_tables", lambda: None)
    with make() as db:
        rs.update_portfolio_config(db, {"topk": 5, "n_drop": 2, "max_per_l2": 2, "use_market_regime": False})
        uri = get_mlflow_tracking_uri(db)

    cid = m.candidate()
    assert cand.submit(cfg, cid)["status"] == "shadow"
    c = cand.open_candidate(cfg, cid)
    assert c["state"]["window"]["mature_on"] == FRI
    m.advance(CAL.index(THU) - m.n)
    assert m.today == CAL[207]

    ver = Versions(m)
    timeline: list[dict] = []

    def note(step: str, **kw):
        rel = pub.open_current(cfg)
        timeline.append({"step": step, "at": clock["now"], "session": m.today, "release": rel.release_id,
                         "data_version": pub.data_version(cfg), "trades": len(_trades(make)), **kw})

    def status():
        return ps.pipeline_status(cfg, now=datetime.fromisoformat(clock["now"]), live_scopes=lambda: [])

    def daily(at: str, body=None) -> tuple[str, int]:
        clock["now"] = at
        job = ops_state.begin_job(state, "daily")
        with monkeypatch.context() as p:
            p.setenv("QLIB_JOB_RUN_ID", job["run_id"])
            p.setenv("QLIB_JOB_LANE", "core")
            with jobs.batch(cfg) as b:
                res = body() if body else online.run_online_step(cfg)
                code = jobs.report_result(cfg, "daily", {"started_at": at, "finished_at": at, "online": res},
                                          daily=True)
        ops_state.end_job(state, job, status="failed" if code else "ok", exit_code=code,
                          reason=f"exit_{code}" if code else None)
        return b["run_id"], code

    def desk(**kw):
        with make() as db:
            return rs.cached_dashboard(db, **kw)

    # 1. Before the daily run.
    run0, code = daily(f"{m.today} 21:00:00")
    assert code == 0
    a = pub.open_current(cfg)
    a_scores = a.load().copy()
    m.desk_day()
    assert prewarm.prewarm_pages(cfg, session=make)["ok"]
    research.enqueue(cfg, "interpret", "stale")
    ledger0 = ledger_dump(make)
    v = status()
    assert v["daily"]["state"] == "ok" and "interpret" in v["research_queue"]
    note("before_daily", run_id=run0, business=prewarm.business_digest(make),
         caches=len(list(m.world.cache.glob("*.json"))), queue=sorted(v["research_queue"]), expected_session=THU)

    # 2. Same-day correction while an older research task is still reading.
    m.n += 1
    first = ver.install(THU)
    seen = {}

    def reading(conf, env):
        pinned = Path(conf["paths"]["provider_uri"])
        before = _amount(pinned, THU)
        seen["new"] = ver.install(THU, revise=True)
        assert pinned == first and env[pv.PIN_ENV] == str(first) and pv.leased(first)
        assert _amount(pinned, THU) == before != _amount(seen["new"], THU) and pv.verify(first)
        (Path(conf["paths"]["state_dir"]) / "last_interpret.json").write_text(json.dumps({"ok": True}))

    old = research.run(cfg, ["interpret"], runner=_runner({"interpret": reading}))
    assert old["inputs"]["data_version"] == first.name and old["stages"]["interpret"]["status"] == "superseded"
    second = seen["new"]
    assert not pv.leased(first)

    # 3. The deadline passes with only the previous receipt; a valid one then recovers once.
    run1, code = daily(f"{THU} 20:40:00", lambda: {**a.meta, "ok": True, "release_id": a.release_id})
    assert code == jobs.CORE_FAIL_EXIT and jobs.batch_receipt(cfg, run1)["publication"] == "previous_batch"
    assert status()["daily"]["state"] == "previous_batch"
    o = status()["outlook"]
    assert o["job"] == "failed" and o["release"]["readable"] and o["release"]["release_id"] == a.release_id
    assert not o["release"]["from_this_job"] and o["version"] == "unverified"
    logs = tmp_path / "apps/studio/logs"
    logs.mkdir(parents=True)
    (logs / f"daily_cn_data_update_{THU.replace('-', '')}_203001.log").write_text(
        "[x] ==== daily cn_data update start (mode=daily) ====\n==== done (data + evolve-daily) ====\n")
    upd = tmp_path / ".qlib/update_state/data_update_status.json"
    ops_state.write(upd, {"status": "ok", "updated_at": f"{THU}T20:35:00", "calendar_end": THU,
                          "data_version": second.name})

    def fresh(at):
        rep = fr.check_freshness(cfg, now=datetime.fromisoformat(f"{THU}T{at}"), is_running=lambda: False)
        fr.persist_report(rep, state)
        fr.notify(rep, state)
        return {x["name"]: x for x in rep["checks"]}

    bad = fresh("21:30")
    assert not bad["daily_receipt"]["ok"] and not bad["signal_matches_data"]["ok"]
    fresh("21:31")
    run2, code = daily(f"{THU} 21:40:00")
    assert code == 0 and jobs.batch_receipt(cfg, run2)["data_version"] == second.name
    good = fresh("21:45")
    assert good["daily_receipt"]["ok"] and good["signal_matches_data"]["ok"]
    seen_now = status()
    assert seen_now["outlook"]["job"] == "ok" and seen_now["outlook"]["version"] == "verified"
    assert seen_now["chain"]["identity"]["issues"] == ops_state.read(state / "freshness_check.json")["identity"]["issues"]
    fresh("21:46")
    trail = _rows(ops / "alerts/history.jsonl")
    for stage in ("daily.publication", "freshness.daily_receipt", "freshness.signal_matches_data"):
        kinds = [r["kind"] for r in trail if r["stage"] == stage]
        assert kinds == ["alert", "recovered"], (stage, kinds)
    history = {j["run_id"]: j for j in _rows(ops / "jobs.jsonl")}
    assert history[run1]["exit_code"] == 3 and history[run2]["exit_code"] == 0
    b = pub.open_current(cfg)
    assert b.manifest["data_version"] == second.name and b.meta["parent_release_id"] == a.release_id
    cand.advance(cfg)
    note("daily_recovered", failed_run=run1, failed_exit=3, run_id=run2, pinned_old=first.name,
         old_research=old["stages"]["interpret"]["status"],
         alerts=[(r["stage"], r["kind"]) for r in trail if r["stage"] in ("daily.publication",
                                                                           "freshness.daily_receipt")])

    # 4. Prewarm interrupted by a release switch and by user edits.
    m.desk_day()
    real = rs.cached_dashboard

    def switching(db, **kw):
        view = real(db, **kw)
        online.update_online_pred(cfg)
        return view

    with monkeypatch.context() as p:
        p.setattr(rs, "cached_dashboard", switching)
        out = prewarm.prewarm_pages(cfg, session=make)
    assert "all:release_changed" in out["failures"] and ledger_dump(make) == ledger0
    switched = out["failures"]
    b = pub.open_current(cfg)
    assert prewarm.prewarm_pages(cfg, session=make)["business_unchanged"]
    assert desk()["cache"]["state"] == "fresh" and fs.get_focus_board(uri)["cache"]["state"] == "fresh"
    with make() as db:
        rs.upsert_position(db, instrument=CODES[-1], shares=100, avg_cost=10.0)
    ws.add_watchlist(CODES[1], name="c")
    d1, f1 = desk(), fs.get_focus_board(uri)
    assert d1["cache"]["state"] == f1["cache"]["state"] == "computed"
    assert d1["release_id"] == f1["release_id"] == b.release_id
    assert d1["plan"]["summary"]["position_count"] == 1
    ledger1 = ledger_dump(make)
    out = prewarm.prewarm_pages(cfg, session=make)
    assert out["ok"] and out["business_unchanged"] and ledger_dump(make) == ledger1
    lat = prewarm.measure_latency(desk, lambda: None, n=5, release_id=b.release_id, expect="fresh")
    assert lat["correct_version_rate"] == 1.0
    note("prewarm", interrupted=switched, pages=[(x["page"], x["release_id"]) for x in out["pages"]],
         invalidated=[d1["cache"]["state"], f1["cache"]["state"]], latency=lat)

    # 5. Friday plan and review from two separately sealed quote sets.
    def quotes(stage, at, limit_up=None):
        clock["now"] = f"{FRI} {at}"
        m.world.clock.now = datetime.fromisoformat(clock["now"])
        m.world.quotes.time = clock["now"]
        feed = {x: {"name": x, "close": 11.0 if x == limit_up else 10.0, "prev": 10.0,
                    "change": 0.1 if x == limit_up else 0.0, "quote_time": clock["now"]} for x in CODES}
        res = iq.capture(cfg, stage, fetch=lambda cs: {x: feed[x] for x in cs},
                         now=lambda: m.world.clock.now, source="test_feed", pause=0)
        assert res["status"] == "sealed", res
        assert iq.decision_job(cfg, stage, FRI) == 0
        return res["sha256"]

    plan_sha = quotes("plan", "14:44:00")
    with make() as db:
        plan = rs.list_decisions(db, day=FRI)[0]
    buys = plan["body"]["decision"]["buys"]
    assert len(buys) >= 2 and plan["release_id"] == b.release_id and plan["plan_id"]
    victim = buys[0]["instrument"]
    review_sha = quotes("review", "14:49:00", victim)
    with make() as db:
        review, kept = rs.list_decisions(db, day=FRI)
    assert kept == plan and review["plan_id"] == plan["plan_id"] and review["release_id"] == b.release_id
    assert plan["body"]["quote_sha256"] == plan_sha != review_sha == review["body"]["quote_sha256"]
    orders = review["body"]["orders"]
    cancelled = [o for o in orders if o["review"] == "cancelled"]
    assert [(o["instrument"], o["reason"]) for o in cancelled] == [(victim, "limit_up")]
    final = [{"instrument": o["instrument"], "side": o["side"], "shares": o["shares"], "price": o["review_price"]}
             for o in orders if o["review"] == "passed"]
    kw = {**{k: plan["body"]["binding"][k] for k in rs.BINDING}, "idempotency_key": "ops-friday"}
    c0 = cancelled[0]
    with make() as db:
        with pytest.raises(rs.BookingRefused, match="limit_up"):
            rs.execute_rebalance_orders(db, [*final, {"instrument": c0["instrument"], "side": c0["side"],
                                                      "shares": c0["shares"], "price": c0["review_price"]}], **kw)
        booked = rs.execute_rebalance_orders(db, final, **kw)
    assert booked["executed_count"] == len(final) > 0
    assert booked["review_ref"]["quote_sha256"] == review_sha
    assert plan["body"]["original"]["quote_store"] == str(iq.store_root(cfg))
    note("friday_decision", plan_id=plan["plan_id"], plan_quotes=plan_sha, review_quotes=review_sha,
         cancelled=cancelled, final_orders=final)

    # 6. After Friday's close: one failed research stage, one proxy-only replay.
    m.n += 1
    ver.install(FRI)
    run3, code = daily(f"{FRI} 20:40:00")
    assert code == 0
    decided = cand.advance(cfg)
    acc = json.loads((c["path"] / "acceptance.json").read_text())
    assert acc["weekly"]["evidence_mode"] == "proxy" and decided["status"] == "insufficient" and "weekly_evidence" in decided["reason"]
    with pytest.raises(pub.PublishError):
        cand.approve(cfg, cid, approver="owner", acceptance=cand.open_candidate(cfg, cid)["state"].get("acceptance_version"))
    assert pub.model_version(m.signals / "models") == m.old_version
    clock["now"] = f"{FRI} 21:30:00"
    res = research.run(cfg, ["alpha360", "weekly_replay"], runner=_runner({
        "alpha360": lambda conf, env: "raise SystemExit(2)",
        "weekly_replay": lambda conf, env: wr.run_weekly_replay(conf) and None}))
    assert res["failed"] == ["alpha360"] and res["stages"]["weekly_replay"]["status"] == "ok", res["stages"]
    v = status()
    stages = {s["stage"]: s["status"] for s in v["stages"]}
    assert stages["alpha360"] != "ok" and stages["weekly_replay"] == "ok"
    assert v["weekly"]["state"] == "ok" and v["weekly"]["report"]["evidence_mode"] == "research_proxy"
    assert v["intraday"]["latest_day"] == FRI
    m.desk_day()
    ev = next(x["evidence"] for x in desk()["presets"] if x["id"] == "top5")
    assert ev["execution_model"] == "daily_bar_proxy" and ev["limitations"] and not ev["validated"]
    note("friday_close", run_id=run3, stages=stages, weekly=v["weekly"]["report"]["evidence_mode"],
         candidate=decided["status"], candidate_reason=decided["reason"], desk_limitations=ev["limitations"])

    # 7. Next daily run: a crashed job leaves nothing behind, a restart books nothing twice.
    trades = _trades(make)
    pidfile = tmp_path / "leftover"
    crash = ("import subprocess, os\n"
             "p = subprocess.Popen(['sleep', '60'])\n"
             f"open({str(pidfile)!r}, 'w').write(str(p.pid))\n"
             "os._exit(9)")
    clock["now"] = f"{MON} 20:30:00"
    assert jobs.supervise([sys.executable, "-c", crash], lock_file=lock, max_wait=1, poll=0.05, grace=1,
                          busy=lambda: [], task="daily") == 9
    assert ops_state.proc_start(int(pidfile.read_text())) is None and not ops_state.lock_held(lock)
    assert status()["core"]["state"] == "idle"
    m.n += 1
    ver.install(MON)
    run4, code = daily(f"{MON} 20:50:00")
    assert code == 0 and len({run0, run1, run2, run3, run4}) == 5
    with make() as db:
        again = rs.execute_rebalance_orders(db, final, **kw)
        assert again["duplicate"] and again["executed_count"] == 0
        assert rs.reconcile_ledger(db)["ok"]
        assert {e["event_key"]: e for e in rs.list_decisions(db, day=FRI)}[plan["event_key"]] == plan
    assert _trades(make) == trades
    last = pub.open_current(cfg)
    assert _hash(pub.open_release(cfg, a.release_id).load()) == _hash(a_scores)
    assert _hash(last.load().loc[a_scores.index]) == _hash(a_scores)
    assert last.ledger()[a.meta["asof"]] == a.ledger()[a.meta["asof"]]
    assert pv.verify(first) and pv.verify(second)
    note("next_daily", crashed_exit=9, run_id=run4, leftover_processes=0, duplicate_fills=0,
         old_release_intact=a.release_id)
    if dest := os.environ.get("STUDIO_EVIDENCE_DIR"):
        (Path(dest) / "ops_timeline.json").write_text(json.dumps(
            {"input_hash": m.input_hash, "timeline": timeline}, ensure_ascii=False, indent=2, default=str))


from test_freshness import env  # noqa: E402,F401
import version_cases as vc  # noqa: E402


@pytest.mark.parametrize("case", vc.CASES, ids=vc.IDS)
def test_status_and_freshness_agree_on_identity(env, monkeypatch, case):  # noqa: F811
    vc.stage(env, monkeypatch, case)
    rep = vc.fresh(env)
    fr.persist_report(rep, env["state"])
    chain = vc.view(env)["chain"]
    vc.expect(rep.get("identity"), case)
    assert chain["identity"] == rep["identity"]
