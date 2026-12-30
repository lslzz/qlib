from __future__ import annotations

import fcntl
import importlib.util
import json
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import yaml
from test_freshness import FRI, env  # noqa: F401

from app.services import notify_service
from app.services.production import alerts, jobs, ops_state
from app.services.production import freshness as fr
from app.services.production import publication as pub

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


class Sender:
    def __init__(self, fail=False):
        self.fail, self.sent = fail, []

    def __call__(self, title, body, **_):
        self.sent.append((title, body))
        return {"ok": False, "sent": False, "reason": "send_failed:timeout"} if self.fail else {"ok": True, "sent": True}


def test_dedupe_recovery_and_retry(tmp_path):
    s = Sender(fail=True)
    kw = dict(target="2026-12-29", stage="online", reason="timeout", send=s)
    assert alerts.raise_alert(tmp_path, **kw)["delivery"] == "timeout"
    s.fail = False
    assert alerts.raise_alert(tmp_path, **kw)["delivery"] == "sent"
    assert alerts.raise_alert(tmp_path, **kw)["action"] == "suppressed"
    assert alerts.resolve(tmp_path, "online", send=s)["action"] == "recovered"
    assert alerts.resolve(tmp_path, "online", send=s)["action"] == "none"
    assert len(s.sent) == 3


def test_alerts_are_scrubbed_local_and_separate_from_rebalance(tmp_path, monkeypatch):
    monkeypatch.setenv("QLIB_REBALANCE_WEBHOOK_URL", "http://127.0.0.1:9/x")
    out = alerts.raise_alert(tmp_path, target="d", stage="s", reason="r",
                             detail="GET https://example.com/hook/abc token=zzz failed")
    assert out["delivery"] == "skipped"
    row = json.loads((tmp_path / "ops/alerts/latest.json").read_text())
    assert "example.com" not in row["body"] and "zzz" not in row["body"]
    assert alerts.raise_alert(tmp_path, target="d", stage="t", reason="r", dry_run=True)["delivery"] == "dry_run"
    assert [a["stage"] for a in alerts.active_alerts(tmp_path)] == ["s"]


def test_send_failure_never_leaks_url(monkeypatch):
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"errcode": 93000}')

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        res = notify_service.send_alert("t", "b", webhook_url=f"http://127.0.0.1:{srv.server_port}/qyapi.weixin.qq.com/k")
        assert res["sent"] is False and res["reason"] == "rejected:93000"
    finally:
        srv.shutdown()
    res = notify_service.send_alert("t", "b", webhook_url="http://127.0.0.1:1/secret-path", timeout=1)
    assert "secret-path" not in json.dumps(res)


def _sup(lock, cmd, **kw):
    kw = {"max_wait": 0.3, "poll": 0.05, "grace": 0.5, "busy": lambda: [], **kw}
    return jobs.supervise(cmd, lock_file=lock, **kw)


def test_lock_contention_and_nesting(tmp_path, monkeypatch):
    lock = tmp_path / ops_state.CORE_LOCK
    with lock.open("w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        assert _sup(lock, ["/bin/true"], task="daily") == 75
    assert alerts.active_alerts(tmp_path)[0]["reason"] == "lock_timeout"
    assert _sup(lock, ["/bin/true"], busy=lambda: [42]) == 75
    monkeypatch.setenv("QLIB_JOB_RUN_ID", "x")
    assert _sup(lock, ["/bin/true"]) == 75


def test_supervisor_keeps_exit_code_times_out_and_forwards_signals(tmp_path):
    lock = tmp_path / ops_state.CORE_LOCK
    assert _sup(lock, ["/bin/sh", "-c", "exit 7"], task="daily") == 7
    job = ops_state.read(tmp_path / "ops/job_core.json")
    assert (job["status"], job["exit_code"]) == ("failed", 7)
    assert _sup(lock, ["sleep", "30"], task="daily", run_timeout=0.3) == 124
    threading.Timer(0.4, os.kill, (os.getpid(), signal.SIGTERM)).start()
    assert _sup(lock, ["sleep", "30"], task="daily") == 143
    assert not ops_state.lock_held(lock)
    assert _sup(lock, ["/bin/true"], task="daily") == 0
    assert alerts.active_alerts(tmp_path) == []


def test_alert_failure_does_not_replace_exit_code(tmp_path, monkeypatch):
    monkeypatch.setattr(alerts, "raise_alert", lambda *a, **k: 1 / 0)
    assert _sup(tmp_path / "l", ["/bin/sh", "-c", "exit 5"]) == 5


def test_research_lane_releases_core_lock(tmp_path):
    lock = tmp_path / ops_state.CORE_LOCK
    probe = tmp_path / "production_pipeline.py"
    out = tmp_path / "held"
    probe.write_text(f"import fcntl\nf=open({str(lock)!r},'a')\nfcntl.flock(f, fcntl.LOCK_EX|fcntl.LOCK_NB)\n"
                     f"open({str(out)!r},'w').write('free')\n")
    assert jobs.describe(["bash", "-lc", f"python {probe} capabilities"]) == ("capabilities", "research")
    assert _sup(lock, [sys.executable, str(probe), "capabilities"]) == 0
    assert out.read_text() == "free"


def test_manual_cli_zero_style_failure_is_reported(env):  # noqa: F811
    cfg = env["cfg"]
    rid = pub.current_release_id(cfg)
    ok = {"started_at": "2000-01-01 00:00:00", "online": {"ok": True, "release_id": rid, "asof": FRI}, "eval_error": "boom"}
    assert jobs.report_result(cfg, "daily", ok, daily=True) == 0
    assert [a["stage"] for a in alerts.active_alerts(env["state"])] == ["daily.eval"]
    assert jobs.report_result(cfg, "daily", {"online": {"ok": False, "error": "x"}}, daily=True) == 3
    assert jobs.report_result(cfg, "daily", {"online": {"ok": True, "release_id": "ghost"}}, daily=True) == 3
    (pub.releases_root(cfg) / pub.RECEIPTS).unlink()
    assert jobs.report_result(cfg, "daily", ok, daily=True) == 3


def _cli(name):
    spec = importlib.util.spec_from_file_location(f"cli_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cli_daily_exit_reflects_publication(env, monkeypatch):  # noqa: F811
    cli = _cli("production_pipeline")
    monkeypatch.setattr(cli, "load_pipeline_config", lambda: env["cfg"])
    monkeypatch.setattr(cli, "_print", lambda o: None)
    monkeypatch.setattr(cli, "run_daily", lambda c: {"online": {"ok": False, "error": "x"}})
    assert cli.main(["daily"]) == 3
    rid = pub.current_release_id(env["cfg"])
    monkeypatch.setattr(cli, "run_daily", lambda c: {"online": {"ok": True, "release_id": rid, "asof": FRI}})
    assert cli.main(["daily"]) == 3  # an earlier receipt does not prove this run

    from app.services.production import admission
    monkeypatch.setattr(admission, "target_session", lambda c, now=None: {"target": FRI, "calendar_source": "t"})

    def publish(c):
        env["meta"]()
        return {"online": {"ok": True, "release_id": pub.current_release_id(c), "asof": FRI}}

    monkeypatch.setattr(cli, "run_daily", publish)
    assert cli.main(["daily"]) == 0


def _fresh(env, now):  # noqa: F811
    return fr.check_freshness(env["cfg"], now=datetime.fromisoformat(now), is_running=lambda: False)


def test_unknown_calendar_is_reported_separately(env):  # noqa: F811
    (env["provider"] / "calendars/day_future.txt").unlink()
    rep = _fresh(env, "2026-12-14T21:30")
    names = {c["name"]: c for c in rep["checks"]}
    assert names["calendar"]["severity"] == "fail" and "data_fresh" not in names
    s = Sender()
    fr.notify(rep, env["state"], send=s)
    assert any("unknown_calendar" in b for _, b in s.sent)


def test_first_day_after_holiday_and_missing_start(env):  # noqa: F811
    fut = env["provider"] / "calendars/day_future.txt"
    days = [d for d in fut.read_text().split() if d not in ("2026-12-14", "2026-12-15")]
    fut.write_text("\n".join(days))
    env["meta"]()
    assert _fresh(env, "2026-12-15T21:30")["status"] == "ok"
    rep = _fresh(env, "2026-12-16T21:30")
    assert rep["expected"]["daily_run_day"] == "2026-12-16" and rep["expected"]["floor"] == FRI
    names = {c["name"]: c for c in rep["checks"]}
    assert not names["daily_run"]["ok"]
    strict = fr.check_freshness(env["cfg"], now=datetime.fromisoformat("2026-12-16T21:30"),
                                is_running=lambda: False, allowed_lag_sessions=0)
    assert not {c["name"]: c for c in strict["checks"]}["data_fresh"]["ok"]


def test_same_day_previous_batch_does_not_count(env):  # noqa: F811
    ops_state.write(env["state"] / "ops/results/daily.json", {"at": f"{FRI} 06:45:00", "core_ok": True})
    names = {c["name"]: c for c in _fresh(env, f"{FRI}T21:30")["checks"]}
    assert not names["daily_receipt"]["ok"]


def test_freshness_alert_once_and_recover(env):  # noqa: F811
    env["meta"]("2026-12-10")
    s = Sender()
    for _ in range(2):
        fr.notify(_fresh(env, f"{FRI}T21:30"), env["state"], send=s)
    assert len(s.sent) >= 1
    n = len(s.sent)
    env["meta"](FRI)
    for _ in range(2):
        fr.notify(_fresh(env, f"{FRI}T21:40"), env["state"], send=s)
    assert len(s.sent) == 2 * n and all("已恢复" in t for t, _ in s.sent[n:])


def test_shell_wrappers(tmp_path):
    conf = yaml.safe_load(Path(os.environ["QLIB_STUDIO_PIPELINE_CONFIG"]).read_text())
    for k in ("signal_dir", "report_dir", "state_dir"):
        conf["paths"][k] = str(tmp_path / k)
    path = tmp_path / "p.yaml"
    path.write_text(yaml.safe_dump(conf))
    e = {**os.environ, "QLIB_STUDIO_PIPELINE_CONFIG": str(path), "QLIB_PYTHON": sys.executable,
         "MAX_WAIT_SEC": "1", "POLL_SEC": "0.1", "STOP_GRACE_SEC": "1"}
    r = subprocess.run([str(SCRIPTS / "run_when_pipeline_idle.sh"), "/bin/sh", "-c", "exit 9"], env=e, timeout=60)
    assert r.returncode == 9
    start = time.monotonic()
    r = subprocess.run([str(SCRIPTS / "alert.sh"), "x", "y", "z"], env=e, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and json.loads(r.stdout)["delivery"] == "skipped" and time.monotonic() - start < 30
    r = subprocess.run([str(SCRIPTS / "alert.sh"), "--resolve", "x"], env=e, capture_output=True, text=True, timeout=60)
    assert json.loads(r.stdout)["action"] == "recovered"


def _publish(cfg, asof=FRI):
    import pandas as pd

    idx = pd.MultiIndex.from_product([pd.to_datetime([asof]), ["SH600000"]], names=["datetime", "instrument"])
    out = pub.publish_release(cfg, pd.DataFrame({"score": [1.0]}, index=idx), {}, producer="online_update")
    return {"started_at": ops_state.now_s(), "online": {**out, "ok": True}}


def _target(monkeypatch, day=FRI):
    from app.services.production import admission

    monkeypatch.setattr(admission, "target_session", lambda c, now=None: {"target": day, "calendar_source": "t"})


def test_batch_receipt_binds_run_data_and_release(env, monkeypatch):  # noqa: F811
    cfg = env["cfg"]
    _target(monkeypatch)
    with jobs.batch(cfg) as b:
        res = _publish(cfg)
        v = jobs.assess_daily(cfg, res)
        assert v["core_ok"] and v["chain"]["run_id"] == b["run_id"]
        assert v["chain"]["receipt_data_version"] == b["data_version"]
        assert jobs.report_result(cfg, "daily", res, daily=True) == 0
    assert jobs.batch_receipt(cfg, b["run_id"])["core_ok"]
    assert jobs.batch_receipt(cfg, "other")["publication"] == "unknown"
    with jobs.batch(cfg):
        v = jobs.assess_daily(cfg, res)
    assert v["publication"] == "previous_batch" and not v["core_ok"]


def test_superseded_and_future_batches_are_not_success(env, monkeypatch):  # noqa: F811
    cfg = env["cfg"]
    _target(monkeypatch)
    with jobs.batch(cfg) as b:
        a = _publish(cfg)
        newer = _publish(cfg)["online"]["release_id"]
        v = jobs.assess_daily(cfg, a)
        assert v["publication"] == "superseded" and v["receipt"]["release_id"] == a["online"]["release_id"]
        assert jobs.report_result(cfg, "daily", a, daily=True) == 3
    assert not (env["state"] / "ops/results/daily.json").exists()
    assert pub.current_release_id(cfg) == newer and not jobs.batch_receipt(cfg, b["run_id"])["core_ok"]
    _target(monkeypatch, "2026-12-10")
    with jobs.batch(cfg):
        assert jobs.assess_daily(cfg, _publish(cfg))["failures"][-1][1] == "future_asof"


def test_lagged_target_warns_and_blocks_beyond_tolerance(env, monkeypatch):  # noqa: F811
    cfg = env["cfg"]
    _target(monkeypatch, "2026-12-14")
    with jobs.batch(cfg):
        v = jobs.assess_daily(cfg, _publish(cfg))
    assert v["core_ok"] and v["failures"][0][1] == "data_lagging"
    _target(monkeypatch, "2026-12-15")
    with jobs.batch(cfg):
        assert jobs.assess_daily(cfg, _publish(cfg))["failures"][-1][1] == "stale_signal"


def test_late_task_cannot_overwrite_or_resolve_newer(env):  # noqa: F811
    cfg = env["cfg"]
    ops_state.write(env["state"] / "ops/results/daily.json", {"job_run_id": "B", "started_at": "2099-01-01 00:00:00"})
    jobs.report_result(cfg, "daily", {"started_at": f"{FRI} 20:30:00", "online": {"ok": False}}, daily=True)
    assert ops_state.read(env["state"] / "ops/results/daily.json")["job_run_id"] == "B"
    s = Sender()
    alerts.raise_alert(env["state"], target="2026-12-15", stage="x", reason="r", send=s)
    assert alerts.resolve(env["state"], "x", send=s, target=FRI)["action"] == "none"
    assert alerts.resolve(env["state"], "x", send=s, target="2026-12-15")["action"] == "recovered"


def test_im_recovery_does_not_close_business_fault(tmp_path):
    s = Sender(fail=True)
    for _ in range(3):
        alerts.raise_alert(tmp_path, target=FRI, stage="online", reason="r", send=s)
    assert alerts.active_alerts(tmp_path)[0]["count"] == 3
    s.fail = False
    alerts.raise_alert(tmp_path, target=FRI, stage="online", reason="r", detail="other text", send=s)
    assert len(alerts.active_alerts(tmp_path)) == 1
    assert alerts.resolve(tmp_path, "online", send=s, target=FRI)["action"] == "recovered"
    counts = ops_state.read(tmp_path / "ops/alerts/delivery_counts.json")
    assert counts == {"timeout": 3, "sent": 2}


def test_freshness_flags_same_day_revision_future_and_weekly(env):  # noqa: F811
    cfg = env["cfg"]
    f = env["provider"] / "features/sh600000/volume.day.bin"
    raw = f.read_bytes()
    f.write_bytes(raw[:-4] + b"\x00\x00\x80\x3f")
    names = {c["name"]: c for c in _fresh(env, f"{FRI}T21:30")["checks"]}
    assert names["signal_data_version"]["severity"] == "fail"
    cfg["capabilities"] = {"portfolio": {"weekly_replay": {"standalone": True}}}
    (env["state"] / "last_weekly_replay.json").write_text(json.dumps({"protocol": "weekly_desk_replay_v1"}))
    names = {c["name"]: c for c in _fresh(env, f"{FRI}T21:30")["checks"]}
    assert "outdated protocol" in names["weekly_replay"]["detail"]
    names = {c["name"]: c for c in _fresh(env, "2026-12-10T21:30")["checks"]}
    assert "future" in names["data_fresh"]["detail"] and "future" in names["signal_matches_data"]["detail"]
