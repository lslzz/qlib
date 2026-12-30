"""Heavy stages: bounded cgroup runs, isolated research lane, uninterrupted daily core."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from app.services.production import isolation as iso
from app.services.production import jobs, ops_state, research
from app.services.production import publication as pub
from app.services.production.research_store import locate, results, root

GB = iso.GB
INFO = {"MemTotal": 30 * GB, "MemAvailable": 20 * GB}


def test_alpha360_uses_configured_universe(monkeypatch):
    from app.services.production import train_ensemble as te

    captured = {}
    monkeypatch.setattr(te, "train_and_publish", lambda cfg, **kw: captured.update(kw) or {"ok": True})
    te.train_alpha360({"capabilities": {"alpha360": {"instruments": "csi300"}}}, publish=False)
    assert captured == {"dataset_kind": "Alpha360", "publish": False, "instruments": "csi300"}
    captured.clear()
    te.train_alpha360({"capabilities": {}}, publish=False)
    assert captured["instruments"] is None


def test_budget_is_the_smaller_of_cap_and_spare_memory():
    b = iso.memory_budget({"evolution": {"capabilities_memory_max_gb": 18}}, "x", INFO)
    assert b["limit"] == 17 * GB and b["high"] < b["limit"] and b["sufficient"]
    b = iso.memory_budget({"evolution": {"capabilities_memory_max_gb": 10}}, "x", INFO)
    assert b["limit"] == 10 * GB
    legacy = iso.memory_budget({"evolution": {"capabilities_memory_high_pct": 80,
                                              "capabilities_memory_max_pct": 85}}, "x", INFO)
    assert legacy["source"] == "legacy_percent" and legacy["high"] < legacy["limit"]
    per = iso.memory_budget({"evolution": {"isolation": {"stages": {"y": {"timeout_sec": 7}}}}}, "y", INFO)
    assert per["timeout"] == 7


class FakeLauncher:
    def __init__(self, *, unavailable=None, confirm=True, events=None, daemon=None):
        self.unavailable, self.confirm, self.events, self.daemon = unavailable, confirm, events or {}, daemon
        self.started = []

    def available(self, env):
        return self.unavailable

    def command(self, unit, budget, report, cmd):
        self.started.append(unit)
        report.write_text(json.dumps({"confirmed": self.confirm, "events": self.events, "child_exit": 0,
                                      "memory_peak": 123}))
        return cmd

    def members(self, report):
        return []

    def kill(self, unit, sig, env):
        pass

    def daemon_reason(self, unit, env):
        return self.daemon


def _run(tmp_path, code, launcher=None, info=INFO, **kw):
    cfg = {"evolution": {"isolation": {"grace_sec": 0.5}}}
    return iso.run_isolated([sys.executable, "-c", code], cfg, stage="s", run_id="r1", workdir=tmp_path / "w",
                            cwd=tmp_path, env=dict(os.environ), state=tmp_path, launcher=launcher or FakeLauncher(),
                            info=info, poll=0.05, **kw)


def test_no_systemd_or_no_memory_never_runs_bare(tmp_path):
    marker = tmp_path / "ran"
    code = f"open({str(marker)!r}, 'w')"
    fake = FakeLauncher(unavailable="systemd_run_missing")
    assert _run(tmp_path, code, fake)["status"] == "isolation_unavailable" and not fake.started
    low = _run(tmp_path, code, info={"MemTotal": 30 * GB, "MemAvailable": 5 * GB})
    assert low["status"] == "insufficient_memory"
    assert not marker.exists()


@pytest.mark.parametrize("code,kw,status", [
    ("pass", {}, "ok"),
    ("raise SystemExit(2)", {}, "failed"),
    ("import os,signal; os.kill(os.getpid(), 9)", {}, "killed"),
    ("import os; os.kill(os.getpid(), 9)", {"events": {"oom_kill": 1}}, "oom"),
    ("import os; os.kill(os.getpid(), 9)", {"daemon": "systemd_oom"}, "oom"),
    ("raise SystemExit(143)", {}, "terminated"),
    ("pass", {"confirm": False}, "isolation_unconfirmed"),
])
def test_exit_classification_needs_evidence(tmp_path, code, kw, status):
    rec = _run(tmp_path, code, FakeLauncher(**kw))
    assert rec["status"] == status and rec["run_id"] == "r1"
    saved = json.loads((tmp_path / "ops/stages/s.json").read_text())
    assert saved["status"] == status and saved["memory_peak"] == 123


def test_timeout_reaps_the_whole_process_group(tmp_path):
    pidfile = tmp_path / "child"
    code = ("import signal,subprocess,time\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "p=subprocess.Popen(['python3','-c','import signal,time; signal.signal(15, signal.SIG_IGN); time.sleep(60)'])\n"
            f"open({str(pidfile)!r},'w').write(str(p.pid))\n"
            "time.sleep(60)")
    rec = _run(tmp_path, code, timeout_sec=1)
    assert rec["status"] == "timeout" and rec["timed_out"] and rec["leftover_pids"] == []
    assert ops_state.proc_start(int(pidfile.read_text())) is None


def test_stage_guard_refuses_outside_its_cgroup(tmp_path):
    report = tmp_path / "g.json"
    guard = iso.STUDIO / "scripts/stage_guard.py"
    r = subprocess.run([sys.executable, str(guard), str(report), "1024", "nope.scope", "--", "/bin/true"])
    assert r.returncode == 125 and json.loads(report.read_text())["confirmed"] is False


def _pred(days=("2026-12-24", "2026-12-25"), v=1.0):
    idx = pd.MultiIndex.from_product([pd.to_datetime(list(days)), ["SH600000", "SZ000001"]],
                                     names=["datetime", "instrument"])
    return pd.DataFrame({"score": [v] * len(idx)}, index=idx)


@pytest.fixture()
def cfg(tmp_path, monkeypatch):
    from app.services.production import universe

    monkeypatch.setattr(universe, "filter_pred_tradeable", lambda pred, cfg: pred)
    base = tmp_path / "production"
    paths = {k: str(base / n) for k, n in (("signal_dir", "signals"), ("report_dir", "reports"),
                                           ("state_dir", "state"))}
    for p in paths.values():
        Path(p).mkdir(parents=True)
    prov = tmp_path / "provider"
    (prov / "calendars").mkdir(parents=True)
    (prov / "calendars/day.txt").write_text("2026-12-24\n2026-12-25\n")
    c = {"paths": {**paths, "provider_uri": str(prov), "qlib_root": str(tmp_path)},
         "label": {"expression": "Ref($close, -5) / Ref($close, -1) - 1", "name": "RET5"},
         "capabilities": {"portfolio": {"riskdata_root": str(base / "state/riskdata")}}, "evolution": {}}
    (base / "signals/models").mkdir()
    (base / "signals/models/lightgbm.pkl").write_bytes(b"m")
    pub.publish_release(c, _pred(), {"asof": "2026-12-25"}, producer="test")
    yield c


def _tree(d: Path) -> dict[str, str]:
    return {str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in d.rglob("*") if p.is_file() and "ops" not in p.parts and ".tmp-" not in p.name}


def _runner(effect=None, status="ok", code=0):
    def run(cmd, cfg, *, stage, run_id, env, state, **_):
        conf = yaml.safe_load(Path(env["QLIB_STUDIO_PIPELINE_CONFIG"]).read_text())
        if effect:
            effect(conf, stage)
        rec = {"stage": stage, "run_id": run_id, "status": status, "ok": status == "ok", "exit_code": code}
        ops_state.record_stage(state, rec)
        return rec
    return run


def _write_interp(conf, stage):
    rep = Path(conf["paths"]["report_dir"]) / "interpret"
    rep.mkdir(exist_ok=True)
    (rep / "a.csv").write_text("x")
    (rep / "summary.json").write_text(json.dumps({"dir": str(rep)}))
    (Path(conf["paths"]["state_dir"]) / "last_interpret.json").write_text(json.dumps({"ok": True, "dir": str(rep)}))
    (Path(conf["paths"]["signal_dir"]) / "models/lightgbm.pkl").write_bytes(b"changed")


def test_successful_stage_lands_in_research_results_only(cfg):
    prod = Path(cfg["paths"]["signal_dir"]).parent
    before = {k: v for k, v in _tree(prod).items()}
    out = research.run(cfg, ["interpret"], runner=_runner(_write_interp))
    assert out["ok"], out
    after = {k: v for k, v in _tree(prod).items() if not k.startswith("research/")}
    assert after == before
    saved = json.loads(locate(cfg, "state_dir", "last_interpret.json").read_text())
    assert saved["research_run_id"] == out["run_id"]
    assert saved["input_release_id"] == pub.current_release_id(cfg)
    assert saved["dir"] == str(results(cfg, "report_dir") / "interpret")


def test_stale_or_missing_output_is_not_success(cfg):
    (Path(cfg["paths"]["state_dir"]) / "last_train_a360.json").write_text(json.dumps({"ok": True}))
    out = research.run(cfg, ["alpha360"], runner=_runner())
    assert out["stages"]["alpha360"]["status"] == "missing_output"
    out = research.run(cfg, ["alpha360"], runner=_runner(status="timeout", code=143))
    assert out["failed"] == ["alpha360"]
    assert not (results(cfg, "state_dir") / "last_train_a360.json").exists()
    from app.services.production.alerts import active_alerts

    assert {a["reason"] for a in active_alerts(cfg["paths"]["state_dir"])} == {"missing_output", "timeout"}


def test_provider_change_during_stage_discards_result(cfg):
    def effect(conf, stage):
        _write_interp(conf, stage)
        with open(Path(cfg["paths"]["provider_uri"]) / "calendars/day.txt", "a") as f:
            f.write("2026-12-28\n")

    out = research.run(cfg, ["interpret"], runner=_runner(effect))
    assert out["stages"]["interpret"]["status"] == "input_changed"
    assert not results(cfg, "report_dir").exists()


def test_same_stage_twice_is_refused_while_running(cfg):
    seen = {}

    def effect(conf, stage):
        _write_interp(conf, stage)
        seen["again"] = research.run(cfg, ["interpret"], runner=_runner(_write_interp))

    assert research.run(cfg, ["interpret"], runner=_runner(effect))["ok"]
    assert seen["again"]["status"] == "busy"
    assert not ops_state.lock_held(research.lock_path(cfg))


def test_daily_core_runs_while_research_is_stuck(cfg):
    lock = Path(cfg["paths"]["state_dir"]) / ops_state.CORE_LOCK
    with research.lane_lock(cfg) as got:
        assert got
        assert research.drain(cfg)["reason"] == "queue_empty"
        research.enqueue(cfg, "portfolio", "stale")
        research.enqueue(cfg, "portfolio", "again")
        assert list(research.queued(cfg)) == ["portfolio"]
        code = jobs.supervise(["/bin/true"], lock_file=lock, max_wait=1, poll=0.05, busy=lambda: [], task="daily")
        assert code == 0
        assert research.launch_detached(cfg)["status"] == "busy"
    assert research.drain(cfg, runner=_runner())["failed"] == ["portfolio"]
    assert research.queued(cfg) == {}


def test_full_portfolio_refresh_and_challenger_are_deferred(cfg, monkeypatch):
    from app.services.production import evolve, portfolio_run

    monkeypatch.setattr(portfolio_run, "run_portfolio", lambda *a, **k: pytest.fail("inline portfolio"))
    monkeypatch.setattr(evolve, "run_challenger_retrain", lambda *a, **k: pytest.fail("inline training"))
    assert portfolio_run.refresh_portfolio_if_stale(cfg)["status"] == "deferred"
    (Path(cfg["paths"]["state_dir"]) / "last_portfolio.json").write_text("{broken")
    assert portfolio_run.refresh_portfolio_if_stale(cfg)["reason"] == "portfolio_missing"
    assert evolve.schedule_challenger(cfg, force=True)["status"] == "deferred"
    assert set(research.queued(cfg)) == {"portfolio", "challenger"}


def test_challenger_candidate_is_imported_and_offered(cfg, monkeypatch):
    from app.services.production import candidates

    offered = {}
    monkeypatch.setattr(candidates, "offer", lambda c, cid, screen, evo, **kw: offered.update(cid=cid, **kw)
                        or {"status": "shadow"})

    def effect(conf, stage):
        m = candidates.stage(conf, _pred(v=2.0), {"asof": "2026-12-25"}, source="retrain")
        (Path(conf["paths"]["state_dir"]) / "last_train_a158.json").write_text(json.dumps(m))
        (Path(conf["paths"]["state_dir"]) / "last_challenger.json").write_text(json.dumps({
            "ok": True, "candidate_id": m["candidate_id"], "last_challenger_at": "2026-12-29 21:00:00",
            "offer": {"screen": {"promote": True}, "base_bundle": candidates.bundle_id(conf),
                      "base_release": pub.current_release_id(conf)}}))

    out = research.run(cfg, ["challenger"], runner=_runner(effect))
    assert out["ok"], out
    assert candidates.open_candidate(cfg, offered["cid"], verify=True)
    saved = json.loads(locate(cfg, "state_dir", "last_challenger.json").read_text())
    assert saved["decision"] == "shadowed" and "offer" not in saved
    assert candidates.latest_pred_path(cfg, "a158").parent.name == offered["cid"]


def test_workspace_keeps_release_provenance_and_private_caches(cfg):
    first = pub.current_release_id(cfg)
    pub.publish_release(cfg, _pred(("2026-12-25", "2026-12-26")), {}, producer="test")
    (Path(cfg["paths"]["state_dir"]) / "riskdata/20261225").mkdir(parents=True)
    assert not Path(research.workspace(cfg, "w0")[1]["capabilities"]["portfolio"]["riskdata_root"]).exists()
    (Path(cfg["paths"]["state_dir"]) / "riskdata/identity.json").write_text(
        json.dumps({"data_version": pub.data_version(cfg)}))
    wd, conf = research.workspace(cfg, "w1")
    assert (pub.releases_root(conf) / first / pub.MANIFEST).is_file()
    risk = Path(conf["capabilities"]["portfolio"]["riskdata_root"])
    assert root(cfg) in risk.parents and (risk / "20261225").is_dir()
    assert root(cfg) in Path(conf["capabilities"]["dynamic_bench"]["ddgda_cache_root"]).parents


def test_capabilities_bundle_uses_the_lane(cfg, monkeypatch):
    from app.services.production import challengers, pipeline

    calls = []
    monkeypatch.setattr(challengers, "run_signal_challengers", lambda c: calls.append(c) or {"ok": True})
    monkeypatch.setattr(iso, "run_isolated", _runner(status="insufficient_memory", code=None))
    out = pipeline.run_capabilities_bundle(cfg)
    assert not out["ok"] and "portfolio" in out["failed"] and "ddgda" in out["failed"]
    assert calls == [cfg]
    assert (results(cfg, "state_dir") / "last_capabilities_bundle.json").is_file()


def test_api_refuses_second_heavy_job(monkeypatch):
    from fastapi.testclient import TestClient

    from app.main import app
    from app.services.production.config import load_pipeline_config

    with research.lane_lock(load_pipeline_config()) as got, TestClient(app) as client:
        assert got
        assert client.post("/api/production/run/capabilities").status_code == 409
        assert client.post("/api/production/run/rolling-online").status_code == 409
    launched = []
    monkeypatch.setattr(research, "launch_detached", lambda c, argv: launched.append(argv) or {"ok": True, "pid": 1})
    with TestClient(app) as client:
        assert client.post("/api/production/run/portfolio?mode=enhanced").status_code == 200
    assert launched == [("research", "portfolio_enhanced")]


def test_training_stage_uses_lane_mlflow_and_imports_its_candidate(cfg, monkeypatch):
    from app.services.production import candidates

    cfg["paths"]["mlflow_uri"] = f"file:{Path(cfg['paths']['state_dir']).parent / 'prod_mlruns'}"
    seen = {}

    def effect(conf, stage):
        m = candidates.stage(conf, _pred(v=2.0), {"asof": "2026-12-25"}, source="train_a158")
        (Path(conf["paths"]["state_dir"]) / "last_train_a158.json").write_text(json.dumps(m))
        seen["cid"] = m["candidate_id"]

    inner = _runner(effect)

    def runner(cmd, c, **kw):
        seen.update(uri=kw["env"]["QLIB_MLFLOW_URI"], cmd=cmd[2:])
        return inner(cmd, c, **kw)

    out = research.run(cfg, ["train"], runner=runner)
    assert out["ok"], out
    lane = f"file:{(root(cfg) / 'mlruns').resolve()}"
    assert seen["uri"] == lane and seen["cmd"] == ["train", "Alpha158"]
    assert candidates.open_candidate(cfg, seen["cid"], verify=True)["state"]["status"] == "staged"
    assert research.workspace(cfg, "again")[1]["paths"]["mlflow_uri"] == lane


@pytest.mark.parametrize("argv,stages", [
    (["portfolio"], ["portfolio"]), (["portfolio", "weekly"], ["weekly_replay"]), (["hyperparam"], ["hyperparam"]),
    (["apply-hyperparam"], ["apply_hyperparam"]), (["label-ab"], ["label_ab"]), (["interpret"], ["interpret"]),
    (["official-report"], ["official_report"]), (["dynamic-bench"], ["rolling_baseline", "ddgda"]),
    (["ddgda"], ["ddgda"]), (["nested", "day"], ["nested"]), (["nested", "hf"], ["nested_hf"])])
def test_manual_heavy_commands_map_to_stages(cfg, argv, stages):
    assert research.stages_for(cfg, argv) == stages


def test_routed_commands_are_known_to_the_core_lock():
    assert set(research.ROUTED_COMMANDS) <= set(jobs.RESEARCH_COMMANDS)
    assert jobs.describe(["python", "scripts/production_pipeline.py", "train"]) == ("train", "research")
    for s in research.STAGES.values():
        assert s.args[0] in (*research.ROUTED_COMMANDS, "challenger", "rolling-online")


@pytest.mark.parametrize("argv", [["portfolio", "x"], ["interpret", "lightgbm"], ["hyperparam", "--fast"]])
def test_unknown_heavy_arguments_are_refused(cfg, argv):
    with pytest.raises(ValueError):
        research.stages_for(cfg, argv)


def test_qlib_records_into_the_configured_mlflow_store(tmp_path):
    store = tmp_path / "lane_mlruns"
    provider = tmp_path / "cn"
    for d in ("calendars", "instruments", "features"):
        (provider / d).mkdir(parents=True)
    (provider / "calendars" / "day.txt").write_text("2026-12-25\n")
    (provider / "instruments" / "all.txt").write_text("")
    code = f"""
import qlib
from app.services.production.common import ensure_qlib
ensure_qlib({{"paths": {{"provider_uri": {str(provider)!r}, "mlflow_uri": {"file:" + str(store)!r}}}, "research_run": {{"run_id": "r"}}}})
qlib.init(provider_uri={str(provider)!r}, region="cn")
from qlib.workflow import R
print(R.exp_manager.uri)
"""
    env = {k: v for k, v in os.environ.items() if k != "QLIB_MLFLOW_URI"}
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True,
                         timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert f"file:{store}" in out.stdout.splitlines() and not (tmp_path / "mlruns").exists()


def test_production_init_leaves_the_research_mlflow_store(tmp_path):
    store = tmp_path / "lane_mlruns"
    provider = tmp_path / "cn"
    for d in ("calendars", "instruments", "features"):
        (provider / d).mkdir(parents=True)
    (provider / "calendars" / "day.txt").write_text("2026-12-25\n")
    (provider / "instruments" / "all.txt").write_text("")
    code = f"""
import os
from qlib.config import C
from app.services.production.common import ensure_qlib
exp = C.__dict__["_default_config"]["exp_manager"]["kwargs"]
before = exp["uri"]
lane = {{"paths": {{"provider_uri": {str(provider)!r}, "mlflow_uri": {"file:" + str(store)!r}}}, "research_run": {{"run_id": "r"}}}}
core = {{"paths": {{"provider_uri": {str(provider)!r}}}}}
ensure_qlib(lane)
ensure_qlib(lane)
os.environ["QLIB_RESEARCH_STAGE"] = "train"
ensure_qlib(core)
assert exp["uri"] == lane["paths"]["mlflow_uri"]
del os.environ["QLIB_RESEARCH_STAGE"]
ensure_qlib(core)
assert exp["uri"] == before and "QLIB_MLFLOW_URI" not in os.environ
"""
    env = {k: v for k, v in os.environ.items() if k not in ("QLIB_MLFLOW_URI", "QLIB_RESEARCH_STAGE")}
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True,
                         timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]





@pytest.mark.parametrize("flags,mode", [({}, "off"), ({"standalone": True}, "standalone"), ({"enabled": True}, "inline"),
                                      ({"enabled": True, "standalone": True}, "conflict")])
def test_weekly_replay_schedule(cfg, monkeypatch, flags, mode):
    from app.services.production import pipeline, portfolio_run, weekly_replay

    cfg["capabilities"]["portfolio"]["weekly_replay"] = flags
    assert research.weekly_plan(cfg) == mode
    plan = pipeline._capabilities_plan(cfg)
    for fn in ("prepare_riskdata", "run_topk_dropout", "run_soft_topk", "run_enhanced_indexing"):
        monkeypatch.setattr(portfolio_run, fn, lambda c: {"ok": True})
    calls = []
    monkeypatch.setattr(weekly_replay, "run_weekly_replay", lambda c: calls.append(1) or {"ok": True})
    out = portfolio_run.run_portfolio(cfg)
    for st in plan:
        if st == "weekly_replay":
            portfolio_run.run_portfolio(cfg, mode="weekly")
    assert len(calls) == (1 if mode in ("inline", "standalone") else 0)
    if not calls or mode != "inline":
        assert out["weekly_replay"]["status"] == {"off": "not_scheduled", "standalone": "standalone",
                                                  "conflict": "config_conflict"}[mode]


def test_duplicate_weekly_request_runs_once_and_partial_is_visible(cfg):
    cfg["capabilities"]["portfolio"]["weekly_replay"] = {"enabled": True}
    seen = []

    def effect(conf, stage):
        seen.append(stage)
        (Path(conf["paths"]["state_dir"]) / "last_portfolio.json").write_text(json.dumps({
            "topk_dropout": {"ok": True}, "enhanced_indexing": {"ok": False, "status": "blocked",
                                                                  "blocked_reason": "no_benchmark_weights"}}))

    out = research.run(cfg, ["portfolio", "weekly_replay"], runner=_runner(effect))
    assert seen == ["portfolio"] and out["status"] == "degraded" and out["partial"] == ["portfolio"]
    comp = out["stages"]["portfolio"]["components"]
    assert comp["enhanced_indexing"] == {"status": "blocked", "reason": "no_benchmark_weights"}
    assert out["stages"]["weekly_replay"]["skipped"]


def test_release_change_during_research_is_superseded(cfg):
    def effect(conf, stage):
        _write_interp(conf, stage)
        assert conf["research_run"]["owners"] and conf["research_run"]["data_end"] == "2026-12-25"
        pub.publish_release(cfg, _pred(), {}, producer="other")

    out = research.run(cfg, ["interpret"], runner=_runner(effect))
    assert out["stages"]["interpret"]["status"] == "superseded"
    assert not results(cfg, "report_dir").exists()


def test_locate_ignores_copied_mtime(cfg):
    import os

    r = results(cfg, "state_dir")
    r.mkdir(parents=True)
    (r / "last_interpret.json").write_text(json.dumps({"research_run_id": "20261229T100000-x-1"}))
    p = Path(cfg["paths"]["state_dir"]) / "last_interpret.json"
    p.write_text(json.dumps({"finished_at": "2026-12-01 10:00:00"}))
    os.utime(r / "last_interpret.json", (0, 0))
    assert locate(cfg, "state_dir", "last_interpret.json") == r / "last_interpret.json"
