from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest
from test_data_audit import _make_provider

from app.services import notify_service
from app.services.production import freshness as fr

FRI = "2026-12-11"


@pytest.fixture()
def env(tmp_path, monkeypatch):
    from app.services.production import publication as pub
    from app.services.production import universe

    monkeypatch.setattr(universe, "filter_pred_tradeable", lambda pred, cfg: pred)
    provider = tmp_path / "root" / "cn_data"
    days = _make_provider(provider, patched=0)
    assert days[-1] == FRI
    future = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-11-02", "2027-01-29")]
    (provider / "calendars" / "day_future.txt").write_text("\n".join(future) + "\n", encoding="utf-8")
    signals, state = tmp_path / "signals", tmp_path / "state"
    signals.mkdir()
    logs = tmp_path / "root" / "apps" / "studio" / "logs"
    logs.mkdir(parents=True)
    upd = tmp_path / "root" / ".qlib" / "update_state"
    upd.mkdir(parents=True)
    cfg = {"paths": {"qlib_root": str(tmp_path / "root"), "provider_uri": str(provider),
                     "signal_dir": str(signals), "state_dir": str(state)}}

    def meta(asof=FRI, fitted_mode="pinned"):
        shutil.rmtree(signals / pub.RELEASES_DIR, ignore_errors=True)
        for name in (pub.CURRENT_FILE, *pub.MIRRORS.values()):
            (signals / name).unlink(missing_ok=True)
        idx = pd.MultiIndex.from_product([pd.to_datetime([asof]), ["SH600000"]], names=["datetime", "instrument"])
        pub.publish_release(cfg, pd.DataFrame({"score": [1.0]}, index=idx),
                            {"fitted_state": {"mode": fitted_mode}}, producer="test")

    def status(st="lagging", updated=f"{FRI}T20:40:00"):
        (upd / "data_update_status.json").write_text(
            json.dumps({"status": st, "updated_at": updated, "reason": "release_lag"}), encoding="utf-8")

    def log(day=FRI, hhmmss="203001", mode="daily", body="==== done (data + evolve-daily) data_updated=1 ===="):
        p = logs / f"daily_cn_data_update_{day.replace('-', '')}_{hhmmss}.log"
        p.write_text(f"[x] ==== daily cn_data update start (mode={mode}) ====\n{body}\n", encoding="utf-8")
        return p

    meta(), status(), log()
    return {"cfg": cfg, "meta": meta, "status": status, "log": log, "logs": logs, "state": state,
            "provider": provider}


def _run(env, now: str, running: bool = False) -> dict:
    return fr.check_freshness(env["cfg"], now=datetime.fromisoformat(now), is_running=lambda: running)


def _by_name(rep) -> dict:
    return {c["name"]: c for c in rep["checks"]}


def test_healthy_chain_is_ok(env):
    rep = _run(env, f"{FRI}T22:45")
    assert rep["status"] == "ok", rep["checks"]
    assert rep["expected"] == {"target": FRI, "floor": "2026-12-10", "daily_run_day": FRI}


def test_unpinned_live_models_only_warn(env):
    env["meta"](fitted_mode="legacy_unpinned")
    rep = _run(env, f"{FRI}T22:45")
    assert rep["status"] == "warn"
    assert not _by_name(rep)["fitted_state"]["ok"]


def test_weekend_and_monday_morning_refer_to_friday_run(env):
    for now in ("2026-12-12T07:30", "2026-12-14T07:30"):
        rep = _run(env, now)
        assert rep["status"] == "ok", (now, rep["checks"])
        assert rep["expected"]["daily_run_day"] == FRI


def test_signal_behind_data_is_fake_success(env):
    env["meta"]("2026-12-10")
    rep = _run(env, f"{FRI}T22:45")
    assert rep["status"] == "fail"
    assert not _by_name(rep)["signal_matches_data"]["ok"]


def test_data_older_than_one_session_lag_fails(env):
    env["log"]("2026-12-15")
    env["status"](updated="2026-12-15T20:40:00")
    rep = _run(env, "2026-12-15T22:45")
    c = _by_name(rep)["data_fresh"]
    assert not c["ok"] and "floor=2026-12-14" in c["detail"]


def test_one_session_lag_is_tolerated(env):
    env["log"]("2026-12-14")
    env["status"](updated="2026-12-14T20:40:00")
    rep = _run(env, "2026-12-14T22:45")
    assert _by_name(rep)["data_fresh"]["ok"]
    assert "one session behind" in _by_name(rep)["data_fresh"]["detail"]


def test_missing_and_unfinished_daily_runs(env):
    for p in env["logs"].glob("*.log"):
        p.unlink()
    assert not _by_name(_run(env, f"{FRI}T22:45"))["daily_run"]["ok"]

    env["log"](body="[x] production_pipeline evolve-daily")
    c = _by_name(_run(env, f"{FRI}T22:45"))["daily_run"]
    assert c["severity"] == "fail" and "without done" in c["detail"]
    c = _by_name(_run(env, f"{FRI}T22:45", running=True))["daily_run"]
    assert c["severity"] == "warn" and "still running" in c["detail"]


def test_retry_logs_do_not_count_as_daily_run(env):
    for p in env["logs"].glob("*.log"):
        p.unlink()
    env["log"](hhmmss="233001", mode="retry", body="==== done (data only) ====")
    assert not _by_name(_run(env, "2026-12-12T07:30"))["daily_run"]["ok"]


def test_fallback_qrun_is_flagged(env):
    env["log"](body="WARN: evolve-daily failed; fallback evolve-daily --skip-challenger\n"
                    "WARN: production_pipeline failed; fallback qrun\n==== done (data + evolve-daily) ====")
    rep = _run(env, f"{FRI}T22:45")
    names = _by_name(rep)
    assert rep["status"] == "warn"
    assert not names["evolve_fallback_qrun"]["ok"] and not names["evolve_degraded"]["ok"]


def test_update_status_stale_fails_and_unrefreshed_warns(env):
    env["status"]("stale")
    assert _by_name(_run(env, f"{FRI}T22:45"))["update_status"]["severity"] == "fail"
    env["status"]("lagging", updated="2026-12-10T20:40:00")
    c = _by_name(_run(env, f"{FRI}T22:45"))["update_status"]
    assert c["severity"] == "warn" and "not refreshed" in c["detail"]


def test_contract_flags_fail(tmp_path, env):
    bad = tmp_path / "bad"
    _make_provider(bad, patched=2)
    env["cfg"]["paths"]["provider_uri"] = str(bad)
    rep = _run(env, f"{FRI}T22:45")
    assert not _by_name(rep)["data_contract"]["ok"]


def test_persist_and_alert_without_webhook(env, monkeypatch):
    monkeypatch.delenv("QLIB_DATA_ALERT_WEBHOOK_URL", raising=False)
    env["meta"]("2026-12-10")
    rep = _run(env, f"{FRI}T22:45")
    out = fr.persist_report(rep, env["state"])
    assert json.loads(out.read_text())["status"] == "fail"
    assert (env["state"] / "alerts.log").read_text().count("\n") == 1
    title, body = fr.format_alert(rep)
    assert "FAIL" in title and "signal_matches_data" in body
    assert notify_service.send_alert(title, body) == {
        "ok": True, "sent": False, "reason": "webhook_not_configured"}


def test_ok_report_does_not_append_alert(env):
    fr.persist_report(_run(env, f"{FRI}T22:45"), env["state"])
    assert not (env["state"] / "alerts.log").exists()


def test_publication_check_flags_missing_release_and_stale_mirror(env):
    signals = Path(env["cfg"]["paths"]["signal_dir"])
    assert _by_name(_run(env, f"{FRI}T22:45:00"))["publication"]["ok"]

    (signals / "pred_tradeable.pkl").write_bytes(b"tampered")
    check = _by_name(_run(env, f"{FRI}T22:45:00"))["publication"]
    assert not check["ok"] and check["severity"] == "fail" and "pred_tradeable.pkl" in check["detail"]

    shutil.rmtree(signals / "releases")
    (signals / "CURRENT.json").unlink()
    (signals / "pred_latest.meta.json").write_text(json.dumps({"asof": FRI}), encoding="utf-8")
    check = _by_name(_run(env, f"{FRI}T22:45:00"))["publication"]
    assert not check["ok"] and check["severity"] == "warn"


import version_cases as vc  # noqa: E402


@pytest.mark.parametrize("case", vc.CASES, ids=vc.IDS)
def test_freshness_classifies_versions_and_batches(env, monkeypatch, case):
    vc.stage(env, monkeypatch, case)
    rep = vc.fresh(env)
    vc.expect(rep.get("identity"), case)
    names = _by_name(rep)
    assert names["signal_data_version"]["ok"] is (case[4] == "consistent")
    if case[4] != "consistent":
        assert vc.ISSUE[case[4]] in names["signal_data_version"]["detail"]
    if case[5] != "consistent":
        assert not names[vc.ISSUE[case[5]]]["ok"]
    if case[4] == "same_day_revision":
        assert names["signal_data_version"]["severity"] == "fail"
