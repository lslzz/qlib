"""Independent freshness / fake-success check for the daily data + signal chain.

Read-only against the provider, signals and logs; never takes the pipeline lock.
Catches what a green exit code hides: data stale or contract-broken, signal not
advanced to the data, daily run missing / unfinished / degraded to fallbacks.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from datetime import date, datetime
from pathlib import Path
from typing import Any

from app.services.production.data_audit import audit_provider, read_calendar

BAD_UPDATE_STATUS = {"stale", "rejected", "unknown"}
FALLBACK_MARKERS = {
    "evolve_fallback_qrun": "WARN: production_pipeline failed; fallback qrun",
    "evolve_degraded": "WARN: evolve-daily failed",
}
_LOG_RE = re.compile(r"daily_cn_data_update_(\d{8})_(\d{6})\.log$")


def trading_days(provider: Path, upto: date, calendar: list[str] | None = None) -> list[str]:
    """Trading days <= ``upto``, or [] when no forward calendar covers ``upto``.

    The forward calendar is independent of how far the data has been updated; the
    data calendar itself is never used to decide that today is a holiday.
    """
    day = upto.isoformat()
    if calendar is None:
        f = provider / "calendars" / "day_future.txt"
        calendar = f.read_text(encoding="utf-8").split() if f.is_file() else []
    if calendar and calendar[-1] >= day:
        return [d for d in calendar if d <= day]
    return []


def _hhmm(now: datetime) -> str:
    return now.strftime("%H%M")


def expected_sessions(provider: Path, now: datetime, *, ready_hhmm: str = "1600",
                      calendar: list[str] | None = None) -> dict[str, str | None]:
    """``target``: latest closed session; ``floor``: one session earlier (normal release lag)."""
    days = trading_days(provider, now.date(), calendar)
    if days and days[-1] == now.date().isoformat() and _hhmm(now) < ready_hhmm:
        days = days[:-1]
    return {
        "target": days[-1] if days else None,
        "floor": days[-2] if len(days) >= 2 else None,
    }


def daily_run_day(provider: Path, now: datetime, *, grace_hhmm: str, calendar: list[str] | None = None) -> str | None:
    """The trading day whose 20:30 run should have finished by ``now``."""
    days = trading_days(provider, now.date(), calendar)
    if days and days[-1] == now.date().isoformat() and _hhmm(now) < grace_hhmm:
        days = days[:-1]
    return days[-1] if days else None


def _daily_logs(log_dir: Path, day: str, start_hhmm: str) -> list[Path]:
    out = []
    ymd = day.replace("-", "")
    for p in sorted(log_dir.glob(f"daily_cn_data_update_{ymd}_*.log")):
        m = _LOG_RE.search(p.name)
        if not m or m.group(2)[:4] < start_hhmm:
            continue
        head = p.read_text(encoding="utf-8", errors="ignore")[:400]
        if "mode=retry" in head:
            continue
        out.append(p)
    return out


def _daily_running() -> bool:
    try:
        r = subprocess.run(["pgrep", "-f", "daily_cn_data_update.sh"], capture_output=True, timeout=5)
        return r.returncode == 0
    except Exception:
        return False


def _check(name: str, ok: bool, detail: str, *, severity: str = "fail") -> dict[str, Any]:
    return {"name": name, "ok": ok, "severity": "ok" if ok else severity, "detail": detail}


def _snapshot_check(cfg: dict[str, Any], release_id: str | None) -> dict[str, Any] | None:
    if release_id is None or not cfg["paths"].get("report_dir"):
        return None
    from app.services.production import snapshot_export

    st = snapshot_export.status(cfg)
    if st.get("release_id") == release_id:
        return _check("snapshot", True, f"snapshot={st.get('snapshot_id')}")
    return _check("snapshot", False, f"snapshot lags: has {st.get('release_id')} ({st.get('asof')}), live {release_id}",
                  severity="warn")


def _weekly_check(cfg: dict[str, Any], release_id: str | None) -> dict[str, Any] | None:
    from app.services.production import research

    plan = research.weekly_plan(cfg)
    if plan == "off":
        return None
    if plan == "conflict":
        return _check("weekly_replay", False, "config conflict: inline and standalone weekly replay both enabled",
                      severity="warn")
    from app.services.production.weekly_replay import PROTOCOL

    rec = research.latest_weekly(cfg)
    if not rec:
        return _check("weekly_replay", False, "weekly replay scheduled but no report", severity="warn")
    if rec.get("protocol") != PROTOCOL:
        return _check("weekly_replay", False, f"outdated protocol {rec.get('protocol')}", severity="warn")
    if release_id and rec.get("release_id") != release_id:
        return _check("weekly_replay", False, f"report for {rec.get('release_id')}, live {release_id}", severity="warn")
    return _check("weekly_replay", True, f"{PROTOCOL} {release_id}")


def check_freshness(
    cfg: dict[str, Any],
    *,
    now: datetime | None = None,
    status_file: Path | None = None,
    log_dir: Path | None = None,
    audit_days: int = 3,
    daily_start_hhmm: str = "2030",
    daily_grace_hhmm: str | None = None,
    data_deadline_hhmm: str = "2130",
    allowed_lag_sessions: int | None = None,
    is_running=_daily_running,
) -> dict[str, Any]:
    from app.services.production import admission, ops_state
    from app.services.production import publication as pubm
    from app.services.production.time_contract import exchange_calendar

    now = now or datetime.now()
    paths = cfg["paths"]
    root = Path(paths.get("qlib_root") or Path(paths["state_dir"]).parents[3])
    # One resolved provider and one release for the whole check.
    provider = Path(paths["provider_uri"]).resolve()
    cfg = {**cfg, "paths": {**paths, "provider_uri": str(provider)}}
    status_file = status_file or root / ".qlib" / "update_state" / "data_update_status.json"
    log_dir = log_dir or root / "apps" / "studio" / "logs"
    checks: list[dict[str, Any]] = []
    conf = (cfg.get("ops") or {}).get("freshness") or {}
    daily_grace_hhmm = daily_grace_hhmm or str(conf.get("daily_grace") or "2130")
    data_deadline_hhmm = str(conf.get("data_deadline") or data_deadline_hhmm)
    lag_ok = int(conf.get("allowed_lag_sessions", 1) if allowed_lag_sessions is None else allowed_lag_sessions)
    xcal, cal_source = exchange_calendar(cfg)

    cal = read_calendar(provider) if (provider / "calendars" / "day.txt").is_file() else []
    cal_end = cal[-1] if cal else None
    exp = expected_sessions(provider, now, calendar=xcal)
    known = exp["target"] is not None
    if not known:
        checks.append(_check("calendar", False, "unknown: no trading calendar covers today; target day undetermined"))
    data_lag = None
    if not cal_end:
        checks.append(_check("data_fresh", False, f"provider calendar missing: {provider}"))
    elif known:
        if cal_end > now.date().isoformat() or cal_end > exp["target"] and cal_end >= now.date().isoformat():
            checks.append(_check("data_fresh", False, f"future calendar_end={cal_end} (target {exp['target']})"))
        else:
            due = daily_run_day(provider, now, grace_hhmm=data_deadline_hhmm, calendar=xcal)
            days = [d for d in trading_days(provider, now.date(), xcal) if due and d <= due]
            need = days[-1 - lag_ok] if len(days) > lag_ok else None
            data_lag = sum(1 for d in days if d > cal_end)
            if need and cal_end < need:
                checks.append(_check("data_fresh", False,
                                     f"calendar_end={cal_end} < floor={need} (target {exp['target']})"))
            elif data_lag:
                word = "one session behind" if data_lag == 1 else f"{data_lag} sessions behind"
                checks.append(_check("data_fresh", True,
                                     f"calendar_end={cal_end} ({word} target {due}, tolerated)"))
                checks.append(_check("data_lagging", False,
                                     f"target {due} not reached; calendar_end={cal_end}, lag={data_lag}",
                                     severity="warn"))
            else:
                checks.append(_check("data_fresh", True, f"calendar_end={cal_end}"))

    version = None
    if cal_end:
        version = pubm.data_version(cfg)
        rep = audit_provider(provider, days=audit_days, holdings=())
        flagged = rep.get("flagged_days") or []
        checks.append(_check(
            "data_contract",
            bool(rep.get("ok", True)) and not flagged,
            f"flagged_days={flagged}" if flagged else f"last {audit_days} sessions clean; holdings unverified",
        ))
        if admission.required(cfg):
            adm = ops_state.read(Path(paths["state_dir"]) / "data_admission.json") or {}
            if adm.get("data_version") != version:
                checks.append(_check("data_admission", False,
                                     f"no admission record for {version} (last {adm.get('data_version')})",
                                     severity="warn"))
            else:
                checks.append(_check("data_admission", adm.get("status") != "blocked",
                                     f"{adm.get('status')}: {','.join(adm.get('blocked') or []) or '-'}"
                                     f" degraded={','.join(adm.get('degraded') or []) or '-'}"))

    from app.services.production.publication import current_signal_paths, publication_status

    rel = None
    try:
        cur = current_signal_paths(cfg)
        meta_p = cur["meta"]
        rel = pubm.open_release(cfg, cur["release_id"]) if cur["release_id"] else None
        meta = dict(rel.meta) if rel else (json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {})
    except Exception as e:
        meta_p, meta = None, {"_error": str(e)}
    try:
        pub = publication_status(cfg)
    except Exception as e:
        pub = {"ok": False, "release_id": None, "reason": str(e)}
    if rel is not None and pub.get("release_id") != rel.release_id:
        checks.append(_check("publication_changed", False,
                             f"read {rel.release_id}, now {pub.get('release_id')}", severity="warn"))
    if pub.get("release_id") is None:
        checks.append(_check("publication", False, "no versioned release yet; live files are pre-release legacy",
                             severity="warn"))
    else:
        checks.append(_check(
            "publication", bool(pub.get("ok")),
            f"release={pub['release_id']}" + ("" if pub.get("ok") else f" {pub.get('reason')}"),
        ))
    asof = meta.get("asof")
    if not asof:
        checks.append(_check("signal_matches_data", False, f"no readable signal meta at {meta_p}"))
    elif (cal_end and str(asof) > cal_end) or str(asof) > now.date().isoformat():
        checks.append(_check("signal_matches_data", False,
                             f"invalid future signal asof={asof} (calendar_end={cal_end})"))
    elif cal_end and str(asof) < cal_end:
        checks.append(_check(
            "signal_matches_data", False,
            f"signal asof={asof} behind data calendar_end={cal_end} (published_at={meta.get('published_at')})",
        ))
    else:
        checks.append(_check("signal_matches_data", True, f"asof={asof} published_at={meta.get('published_at')}"))
    if asof and known and exp["floor"] and str(asof) < exp["floor"]:
        checks.append(_check("signal_fresh", False, f"signal asof={asof} older than {exp['floor']}"))
    from app.services.production import version_identity as vi

    latest = ops_state.read(ops_state.peek_dir(cfg) / "results" / "daily.json")
    identity = vi.classify(data_version=version, data_day=cal_end, signal_version=meta.get("data_version"),
                           signal_day=asof, release_id=rel.release_id if rel else None,
                           artifact_at=meta.get("published_at"), daily=latest,
                           target_day=admission.target_session(cfg, now).get("target"), now=now,
                           **vi.context(cfg, rel.release_id if rel else None, daily_grace_hhmm))
    if rel is not None and (ops_state.peek_dir(cfg) / "results").is_dir():
        why = identity["usage"]["blocked_by"]
        checks.append(_check("identity_evidence", identity["ready"],
                             f"level={identity['level']}: {','.join(why)}" if why else "all evidence consistent",
                             severity="fail" if identity["level"] == "fail" else "warn"))
    if rel is not None and (version or cal_end):
        kind = identity["version"]
        pair = f"release data_version={meta.get('data_version')}, provider {version}"
        # Unproven identity stays unverified; only proven differences keep failing.
        checks.append(_check("signal_data_version", kind == "consistent",
                             f"data_version={version}" if kind == "consistent" else f"{vi.VERSION_ISSUE[kind]}: {pair}",
                             severity="warn" if kind in ("incomparable", "missing") else "fail"))
    if asof:
        mode = (meta.get("fitted_state") or {}).get("mode")
        checks.append(_check(
            "fitted_state", mode == "pinned",
            f"live models fitted_state={mode or 'unknown'}; next full train pins features/processors",
            severity="warn",
        ))

    snap = _snapshot_check(cfg, rel.release_id if rel else None)
    if snap:
        checks.append(snap)
    weekly = _weekly_check(cfg, rel.release_id if rel else None)
    if weekly:
        checks.append(weekly)

    run_day = daily_run_day(provider, now, grace_hhmm=daily_grace_hhmm, calendar=xcal)
    try:
        st = json.loads(status_file.read_text(encoding="utf-8")) if status_file.exists() else None
    except Exception:
        st = None
    if st is None:
        checks.append(_check("update_status", False, f"missing/unreadable {status_file}", severity="warn"))
    elif st.get("status") in BAD_UPDATE_STATUS:
        checks.append(_check("update_status", False, f"status={st.get('status')} reason={st.get('reason')}"))
    else:
        updated = str(st.get("updated_at") or "")
        due = f"{run_day}T{daily_start_hhmm[:2]}:{daily_start_hhmm[2:]}" if run_day else ""
        behind = bool(due) and updated < due
        checks.append(_check(
            "update_status", not behind,
            f"status={st.get('status')} updated_at={updated}" + (f" (not refreshed since {due})" if behind else ""),
            severity="warn",
        ))

    if run_day:
        logs = _daily_logs(log_dir, run_day, daily_start_hhmm)
        if not logs:
            checks.append(_check("daily_run", False, f"no daily run log for {run_day} after {daily_start_hhmm}"))
        else:
            text = logs[-1].read_text(encoding="utf-8", errors="ignore")
            done = "==== done (data + evolve-daily)" in text
            if done:
                checks.append(_check("daily_run", True, f"{logs[-1].name} finished"))
            elif is_running():
                limit = float((cfg.get("ops") or {}).get("run_timeout_sec") or 14400)
                m = _LOG_RE.search(logs[-1].name)
                started = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
                over = (now - started).total_seconds() > limit
                checks.append(_check("daily_run", False,
                                     f"{logs[-1].name} {'overrun' if over else 'still running'}",
                                     severity="fail" if over else "warn"))
            else:
                checks.append(_check("daily_run", False, f"{logs[-1].name} ended without done marker"))
            for name, marker in FALLBACK_MARKERS.items():
                if marker in text:
                    checks.append(_check(name, False, f"{logs[-1].name}: {marker}", severity="warn"))

    if run_day:
        d = ops_state.peek_dir(cfg)
        res = ops_state.read(d / "results" / "daily.json")
        if res and str(res.get("at") or "") >= f"{run_day} {daily_start_hhmm[:2]}:{daily_start_hhmm[2:]}":
            fails = [f["stage"] for f in res.get("failures") or []]
            rid = rel.release_id if rel else None
            same = res.get("release_id") == rid
            checks.append(_check("daily_receipt", bool(res.get("core_ok")) and same,
                                 f"release={res.get('release_id')} current={rid} status={res.get('publication')}"
                                 f" failed={','.join(fails) or '-'}",
                                 severity="fail"))
            issue = vi.BATCH_ISSUE.get(vi.classify_batch(res))
            if issue:
                checks.append(_check(issue, False, f"{issue}: job={res.get('job_run_id')} receipt_job="
                                     f"{(vi.receipt_of(res) or {}).get('job_run_id')}", severity="warn"))
            if res.get("core_ok") and fails:
                checks.append(_check("daily_stages", False, ",".join(fails), severity="warn"))
        elif (d / "results" / "daily.json").parent.is_dir() and not is_running():
            checks.append(_check("daily_receipt", False, f"no daily result since {run_day} {daily_start_hhmm}"))

    worst = "fail" if any(c["severity"] == "fail" for c in checks) else (
        "warn" if any(c["severity"] == "warn" for c in checks) else "ok"
    )
    return {
        "status": worst,
        "ok": worst == "ok",
        "checked_at": now.isoformat(timespec="seconds"),
        "expected": {**exp, "daily_run_day": run_day},
        "calendar_end": cal_end,
        "calendar_source": cal_source,
        "data_lag_sessions": data_lag,
        "data_version": version,
        "signal_asof": asof,
        "release_id": rel.release_id if rel else None,
        "signal_data_version": meta.get("data_version"),
        "identity": identity,
        "weekly_replay_schedule": _weekly_mode(cfg),
        "checks": checks,
    }


def _weekly_mode(cfg: dict[str, Any]) -> str:
    from app.services.production.research import weekly_plan

    mode = weekly_plan(cfg)
    return "not_scheduled" if mode == "off" else mode


def format_alert(report: dict[str, Any]) -> tuple[str, str]:
    bad = [c for c in report["checks"] if not c["ok"]]
    title = f"[qlib] 数据/信号新鲜度检查 {report['status'].upper()}"
    lines = [
        f"检查时间：{report['checked_at']}",
        f"数据截止：{report.get('calendar_end')}，信号 asof：{report.get('signal_asof')}",
        f"期望：{report['expected']}",
        "",
    ]
    lines += [f"- **{c['name']}**（{c['severity']}）：{c['detail']}" for c in bad]
    return title, "\n".join(lines)


def persist_report(report: dict[str, Any], state_dir: Path) -> Path:
    state_dir.mkdir(parents=True, exist_ok=True)
    out = state_dir / "freshness_check.json"
    tmp = out.with_name(f".{out.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, out)
    if not report["ok"]:
        with (state_dir / "alerts.log").open("a", encoding="utf-8") as f:
            f.write(json.dumps({k: report[k] for k in ("checked_at", "status", "checks")}, ensure_ascii=False) + "\n")
    return out


ALERT_WARNINGS = {"evolve_fallback_qrun", "evolve_degraded", "data_lagging", "snapshot",
                  "signal_data_version"}


def notify(report: dict[str, Any], state_dir: Path, *, send=None) -> list[dict[str, Any]]:
    """One deduplicated alert per failing check and one recovery when it clears."""
    from app.services.production import alerts

    exp = report["expected"]
    target = exp.get("daily_run_day") or exp.get("target") or report["checked_at"][:10]
    out = []
    seen = set()
    for c in report["checks"]:
        stage = f"freshness.{c['name']}"
        seen.add(stage)
        if c["severity"] == "fail" or (not c["ok"] and c["name"] in ALERT_WARNINGS):
            reason = "unknown_calendar" if c["name"] == "calendar" else c["severity"]
            out.append(alerts.raise_alert(state_dir, target=target, stage=stage, reason=reason,
                                          detail=c["detail"], send=send))
        elif c["ok"]:
            res = alerts.resolve(state_dir, stage, send=send, target=target)
            if res["action"] != "none":
                out.append(res)
    # Checks that only appear on failure clear when absent.
    proven = {"identity_evidence", "evolve_fallback_qrun", "evolve_degraded", "signal_fresh", "signal_data_version", "calendar",
              "data_lagging", "snapshot", "weekly_replay"}
    observed = {c["name"]: c["ok"] for c in report["checks"]}
    for name in sorted(proven):
        stage = f"freshness.{name}"
        evidence = {
            "identity_evidence": False,
            "evolve_fallback_qrun": observed.get("daily_run"),
            "evolve_degraded": observed.get("daily_run"),
            "signal_fresh": observed.get("signal_matches_data"),
            "signal_data_version": bool(report.get("release_id") and report.get("data_version")),
            "calendar": True,
            "data_lagging": observed.get("data_fresh"),
            "snapshot": True,
            "weekly_replay": True,
        }[name]
        if stage not in seen and exp.get("target") and evidence:
            res = alerts.resolve(state_dir, stage, send=send, target=target)
            if res["action"] != "none":
                out.append(res)
    return out
