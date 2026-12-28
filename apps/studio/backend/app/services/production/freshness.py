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
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from app.services.production.data_audit import audit_provider, read_calendar

BAD_UPDATE_STATUS = {"stale", "rejected"}
FALLBACK_MARKERS = {
    "evolve_fallback_qrun": "WARN: production_pipeline failed; fallback qrun",
    "evolve_degraded": "WARN: evolve-daily failed",
}
_LOG_RE = re.compile(r"daily_cn_data_update_(\d{8})_(\d{6})\.log$")


def trading_days(provider: Path, upto: date) -> list[str]:
    """Trading days <= ``upto``; future calendar if shipped, else provider calendar + weekdays."""
    fut = provider / "calendars" / "day_future.txt"
    if fut.is_file():
        days = [x.strip() for x in fut.read_text(encoding="utf-8").split() if x.strip()]
        if days and days[-1] >= upto.isoformat():
            return [d for d in days if d <= upto.isoformat()]
    days = read_calendar(provider) if (provider / "calendars" / "day.txt").is_file() else []
    d = date.fromisoformat(days[-1]) + timedelta(days=1) if days else upto - timedelta(days=30)
    while d <= upto:
        if d.weekday() < 5:
            days.append(d.isoformat())
        d += timedelta(days=1)
    return [x for x in days if x <= upto.isoformat()]


def _hhmm(now: datetime) -> str:
    return now.strftime("%H%M")


def expected_sessions(provider: Path, now: datetime, *, ready_hhmm: str = "1600") -> dict[str, str | None]:
    """``target``: latest closed session; ``floor``: one session earlier (normal release lag)."""
    days = trading_days(provider, now.date())
    if days and days[-1] == now.date().isoformat() and _hhmm(now) < ready_hhmm:
        days = days[:-1]
    return {
        "target": days[-1] if days else None,
        "floor": days[-2] if len(days) >= 2 else None,
    }


def daily_run_day(provider: Path, now: datetime, *, grace_hhmm: str) -> str | None:
    """The trading day whose 20:30 run should have finished by ``now``."""
    days = trading_days(provider, now.date())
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


def check_freshness(
    cfg: dict[str, Any],
    *,
    now: datetime | None = None,
    status_file: Path | None = None,
    log_dir: Path | None = None,
    audit_days: int = 3,
    daily_start_hhmm: str = "2030",
    daily_grace_hhmm: str = "2230",
    is_running=_daily_running,
) -> dict[str, Any]:
    now = now or datetime.now()
    paths = cfg["paths"]
    root = Path(paths.get("qlib_root") or "/data/ai/qlib")
    provider = Path(paths["provider_uri"])
    status_file = status_file or root / ".qlib" / "update_state" / "data_update_status.json"
    log_dir = log_dir or root / "apps" / "studio" / "logs"
    checks: list[dict[str, Any]] = []

    cal = read_calendar(provider) if (provider / "calendars" / "day.txt").is_file() else []
    cal_end = cal[-1] if cal else None
    exp = expected_sessions(provider, now)
    if not cal_end:
        checks.append(_check("data_fresh", False, f"provider calendar missing: {provider}"))
    elif exp["floor"] and cal_end < exp["floor"]:
        checks.append(_check("data_fresh", False, f"calendar_end={cal_end} < floor={exp['floor']} (target {exp['target']})"))
    else:
        lag = "" if cal_end >= (exp["target"] or "") else f" (one session behind target {exp['target']})"
        checks.append(_check("data_fresh", True, f"calendar_end={cal_end}{lag}"))

    if cal_end:
        rep = audit_provider(provider, days=audit_days, holdings=())
        flagged = rep.get("flagged_days") or []
        checks.append(_check(
            "data_contract",
            bool(rep.get("ok", True)) and not flagged,
            f"flagged_days={flagged}" if flagged else f"last {audit_days} sessions clean",
        ))

    from app.services.production.publication import current_signal_paths, publication_status

    try:
        meta_p = current_signal_paths(cfg)["meta"]
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    except Exception as e:
        meta_p, meta = None, {"_error": str(e)}
    try:
        pub = publication_status(cfg)
    except Exception as e:
        pub = {"ok": False, "release_id": None, "reason": str(e)}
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
    elif cal_end and str(asof) < cal_end:
        checks.append(_check(
            "signal_matches_data", False,
            f"signal asof={asof} behind data calendar_end={cal_end} (published_at={meta.get('published_at')})",
        ))
    else:
        checks.append(_check("signal_matches_data", True, f"asof={asof} published_at={meta.get('published_at')}"))
    if asof:
        mode = (meta.get("fitted_state") or {}).get("mode")
        checks.append(_check(
            "fitted_state", mode == "pinned",
            f"live models fitted_state={mode or 'unknown'}; next full train pins features/processors",
            severity="warn",
        ))

    run_day = daily_run_day(provider, now, grace_hhmm=daily_grace_hhmm)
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
            done = "==== done" in text
            if done:
                checks.append(_check("daily_run", True, f"{logs[-1].name} finished"))
            elif is_running():
                checks.append(_check("daily_run", False, f"{logs[-1].name} still running", severity="warn"))
            else:
                checks.append(_check("daily_run", False, f"{logs[-1].name} ended without done marker"))
            for name, marker in FALLBACK_MARKERS.items():
                if marker in text:
                    checks.append(_check(name, False, f"{logs[-1].name}: {marker}", severity="warn"))

    worst = "fail" if any(c["severity"] == "fail" for c in checks) else (
        "warn" if any(c["severity"] == "warn" for c in checks) else "ok"
    )
    return {
        "status": worst,
        "ok": worst == "ok",
        "checked_at": now.isoformat(timespec="seconds"),
        "expected": {**exp, "daily_run_day": run_day},
        "calendar_end": cal_end,
        "signal_asof": asof,
        "checks": checks,
    }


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
