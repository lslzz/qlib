"""Read-only operational view of the pipeline for the status panel."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from app.services.production import ops_state, version_identity as vi
from app.services.production.research_store import root

JOB_FIELDS = ("run_id", "task", "lane", "status", "started_at", "finished_at", "stage", "stage_at", "exit_code",
              "reason", "target", "release_id", "failed_stages")
STAGE_FIELDS = ("stage", "run_id", "status", "ok", "started_at", "finished_at", "exit_code", "timed_out",
                "memory_limit", "memory_peak", "cgroup_events", "daemon_reason", "reason", "scope", "timeout_sec",
                "decision", "components")


def _pick(rec: dict[str, Any] | None, fields: tuple[str, ...]) -> dict[str, Any] | None:
    return {k: rec.get(k) for k in fields if k in rec} if rec else None


def _elapsed(start: str | None, now: datetime) -> int | None:
    try:
        return max(0, int((now - datetime.strptime(str(start), "%Y-%m-%d %H:%M:%S")).total_seconds()))
    except ValueError:
        return None


def lock_owner(path: Path) -> int | None:
    import os

    try:
        st = path.stat()
        lines = Path("/proc/locks").read_text().splitlines()
    except OSError:
        return None
    want = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
    for ln in lines:
        parts = ln.split()
        if "->" not in parts and len(parts) > 5 and parts[5] == want:
            return int(parts[4])
    return None


def lane_status(lock: Path, job: dict[str, Any] | None, now: datetime) -> dict[str, Any]:
    held = ops_state.lock_held(lock)
    out: dict[str, Any] = {"held": held, "state": "idle", "job": None, "last": None}
    running = bool(job and job.get("status") == "running")
    if held:
        owner = lock_owner(lock)
        if running and ops_state.alive(job) and owner in (None, -1, job.get("pid")):
            out.update(state="running", job={**_pick(job, JOB_FIELDS), "elapsed_sec": _elapsed(job["started_at"], now)})
        else:
            out.update(state="unknown", holder="unidentified")
        return out
    if running:
        out["last"] = {**_pick(job, JOB_FIELDS), "status": "interrupted", "reason": "lock_released_without_result"}
    elif job:
        out["last"] = _pick(job, JOB_FIELDS)
    return out


def scopes() -> list[dict[str, Any]]:
    """Live cgroup scopes of stage jobs and legacy ``run-p*`` scopes."""
    import os

    base = Path(f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service")
    found: list[dict[str, Any]] = []
    try:
        candidates = list(base.glob("*/*.scope")) + list(base.glob("*.scope"))
    except OSError:
        return found
    for d in candidates:
        if not d.name.startswith(("qlib-stage-", "run-p", "run-r", "run-u")):
            continue
        row: dict[str, Any] = {"name": d.name}
        for k in ("current", "peak", "max"):
            try:
                v = (d / f"memory.{k}").read_text().strip()
                row[f"memory_{k}"] = int(v) if v.isdigit() else None
            except OSError:
                row[f"memory_{k}"] = None
        found.append(row)
    return sorted(found, key=lambda r: r["name"])


def _stage(rec: dict[str, Any], now: datetime) -> dict[str, Any]:
    row = _pick(rec, STAGE_FIELDS) or {}
    if rec.get("status") == "running":
        if ops_state.alive(rec):
            row["elapsed_sec"] = _elapsed(rec.get("started_at"), now)
        else:
            row.update(status="interrupted", ok=False, reason="supervisor_gone")
    return row


def _safe(fn, *args) -> dict[str, Any]:
    from app.services.production.alerts import scrub

    try:
        return fn(*args)
    except Exception as e:
        return {"state": "unknown", "error": scrub(f"{type(e).__name__}: {e}", 160)}


def _chain(cfg, upd, release, daily, late, fresh, now) -> dict[str, Any]:
    from app.services.production.admission import target_session

    tgt = target_session(cfg, now)
    upd, fresh = upd or {}, fresh or {}
    daily = daily if isinstance(daily, dict) else None
    chain = (daily or {}).get("chain") or {}
    receipt = vi.receipt_of(daily)
    data_day = upd.get("calendar_end") or fresh.get("calendar_end")
    data_ver, source, seen_at = vi.clean(upd.get("data_version")), "update_status", upd.get("updated_at")
    if data_ver is None:
        # A digest observed for another session says nothing about this one.
        same_day = bool(data_day) and fresh.get("calendar_end") == data_day
        data_ver = vi.clean(fresh.get("data_version")) if same_day else None
        source, seen_at = ("freshness", fresh.get("checked_at")) if data_ver else (None, None)
    asof = release.get("asof")
    sample = None
    if source == "freshness":
        sample = {"at": seen_at, "stale": vi.sample_stale(seen_at, now, upd.get("updated_at"),
                                                          release.get("published_at"))}
    today = now.strftime("%Y-%m-%d")
    issues = []
    if not tgt.get("target"):
        issues.append("unknown_calendar")
    if not data_day:
        issues.append("data_missing")
    elif data_day > today:
        issues.append("future_data")
    if asof and asof > today:
        issues.append("future_asof")
    identity = vi.classify(data_version=data_ver, data_day=data_day, signal_version=release.get("data_version"),
                           signal_day=asof, release_id=release.get("release_id"),
                           artifact_at=release.get("published_at"), daily=daily, target_day=tgt.get("target"),
                           now=now, sample=sample, **vi.context(cfg, release.get("release_id")))
    # Gaps the chain already names, or that only follow from an empty store, are not repeated.
    implied = {"target_unknown", "data_day_missing"}
    if not release.get("release_id"):
        implied |= {"release_missing", "signal_day_missing", "artifact_time_missing", "effective_time_missing",
                    "job_report_missing"}
    issues.extend(i for i in identity["issues"] if i not in implied
                  and (i != "data_version_missing" or (data_day and release.get("release_id"))))
    if late and daily and str(late.get("at") or "") < str(daily.get("at") or ""):
        late = None
    if late:
        issues.append("late_run_superseded")
    return {"expected": tgt.get("target"), "calendar_source": tgt.get("calendar_source"), "data_asof": data_day,
            "data_version": data_ver, "signal_asof": asof, "signal_data_version": release.get("data_version"),
            "release_id": release.get("release_id"), "batch_target": chain.get("target_session"),
            "lag_sessions": chain.get("lag_sessions"), "identity": identity,
            "data_version_source": source, "data_version_seen_at": seen_at,
            "receipt": _pick(receipt, ("release_id", "job_run_id", "published_at", "data_version", "asof")),
            "late": _pick(late, ("job_run_id", "release_id", "publication", "at")), "issues": issues}


def _outlook(core, daily, daily_state, release, chain) -> dict[str, Any]:
    """This run's outcome, the release still readable, and whether its identity is proven."""
    last = core.get("last") or {}
    daily = daily if isinstance(daily, dict) else {}
    newer = bool(last) and last.get("run_id") != daily.get("job_run_id") and (
        not daily or str(last.get("started_at") or "") > str(daily.get("at") or daily.get("started_at") or ""))
    if core["state"] == "running":
        job = "running"
    elif core["state"] == "unknown":
        job = "unknown"
    elif last and (newer or last.get("run_id") == daily.get("job_run_id")) and last.get("status") not in (
            "ok", "degraded"):
        job = "failed"
    elif not daily:
        job = "unknown"
    else:
        job = "ok" if daily.get("core_ok") else "failed"
    ident = chain.get("identity") or {}
    rid = release.get("release_id")
    version = ("verified" if ident.get("verified") else "revised" if ident.get("version") == "same_day_revision"
               else "unverified")
    extra = [] if job == "ok" else [{"failed": "job_failed", "running": "job_running"}.get(job, "job_unknown")]
    if job == "unknown" and not daily:
        extra = []
    if release.get("ok") is False and rid:
        extra.append("release_unreadable")
    dims = ident.get("dimensions")
    usage = vi.usage_of(dims, readable=bool(rid), extra=extra) if dims else \
        {"display": bool(rid), "current": False, "formal": False, "blocked_by": ["identity_unavailable"]}
    return {"job": job, "daily_state": daily_state, "ready": usage["formal"], "usage": usage,
            "release": {"readable": bool(rid), "release_id": rid, "asof": release.get("asof"),
                        "published_at": release.get("published_at"),
                        "from_this_job": bool(rid) and job == "ok" and daily.get("release_id") == rid},
            "version": version}


def _champion(cfg) -> dict[str, Any]:
    from app.services.production import publication as pub

    rel = pub.open_current(cfg)
    if rel is None:
        meta = ops_state.read(Path(cfg["paths"]["signal_dir"]) / "pred_latest.meta.json") or {}
        return {"state": "legacy_unverified" if meta else "none", "asof": meta.get("asof"),
                "weights": meta.get("ensemble_weights"), "fitted_state": (meta.get("fitted_state") or {}).get("mode")}
    day = rel.meta.get("asof")
    owner_id = rel.ledger().get(day)
    owner = None
    if owner_id:
        try:
            owner = rel if owner_id == rel.release_id else pub.open_release(cfg, owner_id)
        except pub.PublishError:
            owner = None
    man = owner.manifest if owner else {}
    status = ("owner_missing" if not owner_id else "owner_unknown" if owner is None
              else "legacy_unverified" if man.get("legacy_replay") else "genesis_unverified" if not man.get("parent")
              else "backfilled" if day != (man.get("official") or {}).get("last_new") else "official")
    return {"state": status, "release_id": rel.release_id, "asof": day, "scores_release_id": owner_id,
            "bundle": pub.release_bundle(rel.meta), "model_version": rel.meta.get("model_version"),
            "weights": rel.meta.get("ensemble_weights"),
            "fitted_state": (rel.meta.get("fitted_state") or {}).get("mode")}


def _terms(t: dict[str, Any] | None) -> dict[str, Any] | None:
    if not t:
        return None
    promo = t.get("promotion") or {}
    return {"protocol": t.get("protocol"), "digest": t.get("digest"), "ready": t.get("ready"),
            "missing": [{"key": k, **((t.get("spec") or {}).get(k) or {})} for k in t.get("missing") or []],
            "errors": t.get("errors") or [],
            "values": {k: {"value": promo.get(k), **v} for k, v in (t.get("spec") or {}).items()},
            "rules": (t.get("rules") or {}).get("rules") or {}}


def _candidate(cfg) -> dict[str, Any]:
    from app.services.production import candidates as cd
    from app.services.production.alerts import scrub

    listing = cd.list_candidates(cfg, n=5)
    live = listing["active"]
    out: dict[str, Any] = {"state": live["status"] if live else "no_active", "configured": _terms(listing["terms"]),
                           "recent": [{**x, "reason": scrub(x["reason"], 160) if x.get("reason") else None}
                                      for x in listing["recent"]], "active": None}
    if live:
        c = cd.open_candidate(cfg, live["candidate_id"])
        acc = ops_state.read(c["path"] / "acceptance.json") or {}
        crit = {x["name"]: x for x in acc.get("criteria") or []}
        win = live.get("window") or {}
        promo = (live.get("terms") or {}).get("promotion") or {}
        weeks = (crit.get("frozen_exposure.weeks") or {}).get("value")
        out["active"] = {
            **_pick(live, ("candidate_id", "source", "status", "model_version", "frozen_at", "forward_days",
                           "mature_forward_days", "elapsed_weeks", "next_maturity", "missing_dates", "retries",
                           "next_step", "remaining", "scope_id")),
            "reason": scrub(live.get("reason") or "", 160), "frozen_terms": _terms(live.get("terms")),
            "required_forward_days": promo.get("min_forward_days"), "required_weeks": promo.get("min_weeks"),
            "valid_days": (crit.get("forward_valid_days") or {}).get("value"), "complete_weeks": weeks,
            "earliest_maturity": win.get("mature_on"), "deadline": win.get("deadline"),
            "window": [win.get("start"), win.get("end")] if win else None,
            "legacy_hold": bool(live.get("legacy_hold")),
            "acceptance": {"verdict": acc.get("verdict"), "asof": acc.get("asof"), "version": acc.get("version"),
                           "supersedes": acc.get("supersedes"),
                           "checked_through": acc.get("checked_through")} if acc else None}
    return out


def _weekly(cfg, release) -> dict[str, Any]:
    from app.services.production import research
    from app.services.production.research_store import candidates_for, locate
    from app.services.production.weekly_replay import PROTOCOL

    plan = research.weekly_plan(cfg)
    found = candidates_for(cfg, "state_dir", "last_weekly_replay.json")
    rec = research.latest_weekly(cfg)
    port = ops_state.read(locate(cfg, "state_dir", "last_portfolio.json")) or {}
    parts = research.components(port) if isinstance(port, dict) else {}
    out: dict[str, Any] = {"schedule": "not_scheduled" if plan == "off" else plan, "expected_protocol": PROTOCOL,
                           "portfolio": parts, "portfolio_run_id": port.get("research_run_id") or port.get("run_id")
                           if isinstance(port, dict) else None, "report": None}
    if rec is None:
        state = "unreadable" if found else "not_scheduled" if plan == "off" else "missing"
        return {**out, "state": "conflict" if plan == "conflict" else state}
    sig = rec.get("signal") if isinstance(rec.get("signal"), dict) else {}
    dyn = (rec.get("runs") or {}).get("dynamic") or {}
    ident = rec.get("identity") or {}
    out["report"] = {
        "protocol": rec.get("protocol"), "run_id": rec.get("run_id"), "finished_at": rec.get("finished_at"),
        "release_id": rec.get("release_id"), "data_version": rec.get("data_version"),
        "scope_id": ident.get("scope_id"), "pool": (rec.get("scope") or {}).get("pool"),
        "evidence_mode": rec.get("evidence_mode"), "execution": (rec.get("execution_model") or {}).get("kind"),
        "start": dyn.get("start"), "end": dyn.get("end"), "n_rebalances": dyn.get("n_rebalances"),
        "n_weeks": dyn.get("n_weeks"), "forward_dates": sig.get("forward_dates"),
        "replay_dates": sig.get("replay_dates"), "signal_kind": sig.get("kind"),
        "blocked_reason": rec.get("blocked_reason")}
    if plan == "conflict":
        state = "conflict"
    elif rec.get("protocol") != PROTOCOL:
        state = "outdated_protocol"
    elif not rec.get("ok"):
        state = str(rec.get("status") or "failed")
    elif not rec.get("release_id") or rec.get("release_id") != release.get("release_id"):
        state = "other_release"
    else:
        state = "ok"
    return {**out, "state": state}


def _snapshot(cfg, release) -> dict[str, Any]:
    from app.services.production import snapshot_export

    st = snapshot_export.status(cfg)
    state = ("missing" if st.get("reason") == "no_snapshot" else "unreadable" if st.get("reason")
             else "ok" if st.get("release_id") == release.get("release_id") else "lagging")
    return {"state": state, **_pick(st, ("snapshot_id", "release_id", "asof", "model_version",
                                         "export_seq", "export_epoch", "created_at", "missing_optional",
                                         "omitted_optional"))}


def _prewarm(pw: dict[str, Any] | None, release, now) -> dict[str, Any] | None:
    from app.services.board_cache import DEFAULT_TTL

    if not pw:
        return None
    pages = [_pick(p, ("page", "ok", "reason", "seconds", "release_id", "scores_release_id", "asof", "computed_at"))
             for p in pw.get("pages") or []]
    versions = {p.get("release_id") for p in pages if p.get("release_id")}
    owners = {p.get("scores_release_id") for p in pages if p.get("scores_release_id")}
    age = _elapsed(pw.get("finished_at"), now)
    return {**_pick(pw, ("ok", "release_id", "finished_at", "business_unchanged", "failures")), "pages": pages,
            "age_sec": age, "expired": age is None or age > DEFAULT_TTL,
            "mixed_versions": len(versions) > 1 or len(owners) > 1,
            "current": bool(pw.get("release_id")) and pw.get("release_id") == release.get("release_id")}


def _intraday(cfg) -> dict[str, Any]:
    from app.services.production import intraday_quotes

    return intraday_quotes.status(cfg)


def pipeline_status(cfg: dict[str, Any], *, now: datetime | None = None, live_scopes=scopes) -> dict[str, Any]:
    from app.services.production import publication as pub
    from app.services.production.alerts import active_alerts, scrub

    now = now or datetime.now()
    paths = cfg["paths"]
    state = Path(paths["state_dir"])
    d = ops_state.peek_dir(cfg)
    core = lane_status(state / ops_state.CORE_LOCK, ops_state.read(d / "job_core.json"), now)
    research = lane_status(root(cfg) / ops_state.RESEARCH_LOCK, ops_state.read(d / "job_research.json"), now)

    root_q = Path(paths.get("qlib_root") or ".")
    upd = ops_state.read(root_q / ".qlib" / "update_state" / "data_update_status.json")
    try:
        release = pub.publication_status(cfg, verify=False)
    except Exception as e:
        release = {"ok": False, "release_id": None, "reason": scrub(e)}
    daily = ops_state.read(d / "results" / "daily.json")
    daily_state = "unknown"
    if daily:
        current = daily.get("release_id") and daily.get("release_id") == release.get("release_id")
        daily_state = ("ok" if current and daily.get("core_ok") and not daily.get("failures")
                       else "degraded" if current and daily.get("core_ok")
                       else "superseded" if daily.get("core_ok") else "failed")
        if daily.get("publication") == "previous_batch":
            daily_state = "previous_batch"
        elif daily.get("publication") == "unknown":
            daily_state = "unknown"
        if core["state"] == "running" and daily.get("job_run_id") != core["job"]["run_id"]:
            daily_state = "previous_batch"
    stages_dir = d / "stages"
    stages = [_stage(r, now) for p in sorted(stages_dir.glob("*.json")) if (r := ops_state.read(p))] \
        if stages_dir.is_dir() else []
    fail = ops_state.read(d / "last_failure.json")
    failure = None
    if fail:
        failure = {"stage": fail.get("stage") or fail.get("task") or "unknown",
                   "reason": scrub(fail.get("reason") or "unknown"), "status": fail.get("status") or "unknown",
                   "at": fail.get("finished_at"), "run_id": fail.get("run_id"), "exit_code": fail.get("exit_code"),
                   "cgroup_events": fail.get("cgroup_events"), "daemon_reason": fail.get("daemon_reason"),
                   "memory_peak": fail.get("memory_peak")}
    fresh = ops_state.read(state / "freshness_check.json")
    chain = _safe(_chain, cfg, upd, release, daily, ops_state.read(d / "results" / "daily.late.json"), fresh, now)
    return {
        "generated_at": now.strftime("%Y-%m-%d %H:%M:%S"),
        "core": core,
        "research": research,
        "research_queue": ops_state.read(d / "research_queue.json") or {},
        "scopes": live_scopes(),
        "data": _pick(upd, ("status", "calendar_end", "tag", "reason", "updated_at", "data_version")),
        "chain": chain,
        "outlook": _outlook(core, daily, daily_state, release, chain),
        "champion": _safe(_champion, cfg),
        "candidate": _safe(_candidate, cfg),
        "weekly": _safe(_weekly, cfg, release),
        "intraday": _safe(_intraday, cfg),
        "snapshot": _safe(_snapshot, cfg, release),
        "publication": _pick(release, ("ok", "release_id", "asof", "published_at", "effective_from", "data_version",
                                       "model_version", "reason")),
        "daily": {"state": daily_state, **(_pick(daily, ("job_run_id", "target", "release_id", "started_at",
                                                          "finished_at", "failures", "publication")) or {})},
        "stages": stages,
        "prewarm": _prewarm(ops_state.read(d / "prewarm.json"), release, now),
        "last_failure": failure,
        "freshness": ({"status": fresh.get("status"), "checked_at": fresh.get("checked_at"),
                       "stale": vi.sample_stale(fresh.get("checked_at"), now, release.get("published_at"),
                                                (daily or {}).get("at") if isinstance(daily, dict) else None),
                       "expected": fresh.get("expected"), "data_lag_sessions": fresh.get("data_lag_sessions"),
                       "problems": [{**c, "detail": scrub(c.get("detail"))}
                                    for c in fresh.get("checks") or [] if not c.get("ok")]} if fresh else None),
        "alerts": [_pick(a, ("stage", "reason", "target", "delivery", "first_seen", "count", "detail"))
                   for a in active_alerts(state)],
    }
