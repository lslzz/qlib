"""One reading of data versions and batch receipts for the status panel and the freshness check."""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from typing import Any

_DIGEST = re.compile(r"dv1-[0-9a-f]{32}")
_LEGACY = re.compile(r"\d{4}-\d{2}-\d{2}(@.*)?")

VERSION_ISSUE = {"same_day_revision": "same_day_revision", "differs": "data_version_differs",
                 "incomparable": "data_version_incomparable", "missing": "data_version_missing"}
BATCH_ISSUE = {"receipt_missing": "receipt_missing", "unverified": "batch_unverified",
               "other_run": "receipt_of_other_run"}


def clean(v: Any) -> str | None:
    return v if isinstance(v, str) and v.strip() and v != "-" else None


def protocol(v: Any) -> str | None:
    v = clean(v)
    if v is None:
        return None
    return "dv1" if _DIGEST.fullmatch(v) else "legacy_date" if _LEGACY.fullmatch(v) else "unknown"


def classify_version(data_v: Any, signal_v: Any, data_day: Any, signal_day: Any) -> str:
    """Only two content digests of the same protocol can agree or prove a revision."""
    a, b = protocol(data_v), protocol(signal_v)
    if a is None or b is None:
        return "missing"
    if a != "dv1" or b != "dv1":
        return "incomparable"
    if data_v == signal_v:
        return "consistent"
    return "same_day_revision" if data_day and data_day == signal_day else "differs"


def receipt_of(daily: Any) -> dict[str, Any] | None:
    r = daily.get("receipt") if isinstance(daily, dict) else None
    return r if isinstance(r, dict) and r else None


def classify_batch(daily: Any) -> str:
    """Only two non-empty job ids can prove a receipt belongs to another run."""
    if not isinstance(daily, dict) or not daily:
        return "no_batch"
    receipt = receipt_of(daily)
    if receipt is None:
        return "receipt_missing"
    mine, theirs = clean(daily.get("job_run_id")), clean(receipt.get("job_run_id"))
    if mine is None or theirs is None:
        return "unverified"
    return "consistent" if mine == theirs else "other_run"


DIMENSIONS = ("version", "session", "target", "receipt", "batch", "job", "artifact_time", "effective_time")
# Dimensions that prove what is served; the others say whether it serves this use.
IDENTITY = ("version", "session", "receipt", "batch", "artifact_time")
LEVELS = {
    "same_day_revision": "fail", "data_version_differs": "fail", "data_version_incomparable": "warn",
    "data_version_missing": "warn", "data_version_sample_stale": "warn",
    "receipt_missing": "warn", "batch_unverified": "warn", "receipt_of_other_run": "warn",
    "signal_day_mismatch": "fail", "signal_day_missing": "warn", "data_day_missing": "warn",
    "signal_day_future": "fail",
    "target_unknown": "warn", "target_not_reached": "warn", "target_exceeded": "fail",
    "target_pending_schedule": "info",
    "release_missing": "warn", "receipt_release_mismatch": "fail", "receipt_asof_conflict": "fail",
    "receipt_data_conflict": "fail", "receipt_time_conflict": "fail", "receipt_incomplete": "warn",
    "job_report_missing": "warn", "job_failed": "fail", "job_outcome_unknown": "warn",
    "job_release_mismatch": "fail", "job_running": "info", "job_unknown": "warn",
    "artifact_time_missing": "warn", "artifact_time_invalid": "warn", "artifact_time_future": "fail",
    "artifact_before_session": "fail", "generated_time_conflict": "fail",
    "effective_time_missing": "warn", "effective_time_invalid": "warn", "effective_time_conflict": "fail",
    "release_unreadable": "fail",
}
NOTES = ("market_closed", "before_close", "no_change", "same_day_rerun", "effective_next_session")
_RANK = {"ok": 0, "info": 1, "warn": 2, "fail": 3}
SAMPLE_MAX_AGE = timedelta(hours=24)


def worst(levels) -> str:
    return max(levels, key=_RANK.__getitem__, default="ok")


def parse_time(v: Any) -> datetime | None:
    if not clean(v) or len(v) < 16:
        return None
    try:
        t = datetime.fromisoformat(v)
    except ValueError:
        return None
    return t if t.tzinfo is None else None


def _day(v: Any) -> str | None:
    try:
        return date.fromisoformat(v).isoformat() if clean(v) and len(v) == 10 else None
    except ValueError:
        return None


def _dim(status: str, source: str, reasons=(), **kw) -> dict[str, Any]:
    rs = sorted(dict.fromkeys(r for r in reasons if r), key=lambda r: -_RANK[LEVELS[r]])
    return {"status": status, "level": worst(LEVELS[r] for r in rs), "reason": rs[0] if rs else None,
            "reasons": rs, "source": source, **kw}


def sample_stale(sampled_at: Any, now: datetime, *newer: Any) -> bool:
    """A stored observation proves nothing once it is old or was overtaken."""
    t = parse_time(sampled_at)
    if t is None or t > now or now - t > SAMPLE_MAX_AGE:
        return True
    return any((n := parse_time(x)) is not None and n > t for x in newer)


def _target(sig: str | None, tgt: str | None, now: datetime, calendar, grace: str) -> dict[str, Any]:
    today = now.strftime("%Y-%m-%d")
    due = tgt
    if tgt and calendar and tgt == today and now.strftime("%H%M") < grace:
        due = next((d for d in reversed(calendar) if d < tgt), None)
    kw = {"target_day": tgt, "due_day": due, "signal_day": sig}
    src = "exchange_calendar+schedule"
    if not tgt:
        return _dim("unknown", src, ["target_unknown"], **kw)
    if not sig:
        return _dim("unknown", src, ["signal_day_missing"], **kw)
    if sig > tgt:
        return _dim("ahead", src, ["target_exceeded"], **kw)
    if sig == tgt:
        return _dim("reached", src, **kw)
    lag = sum(sig < d <= tgt for d in calendar) if calendar else None
    if due and sig >= due:
        return _dim("pending_schedule", src, ["target_pending_schedule"], lag_sessions=lag, **kw)
    return _dim("not_reached", src, ["target_not_reached"], lag_sessions=lag, **kw)


def usage_of(dims: dict[str, Any], *, readable: bool, extra=()) -> dict[str, Any]:
    blocked = list(dict.fromkeys([*(r for d in dims.values() for r in d["reasons"]), *extra]))
    if not readable and "release_missing" not in blocked:
        blocked.append("release_unreadable")
    # Before the nightly run is due, yesterday's proven release is still the current one.
    hard = [r for r in blocked if r != "target_pending_schedule"]
    return {"display": readable, "current": not hard, "formal": not blocked, "blocked_by": blocked}


def classify(*, data_version: Any, data_day: Any, signal_version: Any, signal_day: Any, release_id: Any,
             artifact_at: Any, daily: Any, target_day: Any, now: datetime, calendar=None,
             grace: str = "2130", effective_from: Any = None, generated_at: Any = None,
             rerun: bool = False, unchanged: bool = False, readable: bool | None = None,
             sample: dict[str, Any] | None = None) -> dict[str, Any]:
    """``verified`` covers identity only; ``ready`` is what overall use depends on."""
    version = classify_version(data_version, signal_version, data_day, signal_day)
    batch = classify_batch(daily)
    receipt = receipt_of(daily) or {}
    job = daily if isinstance(daily, dict) else {}
    dday, sig, tgt = _day(data_day), _day(signal_day), _day(target_day)
    rid = clean(release_id)
    today = now.strftime("%Y-%m-%d")
    dims: dict[str, Any] = {}

    stale = bool(sample and sample.get("stale"))
    vkw = {"sampled_at": sample.get("at")} if sample else {}
    dims["version"] = _dim("stale_sample" if stale else version, "freshness" if sample else "provider+release",
                           ["data_version_sample_stale" if stale else VERSION_ISSUE.get(version)], **vkw)

    why = [r for r, hit in (("data_day_missing", not dday), ("signal_day_missing", not sig),
                            ("signal_day_mismatch", dday and sig and dday != sig),
                            ("signal_day_future", sig and sig > today)) if hit]
    dims["session"] = _dim("consistent" if not why else "mismatch" if dday and sig else "missing",
                           "provider+release", why, data_day=dday, signal_day=sig)
    dims["target"] = _target(sig, tgt, now, calendar, grace)

    at = parse_time(artifact_at)
    why = []
    if not rid:
        why.append("release_missing")
    if receipt and rid:
        if receipt.get("release_id") != rid:
            why.append("receipt_release_mismatch")
        else:
            r_day, r_ver, r_at = _day(receipt.get("asof")), clean(receipt.get("data_version")), \
                parse_time(receipt.get("published_at"))
            if r_day and sig and r_day != sig:
                why.append("receipt_asof_conflict")
            if r_ver and clean(signal_version) and r_ver != signal_version:
                why.append("receipt_data_conflict")
            if r_at and at and r_at != at:
                why.append("receipt_time_conflict")
            if not r_day or not r_at or (not r_ver and clean(signal_version)):
                why.append("receipt_incomplete")
    dims["receipt"] = _dim("absent" if not receipt and not why else "consistent" if not why else
                           "incomplete" if why == ["receipt_incomplete"] else
                           "missing" if why == ["release_missing"] else "conflict",
                           "daily.receipt+release", why, release_id=receipt.get("release_id"))
    dims["batch"] = _dim(batch, "daily+receipt", [BATCH_ISSUE.get(batch)])

    if not job:
        dims["job"] = _dim("missing", "daily", ["job_report_missing"])
    elif job.get("core_ok") is True:
        other = bool(rid) and job.get("release_id") != rid
        dims["job"] = _dim("ok", "daily", ["job_release_mismatch"] if other else [])
    elif job.get("core_ok") is False:
        dims["job"] = _dim("failed", "daily", ["job_failed"])
    else:
        dims["job"] = _dim("unknown", "daily", ["job_outcome_unknown"])

    why = []
    if artifact_at in (None, ""):
        why.append("artifact_time_missing")
    elif at is None:
        why.append("artifact_time_invalid")
    elif at > now:
        why.append("artifact_time_future")
    elif sig and at.strftime("%Y-%m-%d") < sig:
        why.append("artifact_before_session")
    elif generated_at is not None and ((g := parse_time(generated_at)) is None or g > at):
        why.append("generated_time_conflict")
    dims["artifact_time"] = _dim("known" if not why else "unproven", "release.published_at", why,
                                 at=artifact_at, generated_at=generated_at)

    notes = []
    if calendar:
        if today not in calendar:
            notes.append("market_closed")
        elif tgt and tgt < today:
            notes.append("before_close")
    eff = parse_time(effective_from)
    why = []
    if effective_from in (None, ""):
        why.append("effective_time_missing")
    elif eff is None:
        why.append("effective_time_invalid")
    elif (at and eff <= at) or (sig and eff.strftime("%Y-%m-%d") <= sig):
        why.append("effective_time_conflict")
    elif eff > now:
        notes.append("effective_next_session")
    dims["effective_time"] = _dim("unproven" if why else "scheduled" if eff > now else "effective",
                                  "release.effective_from", why, at=effective_from)
    if unchanged:
        notes.append("no_change")
    if rerun:
        notes.append("same_day_rerun")

    verified = not any(dims[k]["reasons"] for k in IDENTITY) and version == "consistent" \
        and batch == "consistent" and bool(rid)
    usage = usage_of(dims, readable=bool(rid) if readable is None else readable)
    issues = list(dict.fromkeys(r for d in dims.values() for r in d["reasons"]))
    return {"version": version, "batch": batch, "issues": issues, "verified": verified,
            "verified_scope": "identity", "ready": usage["formal"], "usage": usage,
            "level": worst(d["level"] for d in dims.values()), "dimensions": dims, "notes": notes,
            "data_protocol": protocol(data_version), "signal_protocol": protocol(signal_version),
            "checked_at": now.strftime("%Y-%m-%d %H:%M:%S"), "target_day": target_day,
            "artifact_at": artifact_at}


def context(cfg: dict[str, Any], release_id: str | None, grace: str | None = None) -> dict[str, Any]:
    """Schedule and release facts both consumers read the same way."""
    from app.services.production import publication as pub
    from app.services.production.time_contract import exchange_calendar

    conf = (cfg.get("ops") or {}).get("freshness") or {}
    out: dict[str, Any] = {"calendar": list(exchange_calendar(cfg)[0]),
                           "grace": grace or str(conf.get("daily_grace") or "2130")}
    if not release_id:
        return out
    try:
        rel = pub.open_release(cfg, release_id)
    except Exception:
        return {**out, "effective_from": None}
    off = rel.meta.get("official") or {}
    rerun = False
    parent = rel.manifest.get("parent")
    if parent and off.get("new_dates") == 0:
        try:
            rerun = pub.open_release(cfg, parent).meta.get("asof") == rel.meta.get("asof")
        except Exception:
            rerun = False
    return {**out, "effective_from": rel.meta.get("effective_from"), "generated_at": rel.meta.get("generated_at"),
            "rerun": rerun, "unchanged": rerun and not off.get("conflicting_dates")}


def promotion_problem(provider_version: Any, live: dict[str, Any]) -> str | None:
    """Formal promotion needs comparable content digests on both sides."""
    kind = classify_version(provider_version, live.get("data_version"), None, live.get("asof"))
    return VERSION_ISSUE[kind] if kind in ("missing", "incomparable") else None
