"""Write-once capture of the 14:45 plan and 14:50 review quotes used by strict weekly evidence.

Layout under the store root::

    <day>/<stage>.json            quotes keyed by instrument
    <day>/<stage>.manifest.json   commit record: digest, window, universe, industry snapshot
    industry/<sha256>.json        industry map as it stood when the stage was captured
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

from app.services.production import ops_state
from app.services.production.backtest_contract import BacktestBlocked

PROTOCOL = "intraday_quotes_v1"
SOURCE = "sina_quote"
TZ = "Asia/Shanghai"
STAGES = ("plan", "review")
LOOKBACK_SESSIONS = 500
CHUNK = 40
ROUNDS = 3
MIN_RESPONSE = 0.95


def clock() -> datetime:
    return datetime.now(ZoneInfo(TZ)).replace(tzinfo=None, microsecond=0)


def _s(t: datetime) -> str:
    return t.strftime("%Y-%m-%d %H:%M:%S")


def _conf(cfg: dict[str, Any]) -> dict[str, Any]:
    return ((cfg.get("capabilities") or {}).get("portfolio") or {}).get("weekly_replay") or {}


def store_root(cfg: dict[str, Any]) -> Path:
    return Path(_conf(cfg).get("intraday_quotes_dir") or Path(cfg["paths"]["state_dir"]) / "intraday_quotes")


def window(day: str, stage: str) -> tuple[datetime, datetime]:
    """Plan quotes come from the minutes before 14:45; review quotes from between 14:45 and 14:50."""
    from app.services.production import weekly_replay as wr

    plan = datetime.strptime(f"{day} {wr.PLAN_TIME}", "%Y-%m-%d %H:%M:%S")
    review = datetime.strptime(f"{day} {wr.REVIEW_TIME}", "%Y-%m-%d %H:%M:%S")
    if stage == "plan":
        return plan - timedelta(minutes=wr.QUOTE_MAX_AGE_MIN), plan
    if stage == "review":
        return plan, review
    raise ValueError(f"unknown stage {stage!r}")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _bytes(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _put(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def manifest(root: Path, day: str, stage: str) -> dict[str, Any] | None:
    m = ops_state.read(root / day / f"{stage}.manifest.json")
    return m if isinstance(m, dict) else None


def seal_stage(root: Path, day: str, stage: str, quotes: dict[str, dict[str, Any]], industry: dict[str, Any],
               meta: dict[str, Any]) -> dict[str, Any]:
    """Commit one stage; the manifest is written last and an existing stage is never replaced."""
    d = root / day
    d.mkdir(parents=True, exist_ok=True)
    with (d / ".lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        prior = manifest(root, day, stage)
        if prior is not None:
            return {**prior, "duplicate": True}
        ind = _bytes(industry)
        ind_sha = _sha(ind)
        ipath = root / "industry" / f"{ind_sha}.json"
        if not ipath.is_file():
            _put(ipath, ind)
        body = _bytes(quotes)
        _put(d / f"{stage}.json", body)
        lo, hi = window(day, stage)
        rec = {**meta, "protocol": PROTOCOL, "session": day, "stage": stage, "timezone": TZ,
               "window": [_s(lo), _s(hi)], "n_quotes": len(quotes), "sha256": _sha(body), "industry_sha256": ind_sha}
        _put(d / f"{stage}.manifest.json", _bytes(rec))
        return rec


def load_stage(root: Path, day: str, stage: str) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    f = root / day / f"{stage}.json"
    where = {"date": day, "stage": stage}
    if not f.is_file():
        raise BacktestBlocked("quote_file_missing", where)
    m = manifest(root, day, stage)
    if m is None or m.get("protocol") != PROTOCOL:
        raise BacktestBlocked("quote_unsealed", where)
    if m.get("session") != day or m.get("stage") != stage:
        raise BacktestBlocked("quote_manifest_mismatch", where)
    data = f.read_bytes()
    if _sha(data) != m.get("sha256"):
        raise BacktestBlocked("quote_digest_mismatch", where)
    return json.loads(data), m


def load_industry(root: Path, day: str) -> dict[str, dict[str, str]]:
    """Industry membership captured with that day's plan quotes."""
    m = manifest(root, day, "plan") or {}
    sha = str(m.get("industry_sha256") or "")
    f = root / "industry" / f"{sha}.json"
    if not sha or Path(sha).name != sha or not f.is_file():
        raise BacktestBlocked("quote_industry_missing", {"date": day})
    data = f.read_bytes()
    if _sha(data) != sha:
        raise BacktestBlocked("quote_industry_digest_mismatch", {"date": day})
    items = json.loads(data).get("items") or {}
    if not items:
        raise BacktestBlocked("quote_industry_missing", {"date": day})
    return items


def universe(cfg: dict[str, Any], day: str) -> tuple[list[str], dict[str, Any]]:
    """Every tradeable member of the recent past, so holdings that left the index stay quoted."""
    from app.services.production.time_contract import TimeContractError, provider_calendar
    from app.services.production.universe import ExecutionScope, is_tradeable

    scope = ExecutionScope.from_cfg(cfg)
    if not scope.verified:
        raise BacktestBlocked("scope_unknown", {"reason": scope.reason})
    try:
        cal = [d for d in provider_calendar(cfg["paths"]["provider_uri"]) if d < day]
    except TimeContractError as e:
        raise BacktestBlocked("provider_calendar_missing", {"detail": str(e)}) from e
    if not cal:
        raise BacktestBlocked("no_previous_session", {"date": day})
    since = cal[max(0, len(cal) - LOOKBACK_SESSIONS)]
    codes = sorted(c for c, spans in scope.spans.items()
                   if is_tradeable(c, cfg) and any(e >= since and s <= day for s, e in spans))
    if not codes:
        raise BacktestBlocked("scope_empty", {"date": day})
    return codes, {**scope.describe(), "membership_since": since, "previous_session": cal[-1]}


def _industry(cfg: dict[str, Any]) -> dict[str, Any]:
    from app.services.industry_service import _normalize_loaded_payload

    p = Path(cfg["paths"]["state_dir"]) / "industry_map.json"
    raw = ops_state.read(p)
    items, meta = _normalize_loaded_payload(raw) if raw is not None else ({}, {})
    if not items:
        raise BacktestBlocked("industry_map_missing", {"path": str(p)})
    return {"meta": meta, "items": {k: {"l1": v.get("l1"), "l2": v.get("l2"), "l3": v.get("l3")}
                                    for k, v in items.items()}}


def _sina(insts: list[str]) -> dict[str, dict[str, Any]]:
    from app.services.leader_service import _fetch_sina_quotes_many, forget_quotes

    forget_quotes(insts)
    return _fetch_sina_quotes_many(insts)


def record(q: dict[str, Any] | None, *, day: str, stage: str, received: datetime,
           source: str = SOURCE) -> tuple[dict[str, Any] | None, str | None]:
    """Normalize one live quote or say why it cannot serve as evidence."""
    from app.services.rebalance_service import LIMIT_DOWN_THRESHOLD, LIMIT_UP_THRESHOLD, _is_st_name

    q = q or {}
    if not q:
        return None, "no_response"
    lo, hi = window(day, stage)
    if not lo <= received <= hi:
        return None, "received_outside_window"
    try:
        at = datetime.strptime(str(q.get("quote_time") or ""), "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None, "quote_time_missing"
    if at.strftime("%Y-%m-%d") != day:
        return None, "other_session"
    if at > hi or (at - received).total_seconds() > 5:
        return None, "future_quote"
    name = str(q.get("name") or "")
    base = {"name": name, "ts": _s(at), "received_at": _s(received), "stage": stage, "session": day,
            "source": source, "timezone": TZ, "st": _is_st_name(name), "prev_close": q.get("prev"),
            "valid_until": _s(hi)}
    if q.get("suspended"):
        return {**base, "close": 0.0, "change": None, "suspended": True, "tradable": False,
                "status": "suspended"}, None
    from app.services.production.weekly_replay import QUOTE_MAX_AGE_MIN

    if hi - at > timedelta(minutes=QUOTE_MAX_AGE_MIN):
        return None, "stale_quote"
    px, chg = q.get("close"), q.get("change")
    if px is None or not math.isfinite(float(px)) or float(px) <= 0:
        return None, "no_price"
    if chg is None or not math.isfinite(float(chg)):
        return None, "no_change"
    chg = float(chg)
    status = "limit_up" if chg >= LIMIT_UP_THRESHOLD else "limit_down" if chg <= LIMIT_DOWN_THRESHOLD else "trading"
    return {**base, "close": float(px), "change": chg, "suspended": False, "tradable": True,
            "status": status, "volume": q.get("volume")}, None


def capture(cfg: dict[str, Any], stage: str, *, fetch: Callable[[list[str]], dict[str, dict[str, Any]]] | None = None,
            now: Callable[[], datetime] = clock, source: str = SOURCE, pause: float = 2.0) -> dict[str, Any]:
    from app.services.production.time_contract import exchange_calendar

    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}")
    started = now()
    day = started.strftime("%Y-%m-%d")
    root = store_root(cfg)
    out: dict[str, Any] = {"ok": False, "session": day, "stage": stage, "started_at": _s(started)}

    def done(status: str, **kw: Any) -> dict[str, Any]:
        res = {**out, "status": status, "ok": status in ("sealed", "duplicate", "no_session"), **kw,
               "finished_at": _s(now())}
        ops_state.write(ops_state.ops_dir(cfg) / "intraday_quotes.json", res)
        return res

    days, cal_src = exchange_calendar(cfg)
    if not days or days[-1] < day:
        return done("failed", reason="unknown_calendar")
    if day not in days:
        return done("no_session", reason="not_a_trading_day")
    prior = manifest(root, day, stage)
    if prior is not None:
        return done("duplicate", sha256=prior.get("sha256"), n_quotes=prior.get("n_quotes"))
    lo, hi = window(day, stage)
    if started < lo:
        return done("failed", reason="before_window", window=[_s(lo), _s(hi)])
    if started >= hi:
        return done("failed", reason="after_cutoff", window=[_s(lo), _s(hi)])
    try:
        codes, scope = universe(cfg, day)
        industry = _industry(cfg)
    except BacktestBlocked as e:
        return done("failed", reason=e.reason, detail=e.detail)

    fetch = fetch or _sina

    def one(chunk: list[str]) -> tuple[list[str], dict[str, dict[str, Any]], datetime]:
        try:
            got = fetch(chunk)
        except Exception:
            got = {}
        return chunk, got, now()

    quotes: dict[str, dict[str, Any]] = {}
    rejected: dict[str, str] = {}
    todo = list(codes)
    rounds = 0
    while todo and rounds < ROUNDS and now() < hi:
        if rounds:
            time.sleep(pause)
        rounds += 1
        chunks = [todo[i:i + CHUNK] for i in range(0, len(todo), CHUNK)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            for chunk, got, at in pool.map(one, chunks):
                for c in chunk:
                    rec, why = record(got.get(c), day=day, stage=stage, received=at, source=source)
                    if rec is None:
                        rejected[c] = why or "invalid"
                    else:
                        quotes[c] = rec
                        rejected.pop(c, None)
        todo = sorted(rejected)
    counts: dict[str, int] = {}
    for why in rejected.values():
        counts[why] = counts.get(why, 0) + 1
    stats = {"requested": len(codes), "n_quotes": len(quotes), "rejected_counts": counts, "rounds": rounds}
    sealed_at = now()
    if sealed_at > hi:
        return done("failed", reason="sealed_after_cutoff", **stats)
    floor = float(_conf(cfg).get("intraday_min_response", MIN_RESPONSE))
    if not quotes or len(quotes) / len(codes) < floor:
        return done("failed", reason="insufficient_quotes", min_response=floor, **stats)
    rec = seal_stage(root, day, stage, quotes, industry, {
        **stats, "source": source, "calendar_source": cal_src, "scope": scope, "started_at": _s(started),
        "sealed_at": _s(sealed_at), "rejected": rejected, "industry_meta": industry.get("meta")})
    return done("duplicate" if rec.get("duplicate") else "sealed", sha256=rec["sha256"], **stats)


def status(cfg: dict[str, Any]) -> dict[str, Any]:
    root = store_root(cfg)
    days = sorted(p.name for p in root.iterdir() if p.is_dir() and len(p.name) == 10) if root.is_dir() else []
    full = [d for d in days if all((root / d / f"{s}.manifest.json").is_file() for s in STAGES)]
    last = ops_state.read(ops_state.peek_dir(cfg) / "intraday_quotes.json") or {}
    return {"state": "ok" if full else "none", "complete_days": len(full), "latest_day": full[-1] if full else None,
            "incomplete_days": [d for d in days if d not in full][-5:],
            "last_attempt": {k: last.get(k) for k in ("session", "stage", "status", "reason", "n_quotes",
                                                      "requested", "finished_at")} if last else None,
            "last_decision": ops_state.read(ops_state.peek_dir(cfg) / "desk_decision.json")}


def main(argv: list[str] | None = None) -> int:
    import argparse

    from app.services.production import alerts
    from app.services.production.config import load_pipeline_config

    ap = argparse.ArgumentParser(description="Capture intraday quotes for strict weekly evidence")
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--rebalance-day-only", action="store_true",
                    help="skip sessions other than the configured rebalance weekday")
    ap.add_argument("--decision", action="store_true", help="record the desk decision on today's sealed quotes")
    a = ap.parse_args(argv)
    cfg = load_pipeline_config()
    if a.decision:
        return decision_job(cfg, a.stage, clock().strftime("%Y-%m-%d"))
    if a.rebalance_day_only:
        from app.services.production.weekly_replay import configured

        if clock().weekday() != int(configured(cfg)[1]["rebalance_weekday"]):
            print(json.dumps({"ok": True, "status": "not_rebalance_day"}))
            return 0
    res = capture(cfg, a.stage)
    state = cfg["paths"]["state_dir"]
    name = f"intraday_quotes.{a.stage}"
    if res["status"] == "failed":
        alerts.raise_alert(state, target=res["session"], stage=name, reason=str(res.get("reason")),
                           detail=f"盘中报价采集失败（{a.stage}）：{res.get('reason')}")
    elif res["status"] == "sealed":
        alerts.resolve(state, name, target=res["session"])
    print(json.dumps(res, ensure_ascii=False))
    return 0 if res["ok"] else 1


def decision_job(cfg: dict[str, Any], stage: str, day: str) -> int:
    from app.services.production import alerts

    state = cfg["paths"]["state_dir"]
    if manifest(store_root(cfg), day, stage) is None:
        print(json.dumps({"ok": True, "skipped": True, "reason": "no_sealed_quotes"}))
        return 0
    man = manifest(store_root(cfg), day, stage) or {}
    began = clock()
    res = record_decision(cfg, stage, day)
    if stage == "review" and res.get("reviewed_at"):
        res = {**res, "timing": _timing(man, began, clock(), res.get("deadline"), res.get("passed"))}
    name = f"desk_decision.{stage}"
    if res.get("ok"):
        alerts.resolve(state, name, target=day)
    else:
        alerts.raise_alert(state, target=day, stage=name, reason=str(res.get("reason")),
                           detail=f"执行台决策留存失败（{stage}）：{res.get('reason')}")
    ops_state.write(ops_state.ops_dir(cfg) / "desk_decision.json",
                    {**res, "session": day, "stage": stage, "finished_at": _s(clock())})
    print(json.dumps(res, ensure_ascii=False))
    return 0 if res.get("ok") else 1


def _timing(man: dict[str, Any], began: datetime, end: datetime, deadline: str | None,
            passed: int | None) -> dict[str, Any]:
    """How much of the booking window is left once the review is durable."""
    left = None
    if deadline:
        left = max(int((datetime.strptime(deadline, "%Y-%m-%d %H:%M:%S") - end).total_seconds()), 0)
    return {"capture_started_at": man.get("started_at"), "sealed_at": man.get("sealed_at"),
            "decision_started_at": _s(began), "review_durable_at": _s(end), "deadline": deadline,
            "remaining_seconds": left if passed else 0}


def record_decision(cfg: dict[str, Any], stage: str, day: str) -> dict[str, Any]:
    from app.db.database import SessionLocal, create_tables
    from app.services.production.alerts import scrub
    from app.services.rebalance_service import record_scheduled_decision

    try:
        root = store_root(cfg)
        quotes, man = load_stage(root, day, stage)
        industry = load_industry(root, day)
        create_tables()
        with SessionLocal() as db:
            return record_scheduled_decision(db, stage, day, quotes, industry, man["sha256"],
                                             quote_store=str(root))
    except Exception as e:
        return {"ok": False, "reason": type(e).__name__, "detail": scrub(e)}


if __name__ == "__main__":
    raise SystemExit(main())
