"""Coverage diagnostics shared by the daily update, candidate re-prediction and final publish.

The monitor only runs when ``ensemble.coverage_monitor`` is configured in full.
Missing instruments always stay in the denominator.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROTOCOL = "coverage_monitor_v1"
FEATURE_LOOKBACK = 60
_INTS = ("lookback", "min_history", "max_missing_held", "max_missing_watch", "industry_min_missing")
_RATES = ("warn_floor", "reference", "warn_drop", "block_drop", "industry_max_share")
_KEYS = {*_INTS, *_RATES, "baseline", "cold_start", "persistent_gaps"}
_MODEL_CAUSES = ("model_nonfinite", "model_missing")


def _err(msg: str) -> Exception:
    from app.services.production.config import ConfigError

    return ConfigError(f"ensemble.coverage_monitor: {msg}")


def params_digest(cfg: dict[str, Any]) -> str:
    ens = cfg.get("ensemble") or {}
    body = {k: ens.get(k) for k in ("min_pool_coverage", "coverage_monitor")}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def _is_live(cfg: dict[str, Any]) -> bool:
    from app.core.config import PROJECT_ROOT

    live = (cfg.get("paths") or {}).get("signal_dir")
    return bool(live) and Path(live).resolve() == (Path(PROJECT_ROOT) / "storage/production/signals").resolve()


def check_approval(cfg: dict[str, Any], floor: float | None) -> None:
    """Experimental pool thresholds reach the live signal only with a recorded approval."""
    ens = cfg.get("ensemble") or {}
    if (floor is None and ens.get("coverage_monitor") is None) or not _is_live(cfg):
        return
    from app.services.production.config import ConfigError

    a = ens.get("coverage_approval")
    if not isinstance(a, dict) or not all(str(a.get(k) or "").strip() for k in ("approved_by", "approved_at",
                                                                                 "evidence")):
        raise ConfigError("ensemble.coverage_approval is required before a pool threshold is used live")
    if a.get("params_sha256") != params_digest(cfg):
        raise ConfigError("ensemble.coverage_approval does not match the configured thresholds")


def params(cfg: dict[str, Any], floor: float | None = None) -> dict[str, Any] | None:
    ens = cfg.get("ensemble") or {}
    m = ens.get("coverage_monitor")
    if m is None:
        return None
    if not isinstance(m, dict):
        raise _err("must be a mapping")
    floor = ens.get("min_pool_coverage") if floor is None else floor
    if floor is None:
        raise _err("needs ensemble.min_pool_coverage")
    absent, extra = sorted(_KEYS - set(m)), sorted(set(m) - _KEYS - {"watchlist"})
    if absent or extra:
        raise _err(f"missing {absent} unknown {extra}")
    for k in _INTS:
        if type(m[k]) is not int or m[k] < (0 if k.startswith("max_missing") else 1):
            raise _err(f"{k} must be a valid integer")
    for k in _RATES:
        v = m[k]
        if isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) or not 0 < v <= 1:
            raise _err(f"{k} must be in (0, 1]")
    if m["min_history"] > m["lookback"]:
        raise _err("min_history exceeds lookback")
    if m["warn_drop"] > m["block_drop"]:
        raise _err("warn_drop exceeds block_drop")
    if not floor <= m["warn_floor"] <= m["reference"]:
        raise _err("need min_pool_coverage <= warn_floor <= reference")
    if m["baseline"] not in ("median", "mean"):
        raise _err("baseline must be median or mean")
    if m["cold_start"] not in ("warn", "block"):
        raise _err("cold_start must be warn or block")
    if m["persistent_gaps"] not in ("warn", "block"):
        raise _err("persistent_gaps must be warn or block")
    w = m.get("watchlist")
    if w is not None and (not isinstance(w, dict) or not isinstance(w.get("codes"), list)
                          or not w.get("registered_on") or not w.get("basis")):
        raise _err("watchlist needs codes, registered_on and basis")
    return {**m, "floor": float(floor)}


def relative(p: dict[str, Any], history: list[dict[str, Any]], day: str, now: dict[str, float]) -> dict[str, Any]:
    """Drop against the baseline of earlier sessions that met the hard floor."""
    past = sorted((h for h in history if h["day"] < day and min(h["pool"], h["board"]) >= p["floor"]),
                  key=lambda h: h["day"])[-p["lookback"]:]
    out: dict[str, Any] = {"history_days": len(past), "through": past[-1]["day"] if past else None,
                           "baseline": None, "drop": None, "cold_start": len(past) < p["min_history"]}
    if out["cold_start"]:
        return out
    stat = np.median if p["baseline"] == "median" else np.mean
    out["baseline"] = {k: round(float(stat([h[k] for h in past])), 6) for k in ("pool", "board")}
    out["drop"] = {k: round(out["baseline"][k] - now[k], 6) for k in ("pool", "board")}
    return out


def judge(p: dict[str, Any], day: str, pool: set[str], board: set[str], scored: set[str],
          history: list[dict[str, Any]], *, causes: dict[str, str], held: list[str] | None,
          industry: dict[str, str] | None, before: set[str] | None = None) -> dict[str, Any]:
    """Pure verdict for one session."""
    blocked: list[str] = []
    warn: list[str] = []

    def block(s: set[str]) -> dict[str, Any]:
        hit = len(s & scored)
        return {"expected": len(s), "hit": hit, "coverage": hit / len(s) if s else 0.0}

    cov = {"pool": block(pool), "board": block(board)}
    for k, b in cov.items():
        if b["coverage"] < p["floor"]:
            blocked.append(f"below_floor:{k}")
        elif b["coverage"] < p["warn_floor"]:
            warn.append(f"below_warn:{k}")
    rel = relative(p, history, day, {k: b["coverage"] for k, b in cov.items()})
    if rel["cold_start"]:
        (blocked if p["cold_start"] == "block" else warn).append("cold_start")
    else:
        for k, d in rel["drop"].items():
            if d >= p["block_drop"]:
                blocked.append(f"relative_drop:{k}")
            elif d >= p["warn_drop"]:
                warn.append(f"relative_drop:{k}")
    missing = sorted(pool - scored)
    # Only a suspension explains an absence; every other cause counts as a fault.
    faults = {c for c in missing if causes.get(c) != "suspended"}
    # A gap already present on the previous session is known; it still lowers coverage.
    known = sorted(faults & (before or set())) if p["persistent_gaps"] == "warn" else []
    faults -= set(known)
    listed = {str(c).upper() for c in [*(held or []), *((p.get("watchlist") or {}).get("codes") or [])]}
    if listed & set(known):
        warn.append("persistent_gap:" + ",".join(sorted(listed & set(known))[:10]))
    out_held: list[str] = []
    if held is None:
        blocked.append("holdings_unknown")
    else:
        out_held = sorted(faults & {str(c).upper() for c in held})
        if len(out_held) > p["max_missing_held"]:
            blocked.append("held_missing:" + ",".join(out_held[:10]))
    out_watch: list[str] = []
    w = p.get("watchlist")
    if w:
        if str(w["registered_on"]) >= day:
            blocked.append("watchlist_not_prior")
        else:
            out_watch = sorted(faults & {str(c).upper() for c in w["codes"]})
            if len(out_watch) > p["max_missing_watch"]:
                blocked.append("watch_missing:" + ",".join(out_watch[:10]))
    conc: dict[str, Any] = {}
    if not industry:
        blocked.append("industry_unknown")
    else:
        size = Counter(industry[c] for c in pool if industry.get(c))
        lost = Counter(industry[c] for c in faults if industry.get(c))
        unmapped = sorted(c for c in faults if not industry.get(c))
        if unmapped:
            # Unknown names could belong to one group, including an already affected one.
            possible = len(unmapped) + max(lost.values(), default=0)
            target = blocked if possible >= p["industry_min_missing"] else warn
            target.append("industry_unknown:" + ",".join(unmapped[:10]))
        for g, n in sorted(lost.items()):
            if n >= p["industry_min_missing"] and n / size[g] >= p["industry_max_share"]:
                conc[g] = {"missing": n, "size": size[g]}
                blocked.append(f"industry_concentrated:{g}")
    return {"protocol": PROTOCOL, "session": day, "verdict": "blocked" if blocked else "warn" if warn else "ok",
            "blocked": blocked, "warnings": warn, **cov,
            "below_reference": min(b["coverage"] for b in cov.values()) < p["reference"],
            "relative": rel, "causes": {c: causes.get(c, "model_missing") for c in missing},
            "cause_counts": dict(sorted(Counter(causes.get(c, "model_missing") for c in missing).items())),
            "persistent_gaps": known, "held_missing": out_held, "watch_missing": out_watch, "industry": conc,
            "params": {k: v for k, v in p.items() if k != "watchlist"},
            "watchlist": {k: w[k] for k in ("registered_on", "basis")} if w else None}


def classify(root: Path, i: int, codes: list[str], *, model: dict[str, str] | None = None,
             suspended: set[str] | frozenset[str] = frozenset()) -> dict[str, str]:
    from app.services.production.data_audit import read_field_window

    out = {}
    lo = max(0, i - FEATURE_LOOKBACK)
    for c in codes:
        close = read_field_window(root, c, "close", lo, i)
        vol = read_field_window(root, c, "volume", i, i)[0]
        fac = read_field_window(root, c, "factor", i, i)[0]
        if c in suspended or (np.isfinite(close[-1]) and vol == 0):
            out[c] = "suspended"
        elif not np.isfinite(close[-1]) or not vol > 0:
            out[c] = "quote_missing"
        elif not fac > 0 or not np.isfinite(close).all():
            out[c] = "factor_anomaly"
        else:
            hint = (model or {}).get(c)
            out[c] = hint if hint in _MODEL_CAUSES else "model_missing"
    return out


def carried_faults(p: dict[str, Any], root: Path, calendar: list[str], day: str, *,
                   frame_previous: str | None, previous_pool: set[str], previous_scored: set[str],
                   missing: list[str] | set[str], causes: dict[str, str]) -> set[str]:
    """Faults that may be treated as already known on ``day``.

    Only the immediately preceding exchange session counts, and only when the
    previous prediction day is that session. Yesterday's cause is rebuilt from
    quotes; model hints are not reused. A suspension never carries, and a
    changed cause does not carry.
    """
    if p.get("persistent_gaps") != "warn" or not missing or day not in calendar:
        return set()
    i = calendar.index(day)
    if i == 0 or frame_previous != calendar[i - 1]:
        return set()
    common = sorted(set(missing) & (previous_pool - previous_scored))
    if not common:
        return set()
    prior = classify(root, i - 1, common)
    return {c for c in common if prior[c] == causes.get(c) and prior[c] != "suspended"}


def industry_of(cfg: dict[str, Any]) -> dict[str, str] | None:
    from app.services.industry_service import _normalize_loaded_payload

    f = Path((cfg.get("paths") or {}).get("state_dir") or "") / "industry_map.json"
    try:
        items, _ = _normalize_loaded_payload(json.loads(f.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return None
    return {str(c).upper(): v.get("l1") for c, v in items.items() if v.get("l1")} or None


def _sections(pred: pd.DataFrame, keep: int) -> list[tuple[str, set[str]]]:
    s = pred["score"]
    days = s.index.get_level_values("datetime")
    tail = sorted(days.unique())[-keep:]
    s = s[days.isin(tail)]
    s = s[np.isfinite(s.to_numpy(dtype="float64"))]
    finite = {d: set(map(str, g.index.get_level_values("instrument")))
              for d, g in s.groupby(level="datetime", sort=False)}
    return [(str(pd.Timestamp(d).date()), finite.get(d, set())) for d in tail]


def diagnose(cfg: dict[str, Any], pred: pd.DataFrame, *, model: dict[str, str] | None = None
             ) -> dict[str, Any] | None:
    """Judge the last session of ``pred`` against the earlier sessions of the same frame."""
    from app.services.production import admission
    from app.services.production.universe import ExecutionScope

    p = params(cfg)
    if p is None:
        return None
    es = ExecutionScope.from_cfg(cfg, tradeable_only=False)
    if not es.verified:
        return {"protocol": PROTOCOL, "verdict": "blocked", "blocked": [f"scope_unknown:{es.reason}"],
                "warnings": []}
    secs = _sections(pred, 2 * p["lookback"] + 1)
    day, scored = secs[-1]

    def sets(d: str) -> tuple[set[str], set[str]]:
        return set(es.members(d, tradeable_only=False)), set(es.members(d, tradeable_only=True))

    history = []
    for d, s in secs[:-1]:
        a, b = sets(d)
        if a and b:
            history.append({"day": d, "pool": len(a & s) / len(a), "board": len(b & s) / len(b)})
    pool, board = sets(day)
    root = Path(cfg["paths"]["provider_uri"])
    cal = (root / "calendars" / "day.txt").read_text(encoding="utf-8").split()
    missing = sorted(pool - scored)
    causes = classify(root, cal.index(day), missing, model=model) if day in cal else \
        {c: "quote_missing" for c in missing}
    prev_day, prev_scored = secs[-2] if len(secs) > 1 else (None, set())
    before = carried_faults(
        p, root, cal, day, frame_previous=prev_day,
        previous_pool=sets(prev_day)[0] if prev_day else set(),
        previous_scored=prev_scored, missing=missing, causes=causes)
    return judge(p, day, pool, board, scored, history, causes=causes, held=admission.holdings(),
                 industry=industry_of(cfg),
                 before=before)
