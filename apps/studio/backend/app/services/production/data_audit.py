"""Read-only field-contract audit for a Qlib day-frequency provider.

Reads ``calendars/day.txt``, ``instruments/*.txt`` and ``features/<code>/*.day.bin``
directly (memory-mapped, read-only) so the audit never initialises Qlib, never
touches caches and never writes into the provider directory.

Per calendar day it reports pool coverage and the unit / adjustment relations
that a genuine release keeps stable over time:

* ``amount / (close * volume)`` — unit relation between amount and volume;
* ``|vwap / close - 1|`` — a fabricated ``vwap = close`` collapses this to 0;
* ``factor`` resets to exactly 1.0 and day-over-day ``factor`` changes;
* adjusted ``close`` continuity versus the raw ``change`` field.

Days whose medians leave the baseline band are flagged; flags are evidence for
review, not an automatic verdict about which side is correct.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

AUDIT_FIELDS = ("close", "volume", "amount", "factor", "vwap", "change")
DEFAULT_POOLS = ("csi300", "csi800")


@dataclass(frozen=True)
class Thresholds:
    amount_ratio_band: float = 2.0
    vwap_dev_floor: float = 1e-6
    factor_one_jump: float = 0.3
    factor_change_tol: float = 1e-3
    factor_change_jump: float = 0.05
    continuity_tol: float = 1e-3
    continuity_jump: float = 0.1
    min_coverage: float = 0.95


def read_calendar(root: Path) -> list[str]:
    path = root / "calendars" / "day.txt"
    return [x.strip() for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def read_pool(root: Path, name: str) -> dict[str, list[tuple[str, str]]]:
    """Return ``{code: [(start, end), ...]}``; empty when the list is absent."""
    path = root / "instruments" / f"{name}.txt"
    out: dict[str, list[tuple[str, str]]] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 3:
            out.setdefault(parts[0].upper(), []).append((parts[1], parts[2]))
    return out


def members_on(pool: dict[str, list[tuple[str, str]]], day: str) -> list[str]:
    return sorted(c for c, spans in pool.items() if any(s <= day <= e for s, e in spans))


def read_field_window(
    root: Path, code: str, field: str, idx_lo: int, idx_hi: int
) -> np.ndarray:
    """Values for calendar indices ``[idx_lo, idx_hi]``; NaN where absent."""
    out = np.full(idx_hi - idx_lo + 1, np.nan, dtype="float64")
    try:
        fd = os.open(os.path.join(root, "features", code.lower(), f"{field}.day.bin"), os.O_RDONLY)
    except OSError:
        return out
    try:
        size = os.fstat(fd).st_size
        if size < 8:
            return out
        start = int(np.frombuffer(os.pread(fd, 4, 0), dtype="<f4")[0])
        lo, hi = max(idx_lo, start), min(idx_hi, start + size // 4 - 2)
        if lo <= hi:
            buf = os.pread(fd, 4 * (hi - lo + 1), 4 * (lo - start + 1))
            out[lo - idx_lo : hi - idx_lo + 1] = np.frombuffer(buf, dtype="<f4")
    finally:
        os.close(fd)
    return out


def _median(x: np.ndarray) -> float | None:
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else None


def _frac(mask: np.ndarray, valid: np.ndarray) -> float | None:
    n = int(valid.sum())
    return float((mask & valid).sum() / n) if n else None


def _zscore_last(x: np.ndarray, window: int = 20) -> np.ndarray:
    """Rolling ``0-(x-mean)/std`` over the trailing ``window`` (Qlib Std uses ddof=1)."""
    out = np.full(x.shape, np.nan)
    for j in range(window - 1, x.shape[-1]):
        w = x[..., j - window + 1 : j + 1]
        ok = np.isfinite(w).all(axis=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = w.mean(axis=-1)
            std = w.std(axis=-1, ddof=1)
            val = -(x[..., j] - mean) / (std + 1e-12)
        out[..., j] = np.where(ok, val, np.nan)
    return out


def audit_provider(
    root: str | Path,
    *,
    days: int = 30,
    baseline_end: str | None = None,
    pools: Iterable[str] = DEFAULT_POOLS,
    thresholds: Thresholds | None = None,
    holdings: Iterable[str] = (),
    benchmark: str | None = "SH000300",
) -> dict[str, Any]:
    root = Path(root)
    th = thresholds or Thresholds()
    cal = read_calendar(root)
    if not cal:
        return {"ok": False, "error": "empty calendar", "provider": str(root)}
    n_days = max(1, min(days, len(cal)))
    idx_hi = len(cal) - 1
    idx_lo = idx_hi - n_days + 1
    warm = 20
    read_lo = max(0, idx_lo - warm)
    window_days = cal[idx_lo : idx_hi + 1]

    universe = read_pool(root, "all")
    pool_maps = {p: read_pool(root, p) for p in pools}
    codes = sorted(
        {c for c in universe}
        | {c for m in pool_maps.values() for c in m}
        | {str(h).upper() for h in holdings}
    )
    n_read = idx_hi - read_lo + 1
    off = idx_lo - read_lo
    data = {f: np.full((len(codes), n_read), np.nan) for f in AUDIT_FIELDS}
    for i, code in enumerate(codes):
        for f in AUDIT_FIELDS:
            data[f][i] = read_field_window(root, code, f, read_lo, idx_hi)
    pos = {c: i for i, c in enumerate(codes)}

    close, vol, amt = data["close"], data["volume"], data["amount"]
    factor, vwap, change = data["factor"], data["vwap"], data["change"]
    with np.errstate(divide="ignore", invalid="ignore"):
        amount_ratio = amt / (close * vol)
        vwap_dev = np.abs(vwap / close - 1.0)
        prev_factor = np.concatenate([np.full((len(codes), 1), np.nan), factor[:, :-1]], axis=1)
        factor_chg = np.abs(factor / prev_factor - 1.0)
        prev_close = np.concatenate([np.full((len(codes), 1), np.nan), close[:, :-1]], axis=1)
        continuity_err = np.abs(close / prev_close - 1.0 - change)
    amt_z = _zscore_last(amt)
    vol_z = _zscore_last(vol)

    rows: list[dict[str, Any]] = []
    for k, day in enumerate(window_days):
        j = off + k
        valid = np.isfinite(close[:, j]) & (close[:, j] > 0)
        vr = valid & np.isfinite(vol[:, j]) & (vol[:, j] > 0)
        cr = valid & np.isfinite(change[:, j]) & np.isfinite(prev_close[:, j])
        fr = valid & np.isfinite(factor[:, j])
        cov = {}
        for p, m in pool_maps.items():
            mem = members_on(m, day)
            have = sum(1 for c in mem if c in pos and valid[pos[c]])
            cov[p] = {
                "expected": len(mem),
                "present": have,
                "coverage": round(have / len(mem), 4) if mem else None,
            }
        all_members = members_on(universe, day)
        rows.append(
            {
                "day": day,
                "n_present": int(valid.sum()),
                "all_listed": len(all_members),
                "pools": cov,
                "amount_ratio_median": _median(amount_ratio[vr, j]),
                "vwap_dev_median": _median(vwap_dev[valid, j]),
                "factor_eq1_frac": _frac(factor[:, j] == 1.0, fr),
                "factor_change_frac": _frac(
                    factor_chg[:, j] > th.factor_change_tol, fr & np.isfinite(prev_factor[:, j])
                ),
                "continuity_break_frac": _frac(continuity_err[:, j] > th.continuity_tol, cr),
                "prev_missing_frac": _frac(~np.isfinite(prev_close[:, j]), valid),
                "amt_turn_z_20_median": _median(amt_z[valid, j]),
                "neg_turn_z_median": _median(vol_z[valid, j]),
            }
        )

    base_rows = [r for r in rows if baseline_end is None or r["day"] <= baseline_end]
    if baseline_end is None:
        base_rows = rows[: max(1, len(rows) // 2)]

    def _base(key: str) -> float | None:
        vals = [r[key] for r in base_rows if r[key] is not None]
        return float(np.median(vals)) if vals else None

    baseline = {
        "end": baseline_end or (base_rows[-1]["day"] if base_rows else None),
        "n_days": len(base_rows),
        "amount_ratio_median": _base("amount_ratio_median"),
        "vwap_dev_median": _base("vwap_dev_median"),
        "factor_eq1_frac": _base("factor_eq1_frac"),
        "factor_change_frac": _base("factor_change_frac"),
        "continuity_break_frac": _base("continuity_break_frac"),
    }

    for r in rows:
        flags: list[str] = []
        b_amt, v = baseline["amount_ratio_median"], r["amount_ratio_median"]
        if b_amt and v and not (b_amt / th.amount_ratio_band <= v <= b_amt * th.amount_ratio_band):
            flags.append("amount_unit_break")
        b_vw, v = baseline["vwap_dev_median"], r["vwap_dev_median"]
        if b_vw is not None and v is not None and b_vw > th.vwap_dev_floor * 10 and v <= th.vwap_dev_floor:
            flags.append("vwap_equals_close")
        b_f1, v = baseline["factor_eq1_frac"], r["factor_eq1_frac"]
        if b_f1 is not None and v is not None and v - b_f1 >= th.factor_one_jump:
            flags.append("factor_reset_to_one")
        b_fc, v = baseline["factor_change_frac"], r["factor_change_frac"]
        if b_fc is not None and v is not None and v - b_fc >= th.factor_change_jump:
            flags.append("factor_discontinuity")
        b_cb, v = baseline["continuity_break_frac"], r["continuity_break_frac"]
        if b_cb is not None and v is not None and v - b_cb >= th.continuity_jump:
            flags.append("close_change_mismatch")
        for p, c in r["pools"].items():
            if c["coverage"] is not None and c["coverage"] < th.min_coverage:
                flags.append(f"low_coverage:{p}")
        r["flags"] = flags

    def _series(code: str) -> dict[str, Any] | None:
        i = pos.get(code.upper())
        if i is None:
            return None
        return {
            "code": code.upper(),
            "close": [None if not np.isfinite(x) else round(float(x), 4) for x in close[i, off:]],
            "factor": [None if not np.isfinite(x) else round(float(x), 6) for x in factor[i, off:]],
            "amount_ratio": [None if not np.isfinite(x) else round(float(x), 4) for x in amount_ratio[i, off:]],
        }

    flagged = [r["day"] for r in rows if r["flags"]]
    return {
        "ok": True,
        "provider": str(root),
        "provider_realpath": str(root.resolve()),
        "calendar_end": cal[-1],
        "window": [window_days[0], window_days[-1]],
        "baseline": baseline,
        "thresholds": th.__dict__,
        "days": rows,
        "flagged_days": flagged,
        "first_flagged_day": flagged[0] if flagged else None,
        "benchmark": _series(benchmark) if benchmark else None,
        "holdings": [s for s in (_series(h) for h in holdings) if s],
        "n_codes_scanned": len(codes),
    }


# --- strict admission contract -------------------------------------------------

CONTRACT_FIELDS = ("open", "high", "low", "close", "volume", "amount", "factor", "vwap")
CORE_FIELDS = ("open", "high", "low", "close", "volume", "factor")
PRICE_FIELDS = ("open", "high", "low", "close", "vwap", "factor")
# amount / (close * volume). investment_data stores amount in thousand CNY and
# volume in lots of 100 shares, so the ratio is 0.1 and vwap = amount / volume / 0.1.
VWAP_UNIT = 0.1
FIELD_LOOKBACK = 60


def _is_index(code: str) -> bool:
    return code.startswith(("SH000", "SZ399"))


def _read_matrix(root: Path, codes: list[str], fields: Iterable[str], lo: int, hi: int) -> dict[str, np.ndarray]:
    return {f: (np.stack([read_field_window(root, c, f, lo, hi) for c in codes]) if codes
                else np.empty((0, hi - lo + 1))) for f in fields}


def _valid(field: str, x: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return np.isfinite(x) & ((x > 0) if field in PRICE_FIELDS else (x >= 0))


def _pct(x: np.ndarray, q: float) -> float | None:
    x = x[np.isfinite(x)]
    return float(np.percentile(x, q)) if x.size else None


def _rule_masks(col: dict[str, np.ndarray], prev_c: np.ndarray, prev_f: np.ndarray) -> dict[str, np.ndarray]:
    o, h, lw, c, v = (col[f] for f in ("open", "high", "low", "close", "vwap"))
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "ohlc_order": (h < np.fmax(o, c) * (1 - 1e-4)) | (lw > np.fmin(o, c) * (1 + 1e-4)),
            "factor_invalid": ~_valid("factor", col["factor"]),
            "close_change_mismatch": np.abs(c / prev_c - 1 - col["change"]) > 1e-3,
            "factor_jump": np.abs(col["factor"] / prev_f - 1) > 0.5,
            "vwap_unit_mismatch": np.abs(v / (col["amount"] / col["volume"] / VWAP_UNIT) - 1) > 0.01,
            "vwap_outside_range": (v > h * 1.01) | (v < lw * 0.99),
        }


def calibrate_contract(root: str | Path, *, start: str, end: str, source: str,
                       pools: Iterable[str] = ("all", *DEFAULT_POOLS)) -> dict[str, Any]:
    """Freeze coverage floors and distributions measured on an independent clean span."""
    root = Path(root)
    cal = read_calendar(root)
    days = [d for d in cal if start <= d <= end]
    if not days:
        raise ValueError(f"no sessions in {start}..{end}")
    lo, hi = cal.index(days[0]), cal.index(days[-1])
    maps = {p: read_pool(root, p) for p in pools}
    codes = sorted({c for m in maps.values() for c in m if not _is_index(c)})
    pos = {c: i for i, c in enumerate(codes)}
    base = max(0, lo - 1)
    full = _read_matrix(root, codes, (*CONTRACT_FIELDS, "change"), base, hi)
    data = {f: full[f][:, lo - base:] for f in CONTRACT_FIELDS}
    rule_max: dict[str, float] = {}
    for j in range(max(1, lo - base), hi - base + 1):
        col = {f: a[:, j] for f, a in full.items()}
        live = _valid("close", col["close"])
        for k, m in _rule_masks(col, full["close"][:, j - 1], full["factor"][:, j - 1]).items():
            rule_max[k] = max(rule_max.get(k, 0.0), float((m & live).sum() / max(1, live.sum())))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = data["amount"] / (data["close"] * data["volume"])
        vdev = np.abs(data["vwap"] / data["close"] - 1)
    floors: dict[str, dict[str, float]] = {}
    for p, m in maps.items():
        worst = {f: 1.0 for f in CONTRACT_FIELDS}
        for j, d in enumerate(days):
            idx = [pos[c] for c in members_on(m, d) if c in pos]
            if not idx:
                raise ValueError(f"{p} has no members on {d}")
            for f in CONTRACT_FIELDS:
                worst[f] = min(worst[f], float(_valid(f, data[f][idx, j]).mean()))
        floors[p] = {f: round(max(0.0, v - 0.01), 4) for f, v in worst.items()}
    body = {"format": "studio_data_contract_v1", "span": [days[0], days[-1]], "n_sessions": len(days),
            "n_instruments": len(codes), "source": source,
            "amount_ratio_median": _median(ratio),
            "amount_ratio_p01_p99": [_pct(ratio, 1), _pct(ratio, 99)],
            "vwap_dev_median": _median(vdev),
            "factor_eq1_frac": _frac(data["factor"] == 1.0, np.isfinite(data["factor"])),
            "coverage_floor": floors, "coverage_margin": 0.01,
            "rule_ceiling": {k: round(v + 0.01, 4) for k, v in rule_max.items()}}
    body["digest"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]
    return body


def load_contract(path: str | Path | None) -> dict[str, Any] | None:
    if not path or not Path(path).is_file():
        return None
    c = json.loads(Path(path).read_text(encoding="utf-8"))
    body = {k: v for k, v in c.items() if k != "digest"}
    if c.get("digest") != hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]:
        return None
    return c


def _field_counts(x: np.ndarray, field: str, observed: np.ndarray, suspended: np.ndarray) -> dict[str, Any]:
    valid = _valid(field, x)
    finite = np.isfinite(x)
    expected = int(x.size)
    excused = suspended & ~valid
    net = expected - int(excused.sum())
    n_valid = int(valid.sum())
    return {"expected": expected, "observed": int(observed.sum()), "finite": int(finite.sum()), "valid": n_valid,
            "verified_suspension": int(excused.sum()),
            "missing": int((~observed & ~excused).sum()),
            "unknown": int((observed & ~valid & ~excused).sum()),
            "coverage_raw": n_valid / expected if expected else None,
            "denominator_after_exceptions": net,
            "coverage_net": n_valid / net if net else None}


def contract_audit(
    root: str | Path,
    *,
    contract: dict[str, Any] | None,
    days: int = 1,
    target_session: str | None = None,
    pools: Iterable[str] = DEFAULT_POOLS,
    execution: tuple[str, Any] | None = None,
    holdings: Iterable[str] | None = None,
    benchmark: str = "SH000300",
    suspensions: dict[str, Iterable[str]] | None = None,
    source: str = "provider",
    max_anomalies: int = 500,
) -> dict[str, Any]:
    """Per-session, per-scope, per-field admission evidence.

    ``execution`` is ``(pool, predicate)`` for the actual selection range;
    ``suspensions`` maps a session to instruments with verified suspension.
    """
    root = Path(root)
    cal = read_calendar(root) if (root / "calendars" / "day.txt").is_file() else []
    blocked: list[str] = []
    degraded: list[str] = []
    if contract is None:
        blocked.append("unknown_baseline")
    if not cal:
        return {"status": "blocked", "blocked": [*blocked, "empty_calendar"], "degraded": [], "sessions": []}
    pools = tuple(pools)
    maps = {"all": read_pool(root, "all"), **{p: read_pool(root, p) for p in pools}}
    if execution and execution[0] not in maps:
        maps[execution[0]] = read_pool(root, execution[0])
    for p, m in maps.items():
        if not m:
            blocked.append(f"empty_pool:{p}")
            continue
        last = max(e for spans in m.values() for _, e in spans)
        if last < cal[-1]:
            blocked.append(f"stale_membership:{p}:{last}")
    if target_session and target_session > cal[-1]:
        blocked.append(f"missing_session:{target_session}")
    if target_session and cal[-1] > target_session:
        blocked.append(f"future_session:{cal[-1]}")
    hold = None if holdings is None else sorted({str(h).upper() for h in holdings})
    if hold is None:
        degraded.append("holdings_unverified")
    window = cal[-max(1, days):]
    lo = max(0, cal.index(window[0]) - 1)
    off = cal.index(window[0]) - lo
    scope_members: dict[str, dict[str, list[str]]] = {}
    for d in window:
        s = {p: members_on(m, d) for p, m in maps.items()}
        if execution:
            s["execution"] = [c for c in s[execution[0]] if execution[1](c)]
        if hold is not None:
            s["holdings"] = hold
        s["benchmark"] = [benchmark.upper()]
        scope_members[d] = s
    codes = sorted({c for s in scope_members.values() for v in s.values() for c in v})
    pos = {c: i for i, c in enumerate(codes)}
    fields = (*CONTRACT_FIELDS, "change")
    data = _read_matrix(root, codes, fields, lo, len(cal) - 1)
    listing = [set(os.listdir(fd)) if os.path.isdir(fd := os.path.join(root, "features", c.lower())) else ()
               for c in codes]
    present = {f: np.array([f"{f}.day.bin" in x for x in listing], dtype=bool) for f in CONTRACT_FIELDS}
    stocks = np.array([not _is_index(c) for c in codes], dtype=bool)
    anomalies: list[dict[str, Any]] = []
    floors = (contract or {}).get("coverage_floor") or {}
    sessions = []
    for k, d in enumerate(window):
        j = off + k
        susp_set = {str(c).upper() for c in (suspensions or {}).get(d, ())}
        susp = np.array([c in susp_set for c in codes], dtype=bool)
        col = {f: data[f][:, j] for f in fields}
        scopes = {}
        for name, mem in scope_members[d].items():
            idx = np.array([pos[c] for c in mem], dtype=int)
            use = ("close",) if name == "benchmark" else CONTRACT_FIELDS
            counts = {f: _field_counts(col[f][idx], f, present[f][idx], susp[idx]) for f in use}
            scopes[name] = {"expected": len(mem), "fields": counts}
            if name == "benchmark":
                if counts["close"]["valid"] != 1:
                    blocked.append(f"benchmark_missing:{d}")
                continue
            if name == "holdings":
                bad = [c for c in mem if not _valid("close", col["close"][pos[c]]) and c not in susp_set]
                if bad:
                    degraded.append(f"holdings_without_close:{d}:{','.join(bad)}")
                continue
            if not mem:
                blocked.append(f"empty_scope:{name}:{d}")
                continue
            base = execution[0] if name == "execution" else name
            for f, c in counts.items():
                why = None
                if c["valid"] == 0:
                    why = f"field_all_missing:{name}:{f}:{d}"
                elif contract is not None:
                    floor = (floors.get(base) or {}).get(f)
                    if floor is None:
                        why = f"uncalibrated:{name}:{f}"
                    elif c["coverage_net"] is not None and c["coverage_net"] < floor:
                        why = f"low_coverage:{name}:{f}:{d}"
                if why:
                    (blocked if f in CORE_FIELDS or c["valid"] == 0 else degraded).append(why)
        live = stocks & _valid("close", col["close"])
        n_live = max(1, int(live.sum()))
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = col["amount"] / (col["close"] * col["volume"])
            vdev = _median(np.abs(col["vwap"] / col["close"] - 1)[live])
        nan = np.full(len(codes), np.nan)
        checks = _rule_masks(col, data["close"][:, j - 1] if j else nan, data["factor"][:, j - 1] if j else nan)
        r_med = _median(ratio[live])
        ceilings = (contract or {}).get("rule_ceiling") or {}
        for rule, mask in checks.items():
            hit = np.flatnonzero(mask & live)
            for i in hit[: max(0, min(20, max_anomalies - len(anomalies)))]:
                anomalies.append({"instrument": codes[i], "session": d, "rule": rule, "source": source})
            if len(hit) / n_live > ceilings.get(rule, 0.01):
                blocked.append(f"{rule}:{d}")
        if contract is not None:
            b = contract.get("amount_ratio_median")
            if not b or r_med is None or not (b / 1.5 <= r_med <= b * 1.5):
                blocked.append(f"amount_unit_break:{d}")
            bv = contract.get("vwap_dev_median")
            if vdev is None or (bv and vdev <= bv / 1000):
                blocked.append(f"vwap_fabricated:{d}")
            f1 = _frac(col["factor"] == 1.0, live & np.isfinite(col["factor"]))
            if f1 is not None and f1 - (contract.get("factor_eq1_frac") or 0.0) >= 0.3:
                blocked.append(f"factor_reset_to_one:{d}")
        sessions.append({"session": d, "scopes": scopes, "amount_ratio_median": r_med, "vwap_dev_median": vdev})
    status = "blocked" if blocked else ("degraded" if degraded else "ok")
    return {"status": status, "blocked": sorted(set(blocked)), "degraded": sorted(set(degraded)),
            "contract_digest": (contract or {}).get("digest"), "calendar_end": cal[-1],
            "target_session": target_session, "source": source,
            "rules": {"price": "adjusted = raw * factor", "amount_ratio": "amount / (close * volume)",
                      "vwap": f"amount / volume / {VWAP_UNIT}", "core_fields": list(CORE_FIELDS),
                      "exception": "verified_suspension only"},
            "sessions": sessions, "anomalies": anomalies}


def impact_table(old_root: str | Path, new_root: str | Path, *, start: str, end: str,
                 codes: Iterable[str] | None = None, ema_span: int = 2) -> dict[str, Any]:
    """Cells that differ between two providers and the sessions their features still touch."""
    old_root, new_root = Path(old_root), Path(new_root)
    co, cn = read_calendar(old_root), read_calendar(new_root)
    days = [d for d in cn if start <= d <= end and d in set(co)]
    codes = sorted({str(c).upper() for c in codes} if codes else set(read_pool(new_root, "all")))
    rows: list[dict[str, Any]] = []
    if days:
        ia, ib = co.index(days[0]), cn.index(days[0])
        ja, jb = co.index(days[-1]), cn.index(days[-1])
        if co[ia:ja + 1] != cn[ib:jb + 1]:
            raise ValueError("provider calendars diverge inside the comparison span")
        a = _read_matrix(old_root, codes, CONTRACT_FIELDS, ia, ja)
        b = _read_matrix(new_root, codes, CONTRACT_FIELDS, ib, jb)
        for f in CONTRACT_FIELDS:
            diff = ~np.isclose(a[f], b[f], rtol=1e-5, atol=0, equal_nan=True)
            for i, j in zip(*np.nonzero(diff)):
                rows.append({"instrument": codes[i], "session": days[j], "field": f,
                             "old": None if np.isnan(a[f][i, j]) else float(a[f][i, j]),
                             "new": None if np.isnan(b[f][i, j]) else float(b[f][i, j]),
                             "rebuildable": bool(np.isfinite(b[f][i, j]))})
    touched = sorted({r["session"] for r in rows})
    tail, beyond = None, 0
    if touched:
        last = cn.index(touched[-1]) + FIELD_LOOKBACK + 5 * ema_span + 5
        tail = cn[min(last, len(cn) - 1)]
        beyond = max(0, last - (len(cn) - 1))
    return {"old_source": str(old_root), "new_source": str(new_root), "n_cells": len(rows),
            "fields": sorted({r["field"] for r in rows}), "sessions": touched,
            "feature_influence_until": tail, "influence_sessions_beyond_calendar": beyond,
            "influence_rule": "alpha158 lookback 60 + ema 5*span + label 5", "rows": rows}
