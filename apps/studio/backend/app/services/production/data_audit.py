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


def _read_bin(path: Path) -> tuple[int, np.ndarray] | None:
    if not path.exists() or path.stat().st_size < 8:
        return None
    arr = np.memmap(path, dtype="<f4", mode="r")
    return int(arr[0]), arr[1:]


def read_field_window(
    root: Path, code: str, field: str, idx_lo: int, idx_hi: int
) -> np.ndarray:
    """Values for calendar indices ``[idx_lo, idx_hi]``; NaN where absent."""
    out = np.full(idx_hi - idx_lo + 1, np.nan, dtype="float64")
    got = _read_bin(root / "features" / code.lower() / f"{field}.day.bin")
    if got is None:
        return out
    start, data = got
    lo = max(idx_lo, start)
    hi = min(idx_hi, start + len(data) - 1)
    if lo <= hi:
        out[lo - idx_lo : hi - idx_lo + 1] = np.asarray(data[lo - start : hi - start + 1], dtype="float64")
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
