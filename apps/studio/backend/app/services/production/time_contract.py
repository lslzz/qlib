"""Strict label-availability contract for every train/valid/test split.

A sample on session ``i`` whose label looks ``L`` sessions ahead may only sit in a
segment that ends before the next segment's first session ``s`` when ``i + L < s``,
i.e. its effective end is ``min(requested_end, s - L - 1)``. Offsets are counted in
provider trading sessions, never natural days. Every adjacent pair is checked
(train->valid, valid->test, each rolling window), not only the test boundary.
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

PROTOCOL = "strict_label_v1"
SEGMENT_ORDER = ("train", "valid", "test")

_REF = re.compile(r"Ref\(\s*([^,()]+)\s*,\s*(-?\d+)\s*\)")


class TimeContractError(ValueError):
    pass


def label_future_offsets(expression: str) -> tuple[int, int]:
    """Return ``(entry_offset, max_future_offset)`` in sessions for a label expression.

    Only flat ``Ref(<field>, -n)`` look-aheads are understood; nested Refs are rejected
    rather than guessed, since their offsets add up.
    """
    expr = str(expression)
    refs = _REF.findall(expr)
    if expr.count("Ref(") != len(refs):
        raise TimeContractError(f"unsupported (nested) Ref in label: {expr}")
    futures = [-int(n) for _, n in refs if int(n) < 0]
    if not futures:
        raise TimeContractError(f"label has no future reference: {expr}")
    return min(futures), max(futures)


def strict_trunc_days(expression: str) -> int:
    """``days`` for qlib ``TimeAdjuster.truncate`` so that ``i + L < s`` holds."""
    return label_future_offsets(expression)[1] + 1


def provider_calendar(provider_uri: str | Path) -> list[str]:
    path = Path(provider_uri) / "calendars" / "day.txt"
    if not path.is_file():
        raise TimeContractError(f"missing provider calendar: {path}")
    return [x.strip() for x in path.read_text(encoding="utf-8").split() if x.strip()]


def _day(x: Any) -> str | None:
    if x is None or (isinstance(x, str) and x.strip().lower() in {"", "none", "null"}):
        return None
    return str(pd.Timestamp(x).date())


class _Cal:
    def __init__(self, days: Sequence[str]):
        if not days:
            raise TimeContractError("empty trading calendar")
        self.days = list(days)

    def on_or_after(self, d: str) -> int:
        i = bisect.bisect_left(self.days, d)
        if i >= len(self.days):
            raise TimeContractError(f"{d} is after the calendar end {self.days[-1]}")
        return i

    def on_or_before(self, d: str) -> int:
        i = bisect.bisect_right(self.days, d) - 1
        if i < 0:
            raise TimeContractError(f"{d} is before the calendar start {self.days[0]}")
        return i


def _ordered(segments: Mapping[str, Any], order: Sequence[str]) -> list[tuple[str, str | None, str | None]]:
    out = []
    for k in order:
        if k not in segments:
            continue
        seg = segments[k]
        start, end = (seg[0], seg[1]) if isinstance(seg, (list, tuple)) else (seg, None)
        out.append((k, _day(start), _day(end)))
    return out


def strict_segments(
    calendar: Sequence[str],
    segments: Mapping[str, Any],
    *,
    max_future: int,
    order: Sequence[str] = SEGMENT_ORDER,
) -> dict[str, Any]:
    """Trim every non-final segment to end ``max_future + 1`` sessions before the next start.

    Returns requested/effective segments (ISO dates) and per-segment removed sessions.
    Raises when a segment becomes empty instead of silently widening another one.
    """
    cal = _Cal(calendar)
    segs = _ordered(segments, order)
    requested = {k: [s, e] for k, s, e in segs}
    effective: dict[str, list[str | None]] = {}
    removed: dict[str, int] = {}
    for pos, (k, start, end) in enumerate(segs):
        if start is None:
            raise TimeContractError(f"segment {k} has no start")
        s_idx = cal.on_or_after(start)
        if pos == len(segs) - 1:
            effective[k] = [cal.days[s_idx], end]
            removed[k] = 0
            continue
        next_start = segs[pos + 1][1]
        if next_start is None:
            raise TimeContractError(f"segment {segs[pos + 1][0]} has no start")
        nxt = cal.on_or_after(next_start)
        req_end = cal.on_or_before(end) if end is not None else nxt - 1
        eff_end = min(req_end, nxt - max_future - 1)
        if eff_end < s_idx:
            raise TimeContractError(
                f"segment {k} [{start}, {end}] is empty after keeping {max_future + 1} sessions "
                f"before {segs[pos + 1][0]} starts {cal.days[nxt]}"
            )
        effective[k] = [cal.days[s_idx], cal.days[eff_end]]
        removed[k] = max(0, req_end - eff_end)
    return {
        "protocol": PROTOCOL,
        "max_future_sessions": int(max_future),
        "trunc_days": int(max_future) + 1,
        "requested": requested,
        "effective": effective,
        "removed_sessions": removed,
    }


def violations(
    calendar: Sequence[str],
    segments: Mapping[str, Any],
    *,
    max_future: int,
    order: Sequence[str] = SEGMENT_ORDER,
) -> list[str]:
    """Every adjacent pair where a label of the earlier segment reaches the next one."""
    cal = _Cal(calendar)
    segs = _ordered(segments, order)
    bad = []
    for (k, start, end), (k2, start2, _) in zip(segs, segs[1:]):
        if start is None or end is None or start2 is None:
            bad.append(f"{k}->{k2}: open boundary {end!r}/{start2!r}")
            continue
        last, first_next = cal.on_or_before(end), cal.on_or_after(start2)
        if cal.on_or_after(start) > last:
            bad.append(f"{k}: empty segment [{start}, {end}]")
        if last + max_future >= first_next:
            bad.append(
                f"{k}->{k2}: label of {cal.days[last]} needs session +{max_future}, "
                f"next segment starts {cal.days[first_next]}"
            )
    return bad


def assert_strict(calendar: Sequence[str], segments: Mapping[str, Any], *, max_future: int,
                  order: Sequence[str] = SEGMENT_ORDER, where: str = "") -> None:
    bad = violations(calendar, segments, max_future=max_future, order=order)
    if bad:
        raise TimeContractError(f"label leakage{f' in {where}' if where else ''}: " + "; ".join(bad))


def enforce_tasks_strict(
    calendar: Sequence[str], tasks: Sequence[dict[str, Any]], *, max_future: int
) -> dict[str, Any]:
    """Trim generated qlib task segments in place (official ``trunc_days`` only guards the
    test boundary, one session short of ``i + L < s``), then re-check every task."""
    removed_total: dict[str, int] = {}
    for i, t in enumerate(tasks):
        segs = t["dataset"]["kwargs"]["segments"]
        order = [k for k in SEGMENT_ORDER if k in segs]
        c = strict_segments(calendar, segs, max_future=max_future, order=order)
        for k in order:
            eff = c["effective"][k]
            segs[k] = tuple(pd.Timestamp(x) if x is not None else None for x in eff)
            removed_total[k] = removed_total.get(k, 0) + c["removed_sessions"][k]
        assert_strict(calendar, segs, max_future=max_future, order=order, where=f"task[{i}]")
        handler = t["dataset"]["kwargs"].get("handler")
        hk = handler.get("kwargs") if isinstance(handler, dict) else None
        if hk and "train" in segs and hk.get("fit_end_time") is not None and \
                pd.Timestamp(hk["fit_end_time"]) > segs["train"][1]:
            hk["fit_end_time"] = segs["train"][1]
    return {
        "protocol": PROTOCOL,
        "max_future_sessions": int(max_future),
        "n_tasks": len(tasks),
        "removed_sessions_total": removed_total,
    }


def assert_tasks_strict(calendar: Sequence[str], tasks: Sequence[Mapping[str, Any]], *, max_future: int) -> int:
    """Check the generated qlib tasks (DatasetH ``segments``); returns how many were checked."""
    for i, t in enumerate(tasks):
        segs = t["dataset"]["kwargs"]["segments"]
        assert_strict(calendar, segs, max_future=max_future, where=f"task[{i}]")
    return len(tasks)


def exchange_calendar(cfg: Mapping[str, Any]) -> tuple[list[str], str]:
    """Sessions known ahead of the data, with their source.

    ``data.exchange_calendar`` (a file outside the provider) wins; otherwise the
    provider's forward calendar is used. ``day.txt`` alone never defines the
    future, so the result carries only what the chosen file lists.
    """
    ext = (cfg.get("data") or {}).get("exchange_calendar")
    uri = (cfg.get("paths") or {}).get("provider_uri")
    for path, src in ((ext, "exchange_calendar"), (Path(uri, "calendars", "day_future.txt") if uri else None,
                                                    "day_future")):
        if path and Path(path).is_file():
            days = Path(path).read_text(encoding="utf-8").split()
            if days:
                return days, src
    return [], "unknown"


def next_session(days: Sequence[str], day: str, n: int = 1) -> str | None:
    i = bisect.bisect_right(days, day) + n - 1
    return days[i] if 0 <= i < len(days) else None


def task_manifest(calendar: Sequence[str], tasks: Sequence[Mapping[str, Any]], *, label: str,
                  identity: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Per-task effective endpoints, label availability and fit cutoff, all checked."""
    import hashlib
    import json

    _, far = label_future_offsets(label)
    cal = _Cal(calendar)
    rows = []
    for i, t in enumerate(tasks):
        kw = t["dataset"]["kwargs"]
        segs = kw["segments"]
        assert_strict(calendar, segs, max_future=far, where=f"task[{i}]")
        h = kw.get("handler")
        hk = (h.get("kwargs") or {}) if isinstance(h, Mapping) else {}
        fit_end = _day(hk.get("fit_end_time"))
        train_end = _day(segs["train"][1]) if "train" in segs else None
        if fit_end and train_end and fit_end > train_end:
            raise TimeContractError(f"task[{i}]: processors fit to {fit_end}, after train end {train_end}")
        eff = {k: [_day(s), _day(e)] for k, s, e in _ordered(segs, SEGMENT_ORDER)}
        avail = {}
        for k, (_, e) in eff.items():
            if e:
                j = cal.on_or_before(e) + far
                avail[k] = cal.days[j] if j < len(cal.days) else None
        rows.append({"task": i, "effective": eff, "label_available_on": avail, "fit_end": fit_end})
    body = {"protocol": PROTOCOL, "label": label, "tasks": rows, **(identity or {})}
    body["cache_key"] = hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()[:20]
    return body
