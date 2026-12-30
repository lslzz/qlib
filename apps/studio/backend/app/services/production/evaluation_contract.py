"""Shared comparison protocol for gates, weight adaptation and reports.

Every comparison uses only *mature* labels (label look-ahead ``L`` sessions has
closed on the provider calendar), a common window and the common (date,
instrument) sample of both sides with disclosed coverage. Missing or thin
evidence is reported as ``pending`` instead of being read as a win.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from app.services.production.time_contract import label_future_offsets, provider_calendar

DEFAULT_MIN_DAYS = 10
DEFAULT_MIN_COVERAGE = 0.9


class InsufficientSample(ValueError):
    """Not enough mature, comparable samples to evaluate."""


def normalize_index(obj):
    """(datetime naive, INSTRUMENT upper) order regardless of the producer's layout."""
    idx = obj.index
    if not isinstance(idx, pd.MultiIndex) or set(idx.names) != {"datetime", "instrument"}:
        raise ValueError("needs a (datetime, instrument) MultiIndex")
    dt = pd.DatetimeIndex(idx.get_level_values("datetime"))
    inst = pd.Index(idx.get_level_values("instrument"))
    needs = list(idx.names) != ["datetime", "instrument"] or dt.tz is not None
    if not needs and isinstance(idx, pd.MultiIndex):
        codes = pd.Index(idx.levels[1])
        needs = not codes.equals(codes.astype(str).str.upper())
    if not needs:
        return obj
    if dt.tz is not None:
        dt = dt.tz_convert("Asia/Shanghai").tz_localize(None)
    obj = obj.copy()
    obj.index = pd.MultiIndex.from_arrays([dt, pd.Index(inst.astype(str).str.upper())],
                                          names=["datetime", "instrument"])
    if obj.index.duplicated().any():
        raise ValueError("duplicate (datetime, instrument) keys after normalization")
    return obj


def threshold(conf: Mapping[str, Any], key: str, default: float) -> float:
    """Config number where an explicit 0 stays 0 (``x or default`` would drop it)."""
    v = conf.get(key)
    return float(default) if v is None else float(v)


def label_horizon(cfg: Mapping[str, Any]) -> int:
    return label_future_offsets(cfg["label"]["expression"])[1]


def last_mature_date(cfg: Mapping[str, Any], calendar: Sequence[str] | None = None) -> str:
    """Latest date whose label is fully observable on the provider calendar."""
    cal = list(calendar) if calendar is not None else provider_calendar(cfg["paths"]["provider_uri"])
    horizon = label_horizon(cfg)
    if len(cal) <= horizon:
        raise InsufficientSample(f"calendar has {len(cal)} sessions, label needs {horizon} ahead")
    return cal[-1 - horizon]


def pred_dates(pred: pd.DataFrame) -> list[str]:
    if not (isinstance(pred.index, pd.MultiIndex) and "datetime" in (pred.index.names or [])):
        raise ValueError("pred needs a MultiIndex with a datetime level")
    if pred.index.duplicated().any():
        raise ValueError("pred has duplicate (datetime, instrument) keys")
    return sorted({str(pd.Timestamp(d).date()) for d in pred.index.get_level_values("datetime").unique()})


def assert_purged(cfg: Mapping[str, Any], sel_end: str, val_start: str,
                  calendar: Sequence[str] | None = None) -> int:
    """Selection labels must close before the validation window opens."""
    cal = list(calendar) if calendar is not None else provider_calendar(cfg["paths"]["provider_uri"])
    if sel_end not in cal or val_start not in cal:
        raise ValueError("window bounds are not provider sessions")
    gap = cal.index(val_start) - cal.index(sel_end) - 1
    if gap < label_horizon(cfg):
        raise ValueError(f"purge gap {gap} < label horizon {label_horizon(cfg)}")
    return gap


def selection_skip(cfg: Mapping[str, Any], validation_days: int) -> int:
    """Mature dates to hold out after a selection window: purge gap plus validation."""
    return int(validation_days) + label_horizon(cfg)


def mature_window(
    cfg: Mapping[str, Any],
    dates: Sequence[str],
    *,
    lookback_days: int,
    skip_last: int = 0,
    min_days: int | None = None,
    calendar: Sequence[str] | None = None,
) -> tuple[str, str, int]:
    """Last ``lookback_days`` mature dates, after dropping the newest ``skip_last``.

    ``skip_last`` reserves later mature dates (e.g. a validation window) so the
    returned window can be used for selection without touching them.
    """
    cutoff = last_mature_date(cfg, calendar)
    mature = [d for d in sorted(dates) if d <= cutoff]
    if skip_last:
        mature = mature[: max(0, len(mature) - int(skip_last))]
    need = int(min_days if min_days is not None else min(DEFAULT_MIN_DAYS, lookback_days))
    window = mature[-int(lookback_days):]
    if len(window) < max(need, 1):
        raise InsufficientSample(
            f"{len(window)} mature dates (<= {cutoff}, skip_last={skip_last}); need {need}"
        )
    return window[0], window[-1], len(window)


def _slice(pred: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    dts = pred.index.get_level_values("datetime")
    return pred.loc[(dts >= pd.Timestamp(start)) & (dts <= pd.Timestamp(end))]


def planned_sessions(cfg: Mapping[str, Any], cal: Sequence[str], *, lookback_days: int, end: str | None = None,
                     start: str | None = None) -> list[str]:
    """Consecutive mature provider sessions; membership never depends on either prediction."""
    cutoff = last_mature_date(cfg, cal)
    stop = min(end or cutoff, cutoff)
    days = [d for d in cal if d <= stop and (start is None or d >= start)]
    return days if start is not None and end is not None else (days[:lookback_days] if start else days[-lookback_days:])


def _rate_block(rows: list[dict[str, Any]], num: str, den: str, floor: float | None = None) -> dict[str, Any]:
    a, b = sum(r[num] for r in rows), sum(r[den] for r in rows)
    daily = {r["session"]: r[num] / r[den] for r in rows if r[den]}
    vals = np.array(list(daily.values()), dtype=float)
    out = {"num": a, "den": b, "value": a / b if b else None,
           "undefined_days": [r["session"] for r in rows if not r[den]],
           "min": float(vals.min()) if len(vals) else None,
           "p10": float(np.percentile(vals, 10)) if len(vals) else None,
           "median": float(np.median(vals)) if len(vals) else None}
    if not b:
        out["undefined"] = f"zero_denominator:{den}"
    if floor is not None:
        out["below_floor"] = [d for d, v in daily.items() if v < floor]
    return out


def _frame(pred):
    if isinstance(pred, pd.Series):
        return pred.to_frame(name="score")
    return pred


def compare_on_common_sample(
    cfg: Mapping[str, Any],
    champion: pd.DataFrame,
    challenger: pd.DataFrame,
    *,
    lookback_days: int,
    skip_last: int = 0,
    min_coverage: float = DEFAULT_MIN_COVERAGE,
    evaluate=None,
    not_before: str | None = None,
    min_days: int | None = None,
    window: tuple[str, str] | None = None,
    diagnostics: bool = False,
    topk: int = 10,
) -> dict[str, Any]:
    """Compare two signals over one fixed list of mature sessions on the execution scope.

    Coverage is measured on finite scores inside the day's eligibility E.
    ``window`` pins (start, end) so a frozen comparison does not slide.
    """
    from app.services.production import evaluate as ev

    stub = evaluate or (ev.evaluate_pred_frame if ev.evaluate_pred_frame is not ev._REAL_EVALUATE else None)
    out: dict[str, Any] = {"lookback_days": int(lookback_days), "skip_last": int(skip_last),
                           "protocol": ev.EVAL_PROTOCOL}
    try:
        champion, challenger = _frame(champion), _frame(challenger)
        da, db = pred_dates(champion), pred_dates(challenger)
        champion, challenger = ev._plain(normalize_index(champion)), ev._plain(normalize_index(challenger))
        cal = provider_calendar(cfg["paths"]["provider_uri"])
        if max(da[-1] if da else "", db[-1] if db else "") > cal[-1]:
            return {**out, "status": "pending", "reason": f"future_dates:after_{cal[-1]}"}
        common_dates = sorted(set(da) & set(db))
        if not_before:
            common_dates = [d for d in common_dates if d >= not_before]
        if window is not None:
            sessions = planned_sessions(cfg, cal, lookback_days=lookback_days, start=window[0], end=window[1])
            need = int(min_days if min_days is not None else min(DEFAULT_MIN_DAYS, lookback_days))
            if len(sessions) < max(need, 1):
                raise InsufficientSample(f"{len(sessions)} mature sessions in {window}; need {need}")
            if sessions[-1] < window[1]:
                raise InsufficientSample(f"window ends {window[1]} but maturity reaches {sessions[-1]}")
        else:
            cutoff = last_mature_date(cfg, cal)
            mature = [d for d in common_dates if d <= cutoff]
            if not mature:
                raise InsufficientSample(f"no common mature session on or before {cutoff}")
            span = [d for d in cal if mature[0] <= d <= mature[-1]]
            start, end, _ = mature_window(cfg, span, lookback_days=lookback_days, skip_last=skip_last,
                                          min_days=min_days, calendar=cal)
            sessions = [d for d in span if start <= d <= end]
    except (InsufficientSample, ValueError) as e:
        return {**out, "status": "pending", "reason": f"insufficient_sample:{e}"}
    start, end = sessions[0], sessions[-1]
    a, b = _slice(champion, start, end), _slice(challenger, start, end)
    from app.services.production.universe import ExecutionScope

    scope = ExecutionScope.from_cfg(cfg)
    if stub is not None and not scope.verified:
        # An injected evaluator without membership has no board semantics of its own.
        E = a.index.union(b.index)
        desc = {**scope.describe(), "basis": "observed_cross_section"}
    else:
        E, desc = ev.eligibility(cfg, sessions, [a, b], scope)
    p = ev.paired_sample(a, b, E)
    nE, nA, nB, nC = len(E), len(p["a"]), len(p["b"]), len(p["C"])
    both_days = sorted(set(ev._per_day(p["C"])))
    coverage: dict[str, Any] = {
        "expected": nE,
        "champion_rows": nA, "challenger_rows": nB, "common_rows": nC,
        "champion": ev.ratio(nC, nA) or 0.0,
        "challenger": ev.ratio(nC, nB) or 0.0,
        "champion_of_expected": ev.ratio(nA, nE), "challenger_of_expected": ev.ratio(nB, nE),
        "common_of_expected": ev.ratio(nC, nE),
        "champion_outside": int(len(p["a_out"])), "challenger_outside": int(len(p["b_out"])),
        "champion_nonfinite": int(len(a) - nA - len(p["a_out"])),
        "challenger_nonfinite": int(len(b) - nB - len(p["b_out"])),
        "champion_dates": [da[0], da[-1]] if da else [], "challenger_dates": [db[0], db[-1]] if db else [],
        "missing_sessions": [d for d in sessions if d not in set(both_days)],
    }
    out.update({"range": {"start": start, "end": end, "n_days": len(sessions)}, "coverage": coverage,
                "scope": desc})
    floor = float(min_coverage)
    checked = [coverage["champion"], coverage["challenger"]]
    if desc.get("basis") == "point_in_time_membership":
        checked += [coverage["champion_of_expected"] or 0.0, coverage["challenger_of_expected"] or 0.0]
    thin = min(checked) < floor
    if stub is not None:
        if thin:
            return {**out, "status": "pending", "reason": f"coverage_below_{min_coverage}:{coverage}"}
        out["champion"] = stub(cfg, a.loc[p["C"]], start=start, end=end)
        out["challenger"] = stub(cfg, b.loc[p["C"]], start=start, end=end)
        out["status"] = "ok"
        out["evidence"] = "injected_evaluator"
        lab = out["champion"].get("sample") if isinstance(out["champion"], dict) else None
        if lab:
            coverage["labeled_rows"] = lab["labeled_rows"]
            coverage["label_coverage"] = lab["label_coverage"]
            coverage["universe_coverage"] = lab.get("universe_coverage")
        return out
    try:
        r = ev.evaluate_pair(cfg, a, b, sessions, topk=topk, scope=scope, diagnostics=diagnostics and not thin)
    except ev.LabelUnavailable as e:
        return {**out, "status": "pending", "reason": str(e), "retryable": True}
    rows = r["days"]
    y = sum(x["mature_labeled"] for x in rows)
    coverage.update(labeled_rows=y, label_coverage=ev.ratio(y, nC), universe_coverage=ev.ratio(nC, nE))
    rates = {"A/E": _rate_block(rows, "finite_base", "expected", floor),
             "B/E": _rate_block(rows, "finite_candidate", "expected", floor),
             "C/E": _rate_block(rows, "finite_both", "expected", floor),
             "C/A": _rate_block(rows, "finite_both", "finite_base", floor),
             "C/B": _rate_block(rows, "finite_both", "finite_candidate", floor),
             "Y/C": _rate_block(rows, "mature_labeled", "finite_both")}
    valid = sum(x["ic_valid"] for x in rows)
    acct = {"planned": len(sessions) if window else int(lookback_days), "mature": len(sessions),
            "both_scored": len(both_days), "ic_valid": valid,
            "rank_ic_valid": sum(bool(x["rank_ic_valid"]) for x in rows),
            "lost": len(sessions) - valid}
    loss: dict[str, int] = {}
    for x in rows:
        for why in x["reason_codes"]:
            loss[why] = loss.get(why, 0) + 1
    acct["reasons"] = loss
    out.update(rates=rates, sessions=acct, days=rows, topk_paired=r["topk_paired"])
    if "diagnostics" in r:
        out["diagnostics"] = r["diagnostics"]
    if thin:
        brief = {k: coverage[k] for k in ("champion", "challenger", "champion_of_expected", "challenger_of_expected")}
        return {**out, "status": "pending", "reason": f"coverage_below_{min_coverage}:{brief}"}
    need_valid = int(min_days if min_days is not None else min(DEFAULT_MIN_DAYS, lookback_days))
    out["champion"], out["challenger"] = r["base"], r["candidate"]
    if valid < need_valid:
        return {**out, "status": "pending", "reason": f"insufficient_sample:{valid}_valid_days_need_{need_valid}"}
    out["status"] = "ok"
    return out


def check_weights(weights: Mapping[str, float], *, min_weight: float, max_weight: float,
                  members: Sequence[str] | None = None) -> list[str]:
    """Problems that make stored weights unusable under the configured bounds."""
    bad = []
    if members is not None and set(weights) != set(members):
        bad.append("members_mismatch")
    vals = [float(v) for v in weights.values()]
    if not vals or not all(np.isfinite(vals)):
        return [*bad, "non_finite"]
    tol = 1e-5
    if min(vals) < 0:
        bad.append("negative")
    if abs(sum(vals) - 1.0) > tol * max(len(vals), 1):
        bad.append("sum_not_one")
    if len(vals) > 1 and (min(vals) < min_weight - tol or max(vals) > max_weight + tol):
        bad.append("out_of_bounds")
    return bad


def capped_weights(
    scores: Mapping[str, float], *, temperature: float, min_weight: float, max_weight: float
) -> dict[str, float]:
    """Softmax of non-negative scores projected exactly onto {lo <= w <= hi, sum w = 1}.

    Raises when the bounds are infeasible for this member count instead of
    returning weights that silently break them.
    """
    names = list(scores)
    n = len(names)
    lo, hi = float(min_weight), float(max_weight)
    if n == 0:
        raise ValueError("no members to weight")
    if not (0.0 <= lo <= hi) or n * lo > 1.0 + 1e-12 or n * hi < 1.0 - 1e-12:
        raise ValueError(f"weight bounds [{lo}, {hi}] infeasible for {n} members")
    x = np.array([max(float(scores[k]), 0.0) for k in names], dtype=float)
    if not np.all(np.isfinite(x)):
        raise ValueError(f"non-finite member scores: {dict(scores)}")
    t = max(float(temperature), 1e-6)
    z = np.exp((x - x.max()) / t)
    v = z / z.sum()
    lo_tau, hi_tau = float(v.min() - hi - 1.0), float(v.max() - lo + 1.0)
    for _ in range(200):
        tau = 0.5 * (lo_tau + hi_tau)
        if np.clip(v - tau, lo, hi).sum() > 1.0:
            lo_tau = tau
        else:
            hi_tau = tau
    w = np.clip(v - 0.5 * (lo_tau + hi_tau), lo, hi)
    w = w / w.sum()
    if np.any(w < lo - 1e-6) or np.any(w > hi + 1e-6) or abs(w.sum() - 1.0) > 1e-9:
        raise ValueError(f"weight projection failed: {w}")
    return {k: round(float(val), 6) for k, val in zip(names, w)}
