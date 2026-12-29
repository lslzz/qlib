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
) -> dict[str, Any]:
    """Evaluate both preds on the same mature window and (date, instrument) sample."""
    from app.services.production.evaluate import evaluate_pred_frame

    evaluate = evaluate or evaluate_pred_frame
    out: dict[str, Any] = {"lookback_days": int(lookback_days), "skip_last": int(skip_last)}
    try:
        da, db = pred_dates(champion), pred_dates(challenger)
        champion, challenger = normalize_index(champion), normalize_index(challenger)
        cal = provider_calendar(cfg["paths"]["provider_uri"])
        if max(da[-1] if da else "", db[-1] if db else "") > cal[-1]:
            return {**out, "status": "pending", "reason": f"future_dates:after_{cal[-1]}"}
        common_dates = sorted(set(da) & set(db))
        if not_before:
            common_dates = [d for d in common_dates if d >= not_before]
        start, end, n = mature_window(cfg, common_dates, lookback_days=lookback_days, skip_last=skip_last,
                                      min_days=min_days, calendar=cal)
    except (InsufficientSample, ValueError) as e:
        return {**out, "status": "pending", "reason": f"insufficient_sample:{e}"}
    a, b = _slice(champion, start, end), _slice(challenger, start, end)
    common = a.index.intersection(b.index)
    coverage = {
        "champion": round(len(common) / max(len(a), 1), 4),
        "challenger": round(len(common) / max(len(b), 1), 4),
        "common_rows": int(len(common)),
        "champion_rows": int(len(a)),
        "challenger_rows": int(len(b)),
        "champion_dates": [da[0], da[-1]],
        "challenger_dates": [db[0], db[-1]],
    }
    out.update({"range": {"start": start, "end": end, "n_days": n}, "coverage": coverage})
    if min(coverage["champion"], coverage["challenger"]) < float(min_coverage):
        return {**out, "status": "pending", "reason": f"coverage_below_{min_coverage}:{coverage}"}
    out["champion"] = evaluate(cfg, a.loc[common], start=start, end=end)
    out["challenger"] = evaluate(cfg, b.loc[common], start=start, end=end)
    out["status"] = "ok"
    lab = out["champion"].get("sample") if isinstance(out["champion"], dict) else None
    if lab:
        coverage["labeled_rows"] = lab["labeled_rows"]
        coverage["label_coverage"] = lab["label_coverage"]
        coverage["universe_coverage"] = lab.get("universe_coverage")
    return out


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
