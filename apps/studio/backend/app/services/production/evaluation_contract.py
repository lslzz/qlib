"""Shared comparison protocol for gates, weight adaptation and reports.

Every comparison uses only *mature* labels (label look-ahead ``L`` sessions has
closed on the provider calendar), a common window and the common (date,
instrument) sample of both sides with disclosed coverage. Missing or thin
evidence is reported as ``pending`` instead of being read as a win.
"""

from __future__ import annotations

import hashlib
import json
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


def frozen_eligibility(sessions: Sequence[str], membership: Mapping[str, Sequence[str]]) -> pd.MultiIndex:
    """E exactly as recorded; a session absent from the record is an error, an empty list is E=0."""
    days, who = [], []
    for d in sessions:
        if d not in membership or membership[d] is None:
            raise ValueError(f"frozen membership lacks {d}")
        names = sorted(str(x).upper() for x in membership[d])
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate frozen members on {d}")
        days += [d] * len(names)
        who += names
    return pd.MultiIndex.from_arrays([pd.DatetimeIndex(days), pd.Index(who, dtype=object)],
                                     names=["datetime", "instrument"])


def membership_digest(membership: Mapping[str, Sequence[str]]) -> str:
    body = [[d, sorted(str(x).upper() for x in membership[d])] for d in sorted(membership)]
    return hashlib.sha256(json.dumps(body).encode()).hexdigest()[:12]


def sample_mismatch(sessions: Sequence[str], E: pd.MultiIndex, p: Mapping[str, Any], label: pd.Series,
                    r: Mapping[str, Any]) -> str | None:
    """First disagreement between the resolved sample, the daily rows and the side summaries."""
    from app.services.production import evaluate as ev

    rows = r.get("days") or []
    if [x.get("session") for x in rows] != list(sessions):
        return "sessions"
    y = label.reindex(p["C"])
    y = y[np.isfinite(y.to_numpy(dtype=float))]
    parts = (("E", "expected", E), ("A", "finite_base", p["a"].index), ("B", "finite_candidate", p["b"].index),
             ("C", "finite_both", p["C"]), ("Y", "mature_labeled", y.index))
    for name, key, idx in parts:
        per = ev._per_day(idx)
        if sum(x[key] for x in rows) != len(idx):
            return f"{name}:{len(idx)}!={sum(x[key] for x in rows)}"
        for x in rows:
            if x[key] != per.get(x["session"], 0):
                return f"{name}@{x['session']}"
    for side, n in (("base", len(p["a"])), ("candidate", len(p["b"]))):
        s = (r.get(side) or {}).get("sample") or {}
        for name, key, want in (("E", "universe_rows", len(E)), ("A" if side == "base" else "B", "rows_in_universe", n),
                                ("Y", "labeled_rows", len(y))):
            if s.get(key) != want:
                return f"{name}:{side}.{key}"
    return None


COVERAGE_PROTOCOL = "common_coverage_v1"
_COUNTS = {"E": "expected", "A": "finite_base", "B": "finite_candidate", "C": "finite_both", "Y": "mature_labeled"}
# C/E leads so that a shared shortfall is reported against the expected pool.
SCORE_RATIOS = ("C/E", "A/E", "B/E", "C/A", "C/B")


def coverage_rule(stage: str, min_coverage: float = DEFAULT_MIN_COVERAGE, *, min_valid_days: int = 0,
                  max_missing_days: int | None = 0, min_label_coverage: float | None = None,
                  label_scope: str = "aggregate", daily: bool = True) -> dict[str, Any]:
    """Registrable coverage rule of one stage. ``max_missing_days=None`` keeps gaps in the totals."""
    return {"protocol": COVERAGE_PROTOCOL, "stage": stage, "min_coverage": float(min_coverage),
            "daily": bool(daily), "max_missing_days": None if max_missing_days is None else int(max_missing_days),
            "min_valid_days": int(min_valid_days),
            "min_label_coverage": None if min_label_coverage is None else float(min_label_coverage),
            "label_scope": label_scope}


def _trigger(ratio: str, scope: str, num: int, den: int, floor: float | None, sessions: Sequence[str] = (),
             reason: str | None = None) -> dict[str, Any]:
    return {"ratio": ratio, "scope": scope, "num": num, "den": den, "value": num / den if den else None,
            "threshold": floor, "session": sessions[0] if sessions else None, "sessions": list(sessions),
            "reason": reason}


def judge_coverage(rows: Sequence[Mapping[str, Any]], planned: Sequence[str], rule: Mapping[str, Any], *,
                   unpaired: Sequence[str] = (), labels: bool = True) -> dict[str, Any]:
    """Single coverage verdict over the full list of planned sessions.

    A session without a known pool is undefined and never passes. Sessions lacking either side
    spend the registered budget and stay in the table; ratios use the remaining sessions.
    """
    by = {r["session"]: r for r in rows}
    skip = set(unpaired)
    floor, budget = float(rule["min_coverage"]), rule.get("max_missing_days")
    table, used, undefined, missing, lost = [], [], [], [], []
    losses: dict[str, int] = {}
    for d in planned:
        r = by.get(d)
        n = {k: int((r or {}).get(v) or 0) for k, v in _COUNTS.items()}
        why = list((r or {}).get("reason_codes") or ([] if r is not None else ["row_absent"]))
        if d in skip:
            why = ["unpaired", *why]
        for w in why:
            losses[w] = losses.get(w, 0) + 1
        valid = bool(r is not None and d not in skip and r.get("ic_valid", n["C"] > 0))
        if r is not None and not n["E"]:
            state = "undefined"
            undefined.append(d)
        elif r is None or d in skip or not n["C"]:
            state = "missing"
            missing.append(d)
            if budget is None and r is not None and d not in skip:
                used.append((d, n))
        else:
            state = "scored" if valid else "no_ic"
            used.append((d, n))
        if not valid:
            lost.append(d)
        table.append({"session": d, "state": state, **n, "ic_valid": valid, "reasons": why})

    tot = {k: sum(n[k] for _, n in used) for k in _COUNTS}
    names = (*SCORE_RATIOS, "Y/C") if labels else SCORE_RATIOS
    rates = {}
    for name in names:
        a, b = name.split("/")
        rates[name] = {"num": tot[a], "den": tot[b], "value": tot[a] / tot[b] if tot[b] else None,
                       "undefined": None if tot[b] else f"zero_denominator:{_COUNTS[b]}"}

    def check(name: str, lim: float, daily: bool) -> dict[str, Any] | None:
        a, b = name.split("/")
        low = [(d, n) for d, n in used if n[b] and n[a] / n[b] < lim]
        days = [d for d, _ in low]
        if tot[b] and tot[a] / tot[b] < lim:
            return _trigger(name, "aggregate", tot[a], tot[b], lim, days, "below_threshold")
        if daily and low:
            d, n = min(low, key=lambda x: (x[1][a] / x[1][b], x[0]))
            return {**_trigger(name, "daily", n[a], n[b], lim, days, "below_threshold"), "session": d}
        return None

    def headline(name: str, lim: float | None) -> dict[str, Any]:
        a, b = name.split("/")
        return _trigger(name, "aggregate", tot[a], tot[b], lim)

    score = None
    if undefined:
        score = _trigger("C/E", "daily", 0, 0, floor, undefined, "empty_scope")
    else:
        score = next((t for name in SCORE_RATIOS if (t := check(name, floor, rule["daily"]))), None)
        if score is None and not tot["C"]:
            score = _trigger("C/E", "aggregate", 0, tot["E"], floor, missing, "no_common_sample")
    gap = None
    if budget is not None and len(missing) > budget:
        gap = {**_trigger("missing_days", "aggregate", len(missing), len(planned), budget, missing,
                          "over_missing_budget"), "value": len(missing)}
    lab_floor = rule.get("min_label_coverage")
    lab = check("Y/C", lab_floor, rule.get("label_scope") == "daily") if labels and lab_floor is not None else None
    valid = len(planned) - len(lost)
    need = int(rule.get("min_valid_days") or 0)
    short = None
    if valid < need:
        short = {**_trigger("valid_days", "aggregate", valid, len(planned), need, lost, "too_few_valid_days"),
                 "value": valid}
    found = {"missing": gap, "coverage": score, "labels": lab, "valid_days": short}
    trigger = next((t for t in found.values() if t), None)
    return {"protocol": COVERAGE_PROTOCOL, "rule": dict(rule), "passed": trigger is None,
            "trigger": trigger or headline("C/E", floor), "violations": {k: v for k, v in found.items() if v},
            "coverage": score or headline("C/E", floor),
            "labels": (lab or headline("Y/C", lab_floor)) if labels else None,
            "planned": len(planned), "valid_days": valid, "missing": missing, "undefined": undefined,
            "losses": losses, "rates": rates, "table": table}


def _count_rows(sessions, E, p) -> list[dict[str, Any]]:
    from app.services.production import evaluate as ev

    per = {k: ev._per_day(i) for k, i in (("expected", E), ("finite_base", p["a"].index),
                                          ("finite_candidate", p["b"].index), ("finite_both", p["C"]))}
    return [{"session": d, **{k: v.get(d, 0) for k, v in per.items()}} for d in sessions]


def _coverage_reason(chk: Mapping[str, Any], min_coverage: float) -> str:
    t = chk["trigger"]
    if t["ratio"] == "valid_days":
        return f"insufficient_sample:{t['value']}_valid_days_need_{t['threshold']}"
    head = f"coverage_below_{t['threshold'] if t['ratio'] == 'Y/C' else min_coverage}"
    if t["ratio"] == "missing_days":
        return f"insufficient_sample:{t['value']}_missing_days_over_{t['threshold']}:{t['session']}"
    at = f"@{t['session']}" if t["scope"] == "daily" else ""
    return f"{head}:{t['ratio']}={t['num']}/{t['den']}{at}:{t['reason']}"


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
    membership: Mapping[str, Sequence[str]] | None = None,
    label: pd.Series | None = None,
    sessions: Sequence[str] | None = None,
    frozen_scope: Mapping[str, Any] | None = None,
    rule: Mapping[str, Any] | None = None,
    unpaired: Sequence[str] = (),
) -> dict[str, Any]:
    """Compare two signals over one fixed list of mature sessions on the execution scope.

    Coverage is measured on finite scores inside the day's eligibility E.
    ``window`` pins (start, end) so a frozen comparison does not slide.
    With ``membership`` the inputs are frozen: sessions, E, labels and scope come from the
    caller and neither the live calendar nor live membership is consulted.
    """
    from app.services.production import evaluate as ev

    stub = evaluate or (ev.evaluate_pred_frame if ev.evaluate_pred_frame is not ev._REAL_EVALUATE else None)
    frozen = membership is not None
    out: dict[str, Any] = {"lookback_days": int(lookback_days), "skip_last": int(skip_last),
                           "protocol": ev.EVAL_PROTOCOL,
                           "input_source": "frozen_slice" if frozen else "live_provider"}
    given = sessions
    try:
        champion, challenger = _frame(champion), _frame(challenger)
        da, db = pred_dates(champion), pred_dates(challenger)
        champion, challenger = ev._plain(normalize_index(champion)), ev._plain(normalize_index(challenger))
        if frozen:
            sessions = [str(d) for d in given] if given is not None else sorted(
                d for d in membership if window is None or window[0] <= d <= window[1])
            if not sessions or sessions != sorted(set(sessions)):
                return {**out, "status": "invalid", "reason": "frozen_input:sessions"}
            if window is not None and (sessions[0], sessions[-1]) != tuple(window):
                return {**out, "status": "invalid", "reason": "frozen_input:window"}
            try:
                E = frozen_eligibility(sessions, membership)
            except ValueError as e:
                return {**out, "status": "invalid", "reason": f"frozen_input:{e}"}
            need = int(min_days if min_days is not None else min(DEFAULT_MIN_DAYS, lookback_days))
            if len(sessions) < max(need, 1):
                raise InsufficientSample(f"{len(sessions)} frozen sessions; need {need}")
        else:
            cal = provider_calendar(cfg["paths"]["provider_uri"])
        if not frozen and max(da[-1] if da else "", db[-1] if db else "") > cal[-1]:
            return {**out, "status": "pending", "reason": f"future_dates:after_{cal[-1]}"}
        common_dates = sorted(set(da) & set(db))
        if not_before:
            common_dates = [d for d in common_dates if d >= not_before]
        if frozen:
            pass
        elif window is not None:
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
    a, b = ev.on_sessions(_slice(champion, start, end), sessions), ev.on_sessions(_slice(challenger, start, end),
                                                                                   sessions)
    from app.services.production.universe import ExecutionScope, scopes

    scope, pools, frozen_label = None, None, None
    if frozen:
        meta = dict(frozen_scope or {})
        pools, frozen_label = meta.pop("pools", None), meta.pop("label", None)
        if not meta:
            # Only the configured rules identify a bare membership table; no live spans are read.
            rules = ExecutionScope(scopes(cfg)["execution_pool"], {}, dict(cfg)).describe()
            meta = {**rules, "membership_until": sessions[-1],
                    "membership_digest": membership_digest({d: membership[d] for d in sessions})}
        desc = {**meta, "basis": "frozen_slice"}
    else:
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
    need_valid = int(min_days if min_days is not None else min(DEFAULT_MIN_DAYS, lookback_days))
    if rule is None:
        rule = coverage_rule("generic", min_coverage, min_valid_days=need_valid, max_missing_days=None, daily=False)
    min_coverage = floor = float(rule["min_coverage"])
    counts = _count_rows(sessions, E, p)
    pre = judge_coverage(counts, sessions, {**rule, "min_valid_days": 0}, unpaired=unpaired, labels=False)
    thin = not pre["passed"]
    if stub is not None:
        out["coverage_check"] = pre
        if thin:
            return {**out, "status": "pending", "reason": _coverage_reason(pre, min_coverage)}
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
        if label is None:
            if frozen:
                return {**out, "status": "invalid", "reason": "frozen_input:labels_missing"}
            label = ev.load_labels(cfg, start, end)
        elif not isinstance(label, pd.Series) or not isinstance(label.index, pd.MultiIndex):
            return {**out, "status": "invalid", "reason": "frozen_input:labels_index"}
        r = ev.evaluate_pair(cfg, a, b, sessions, topk=topk, scope=scope, label=label,
                             diagnostics=diagnostics and not thin and not frozen,
                             prepared={"E": E, "scope": desc, "sample": p, "pools": pools, "label": frozen_label})
    except ev.LabelUnavailable as e:
        return {**out, "status": "pending", "reason": str(e), "retryable": True}
    bad = sample_mismatch(sessions, E, p, label, r)
    if bad:
        return {**out, "status": "invalid", "reason": f"sample_mismatch:{bad}"}
    rows = r["days"]
    out["label_digest"] = ev.label_digest(label.reindex(E))
    y = sum(x["mature_labeled"] for x in rows)
    coverage.update(labeled_rows=y, label_coverage=ev.ratio(y, nC), universe_coverage=ev.ratio(nC, nE))
    rates = {"A/E": _rate_block(rows, "finite_base", "expected", floor),
             "B/E": _rate_block(rows, "finite_candidate", "expected", floor),
             "C/E": _rate_block(rows, "finite_both", "expected", floor),
             "C/A": _rate_block(rows, "finite_both", "finite_base", floor),
             "C/B": _rate_block(rows, "finite_both", "finite_candidate", floor),
             "Y/C": _rate_block(rows, "mature_labeled", "finite_both")}
    valid = sum(x["ic_valid"] for x in rows)
    acct = {"planned": len(sessions) if window or frozen else int(lookback_days), "mature": len(sessions),
            "both_scored": len(both_days), "ic_valid": valid,
            "rank_ic_valid": sum(bool(x["rank_ic_valid"]) for x in rows),
            "lost": len(sessions) - valid}
    loss: dict[str, int] = {}
    for x in rows:
        for why in x["reason_codes"]:
            loss[why] = loss.get(why, 0) + 1
    acct["reasons"] = loss
    out.update(rates=rates, sessions=acct, days=rows, topk_paired=r["topk_paired"],
               evidence_protocol=EVIDENCE_PROTOCOL, score_digest=score_digest(p["a"], p["b"]))
    out["evidence_digest"] = evidence_digest({**out, "champion": r["base"], "challenger": r["candidate"]})
    if "diagnostics" in r:
        out["diagnostics"] = r["diagnostics"]
    chk = judge_coverage(rows, sessions, rule, unpaired=unpaired)
    out["coverage_check"] = chk
    if {"missing", "coverage", "labels"} & set(chk["violations"]):
        # Kept apart so that consumers of champion/challenger never read metrics of a thin sample.
        out["withheld"] = {k: {f: s[f] for f in _SIDE_KEYS} for k, s in (("champion", r["base"]),
                                                                         ("challenger", r["candidate"]))}
        return {**out, "status": "pending", "reason": _coverage_reason(chk, min_coverage)}
    out["champion"], out["challenger"] = r["base"], r["candidate"]
    if not chk["passed"]:
        return {**out, "status": "pending", "reason": _coverage_reason(chk, min_coverage)}
    out["status"] = "ok"
    return out


EVIDENCE_PROTOCOL = "daily_evidence_v1"
_LOSS_REASONS = {"no_mature_pairs", "too_few_pairs", "label_constant", "base_constant", "candidate_constant"}
_KNOWN_REASONS = _LOSS_REASONS | {"empty_scope", "base_missing_day", "candidate_missing_day", "base_partial",
                                  "candidate_partial", "labels_unsettled", "base_under_topk",
                                  "candidate_under_topk", "base_topk_unsettled", "candidate_topk_unsettled"}
_DAY_FLAGS = ("ic_valid", "rank_ic_valid", "topk_complete_base", "topk_complete_candidate")
_DAY_DIGESTS = ("members", "topk_base", "topk_candidate", "ranking_base", "ranking_candidate")
_SIDES = (("champion", "base", "A"), ("challenger", "candidate", "B"))
_SIDE_KEYS = ("ic_main_board", "topk_main_board", "sample")


def _side_of(part: Mapping[str, Any], side: str):
    if part.get(side) is None and part.get("status") == "pending":
        return (part.get("withheld") or {}).get(side)
    return part.get(side)


def _canon(obj: Any) -> Any:
    return json.loads(json.dumps(obj, sort_keys=True, default=str))


def score_digest(base: pd.Series, cand: pd.Series) -> dict[str, str]:
    from app.services.production import evaluate as ev

    return {"base": ev.label_digest(base), "candidate": ev.label_digest(cand)}


def evidence_digest(part: Mapping[str, Any]) -> str:
    """Digest over everything a formal verdict reads from one comparison."""
    body = {k: part.get(k) for k in ("evidence_protocol", "protocol", "range", "coverage", "sessions", "days",
                                     "topk_paired", "label_digest", "score_digest")}
    body["scope_id"] = (part.get("scope") or {}).get("scope_id")
    for side, _, _ in _SIDES:
        s = _side_of(part, side) or {}
        body[side] = {k: s.get(k) for k in _SIDE_KEYS}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def _is_count(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and bool(np.isfinite(v))


def _day_problem(r: Mapping[str, Any], scope_id: str) -> str | None:
    from app.services.production import evaluate as ev

    d = r["session"]
    n = {}
    for k, key in _COUNTS.items():
        if not _is_count(r.get(key)):
            return f"{key}@{d}"
        n[k] = r[key]
    for k, cap in (("A", "E"), ("B", "E"), ("C", "A"), ("C", "B"), ("Y", "C")):
        if n[k] > n[cap]:
            return f"{_COUNTS[k]}@{d}"
    if n["C"] < n["A"] + n["B"] - n["E"]:
        return f"finite_both@{d}"
    for key in _DAY_FLAGS:
        if not isinstance(r.get(key), bool):
            return f"{key}@{d}"
    if r.get("scope_id") != scope_id:
        return f"scope_id@{d}"
    why = r.get("reason_codes")
    if not isinstance(why, list) or any(w not in _KNOWN_REASONS for w in why) or len(set(why)) != len(why):
        return f"reason_codes@{d}"
    why = set(why)
    implied = {"empty_scope": not n["E"], "base_missing_day": not n["A"], "candidate_missing_day": not n["B"],
               "base_partial": bool(n["A"] and n["B"] and n["A"] < n["E"]),
               "candidate_partial": bool(n["B"] and n["B"] < n["E"]), "labels_unsettled": n["Y"] < n["C"]}
    if any(bool(on) != (k in why) for k, on in implied.items()):
        return f"reason_codes@{d}"
    lost = why & _LOSS_REASONS
    if r["ic_valid"]:
        if n["Y"] < ev.MIN_IC_NAMES:
            return f"ic_valid@{d}"
        if lost:
            return f"reason_codes@{d}"
        for key in ("ic_base", "ic_candidate"):
            if not _is_num(r.get(key)):
                return f"{key}@{d}"
    else:
        if len(lost) != 1:
            return f"reason_codes@{d}"
        want = "no_mature_pairs" if not n["Y"] else "too_few_pairs" if n["Y"] < ev.MIN_IC_NAMES else None
        if (want and want not in lost) or (not want and lost & {"no_mature_pairs", "too_few_pairs"}):
            return f"reason_codes@{d}"
        if r["rank_ic_valid"]:
            return f"rank_ic_valid@{d}"
        for key in ("ic_base", "ic_candidate", "rank_ic_base", "rank_ic_candidate"):
            if r.get(key) is not None:
                return f"{key}@{d}"
    if r["rank_ic_valid"]:
        for key in ("rank_ic_base", "rank_ic_candidate"):
            if not _is_num(r.get(key)):
                return f"{key}@{d}"
    for key, k in zip(_DAY_DIGESTS, "EABAB"):
        v = r.get(key)
        if key not in r or (not isinstance(v, str) or not v if n[k] else v is not None):
            return f"{key}@{d}"
    return None


def daily_evidence_problem(part: Mapping[str, Any], planned: Sequence[str]) -> str | None:
    """Strict structural check of one comparison; nothing absent is defaulted.

    Returns ``field[@session]`` of the first defect.
    """
    from app.services.production import evaluate as ev

    rows = part.get("days")
    if rows is None:
        return "days:missing"
    if not isinstance(rows, list):
        return "days:not_a_list"
    if not rows:
        return "days:empty"
    if part.get("protocol") != ev.EVAL_PROTOCOL:
        return f"protocol:{part.get('protocol')}"
    if part.get("evidence_protocol") != EVIDENCE_PROTOCOL or part.get("evidence") == "injected_evaluator":
        return f"evidence_protocol:{part.get('evidence_protocol') or part.get('evidence')}"
    planned = list(planned)
    want, seen = set(planned), set()
    for i, r in enumerate(rows):
        if not isinstance(r, Mapping) or not isinstance(r.get("session"), str):
            return f"session:row{i}"
        d = r["session"]
        if d in seen:
            return f"session:duplicate@{d}"
        if d not in want:
            return f"session:outside_window@{d}"
        seen.add(d)
    absent = next((d for d in planned if d not in seen), None)
    if absent:
        return f"session:absent@{absent}"
    for r, d in zip(rows, planned):
        if r["session"] != d:
            return f"session:out_of_order@{r['session']}"
    scope_id = (part.get("scope") or {}).get("scope_id")
    if not scope_id:
        return "scope.scope_id"
    for r in rows:
        bad = _day_problem(r, scope_id)
        if bad:
            return bad
    if not isinstance(part.get("label_digest"), str) or not part["label_digest"]:
        return "label_digest"
    sd = part.get("score_digest")
    if not isinstance(sd, Mapping) or not all(isinstance(sd.get(k), str) and sd[k] for k in ("base", "candidate")):
        return "score_digest"
    tot = {k: sum(r[key] for r in rows) for k, key in _COUNTS.items()}
    rng = part.get("range") or {}
    if (rng.get("start"), rng.get("end"), rng.get("n_days")) != (planned[0], planned[-1], len(planned)):
        return "range"
    cov = part.get("coverage") or {}
    for key, k in (("expected", "E"), ("champion_rows", "A"), ("challenger_rows", "B"), ("common_rows", "C"),
                   ("labeled_rows", "Y")):
        if cov.get(key) != tot[k]:
            return f"coverage.{key}"
    if cov.get("label_coverage") != ev.ratio(tot["Y"], tot["C"]):
        return "coverage.label_coverage"
    gaps = [r["session"] for r in rows if not r["finite_both"]]
    if cov.get("missing_sessions") != gaps:
        return "coverage.missing_sessions"
    acct = part.get("sessions") or {}
    valid = sum(r["ic_valid"] for r in rows)
    loss: dict[str, int] = {}
    for r in rows:
        for w in r["reason_codes"]:
            loss[w] = loss.get(w, 0) + 1
    for key, v in (("planned", len(rows)), ("mature", len(rows)), ("both_scored", len(rows) - len(gaps)),
                   ("ic_valid", valid), ("rank_ic_valid", sum(r["rank_ic_valid"] for r in rows)),
                   ("lost", len(rows) - valid), ("reasons", loss)):
        if acct.get(key) != v:
            return f"sessions.{key}"
    for side, name, k in _SIDES:
        s = _side_of(part, side)
        if not isinstance(s, Mapping):
            return f"{side}:missing"
        if _canon(s.get("ic_main_board")) != _canon(ev._ic_summary(rows, name)):
            return f"{side}.ic_main_board"
        smp = s.get("sample") or {}
        for key, kk in (("universe_rows", "E"), ("rows_in_universe", k), ("labeled_rows", "Y")):
            if smp.get(key) != tot[kk]:
                return f"{side}.sample.{key}"
        if (s.get("topk_main_board") or {}).get("days") != sum(r[f"topk_complete_{name}"] for r in rows):
            return f"{side}.topk_main_board"
    both = sum(r["topk_complete_base"] and r["topk_complete_candidate"] for r in rows)
    if (part.get("topk_paired") or {}).get("days") != both:
        return "topk_paired.days"
    if part.get("evidence_digest") != evidence_digest(part):
        return "evidence_digest"
    return None


def evidence_input_problem(part: Mapping[str, Any], planned: Sequence[str], E: pd.MultiIndex, base: pd.DataFrame,
                           cand: pd.DataFrame, label: pd.Series | None, *, topk: int = 10) -> str | None:
    """Tie validated daily rows back to the scores, membership and labels they claim to describe."""
    from app.services.production import evaluate as ev

    sessions = list(planned)
    a, b = (ev.on_sessions(ev._plain(normalize_index(_frame(x))), sessions) for x in (base, cand))
    p = ev.paired_sample(a, b, E)
    if part.get("score_digest") != score_digest(p["a"], p["b"]):
        return "score_digest"
    rows = part["days"]
    for r, c in zip(rows, _count_rows(sessions, E, p)):
        for key, v in c.items():
            if r[key] != v:
                return f"{key}@{r['session']}"
    empty = pd.Series(dtype=float)
    for key, got in (("members", ev._member_digests(E)), ("ranking_base", ev._rank_digests(p["a"])),
                     ("ranking_candidate", ev._rank_digests(p["b"])),
                     ("topk_base", {d: t["digest"] for d, t in ev._topk_days(
                         ev.lock_topk(p["a"], empty, topk), topk).items()}),
                     ("topk_candidate", {d: t["digest"] for d, t in ev._topk_days(
                         ev.lock_topk(p["b"], empty, topk), topk).items()})):
        for r in rows:
            if r[key] != got.get(r["session"]):
                return f"{key}@{r['session']}"
    if label is not None:
        if part.get("label_digest") != ev.label_digest(label.reindex(E)):
            return "label_digest"
        y = label.reindex(p["C"])
        per = ev._per_day(y[np.isfinite(y.to_numpy(dtype=float))].index)
        for r in rows:
            if r["mature_labeled"] != per.get(r["session"], 0):
                return f"mature_labeled@{r['session']}"
    return None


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
