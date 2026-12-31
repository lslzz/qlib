"""Route 1/2: IC & main-board TopK hit-rate evaluation on production signal."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.services.production.config import load_pipeline_config
from app.services.production.evaluation_contract import InsufficientSample, label_horizon, last_mature_date, normalize_index
from app.services.production.universe import ExecutionScope, filter_pred_tradeable, scopes


def _pinned_signal(cfg: dict[str, Any], cur: dict[str, Any]) -> pd.DataFrame:
    import pickle

    path = cur["pred"]
    if not path.exists():
        raise FileNotFoundError(f"missing signal: {path}")
    with path.open("rb") as f:
        pred = pickle.load(f)
    if isinstance(pred, pd.Series):
        pred = pred.to_frame(name="score")
    return pred


def _load_pred(cfg: dict[str, Any]) -> pd.DataFrame:
    from app.services.production.publication import current_signal_paths

    return _pinned_signal(cfg, current_signal_paths(cfg))


EVAL_PROTOCOL = "scoped_eval_v2"
MIN_IC_NAMES = 5
TIE_RULE = "score desc, code asc"
SETTLEMENT_VERSION = "raw_label_finite_v1"


class LabelUnavailable(RuntimeError):
    pass


def _label_frame(cfg: dict[str, Any], start: str, end: str) -> pd.Series:
    """Raw label over every instrument that belongs to the label pool during the window."""
    import qlib
    from qlib.constant import REG_CN
    from qlib.data import D

    scope = ExecutionScope.from_cfg(cfg, tradeable_only=False)
    qlib.init(provider_uri=cfg["paths"]["provider_uri"], region=REG_CN)
    if scope.verified:
        instruments = sorted(c for c, v in scope.spans.items() if any(s <= end and e >= start for s, e in v))
    else:
        instruments = D.instruments(scopes(cfg)["label_pool"])
    expr = cfg["label"]["expression"]
    df = D.features(instruments, [expr], start_time=start, end_time=end, freq="day")
    if df is None or df.empty:
        return pd.Series(dtype=float)
    s = normalize_index(df.iloc[:, 0]).copy()
    s.name = "label"
    return s


def load_labels(cfg: dict[str, Any], start: str, end: str) -> pd.Series:
    """Raw labels with non-finite values left unsettled; a failed query is never substituted."""
    try:
        label = _label_frame(cfg, start, end)
    except Exception as e:
        raise LabelUnavailable(f"labels_unavailable:{e}") from e
    if not isinstance(label.index, pd.MultiIndex):
        return pd.Series(dtype=float, index=pd.MultiIndex.from_arrays(
            [pd.DatetimeIndex([]), pd.Index([], dtype=object)], names=["datetime", "instrument"]))
    label = pd.to_numeric(normalize_index(label), errors="coerce").astype(float)
    if label.index.duplicated().any():
        raise LabelUnavailable("duplicate label keys")
    return label.where(np.isfinite(label))


def label_digest(label: pd.Series) -> str:
    """Content digest of a label series; unsettled cells hash as one canonical NaN."""
    s = label.sort_index()
    v = s.to_numpy(dtype="<f8")
    h = hashlib.sha256()
    h.update(pd.DatetimeIndex(s.index.get_level_values("datetime")).as_unit("ns").asi8.tobytes())
    h.update(",".join(map(str, s.index.get_level_values("instrument"))).encode())
    h.update(np.where(np.isfinite(v), v, np.nan).astype("<f8").tobytes())
    return h.hexdigest()[:20]


def compute_ic_metrics(pred: pd.DataFrame, label: pd.Series) -> dict[str, Any]:
    if isinstance(label.index, pd.MultiIndex) and isinstance(pred.index, pd.MultiIndex):
        pred, label = normalize_index(pred), normalize_index(label)
    aligned = pred["score"].align(label, join="inner")
    score, lab = aligned[0], aligned[1]
    if score.empty:
        return {"ic_mean": None, "icir": None, "rank_ic_mean": None, "rank_icir": None, "n_days": 0}
    df = pd.DataFrame({"score": score, "label": lab}).astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    if not isinstance(df.index, pd.MultiIndex):
        return {"ic_mean": None, "icir": None, "rank_ic_mean": None, "rank_icir": None, "n_days": 0}

    ics = []
    rics = []
    for _, g in df.groupby(level="datetime"):
        if len(g) < MIN_IC_NAMES or g["score"].nunique() < 2 or g["label"].nunique() < 2:
            continue
        ics.append(g["score"].corr(g["label"]))
        rics.append(g["score"].rank().corr(g["label"].rank()))
    ics = pd.Series([x for x in ics if pd.notna(x)])
    rics = pd.Series([x for x in rics if pd.notna(x)])
    def _summ(s: pd.Series) -> tuple[float | None, float | None]:
        if s.empty:
            return None, None
        mean = float(s.mean())
        std = float(s.std(ddof=1)) if len(s) >= 2 else 0.0
        # One day or a constant IC series has no dispersion: ICIR is undefined, not huge.
        return mean, (mean / std if len(s) >= 2 and std > 1e-12 else None)

    ic_mean, icir = _summ(ics)
    ric_mean, ricir = _summ(rics)
    return {
        "ic_mean": None if ic_mean is None else round(ic_mean, 6),
        "icir": None if icir is None else round(icir, 6),
        "rank_ic_mean": None if ric_mean is None else round(ric_mean, 6),
        "rank_icir": None if ricir is None else round(ricir, 6),
        "n_days": int(len(ics)),
    }


def _finite_scores(pred: pd.DataFrame | pd.Series) -> pd.Series:
    raw = pred if isinstance(pred, pd.Series) else pred["score"]
    s = pd.to_numeric(raw, errors="coerce").astype(float)
    return s[np.isfinite(s.to_numpy())]


def _plain(obj):
    if not isinstance(obj.index, pd.MultiIndex) or obj.empty:
        return obj
    obj = normalize_index(obj)
    if obj.index.duplicated().any():
        raise ValueError("duplicate (datetime, instrument) keys")
    inst = obj.index.levels[1]
    if inst.dtype != object:
        obj = obj.copy()
        obj.index = obj.index.set_levels(pd.Index(inst, dtype=object), level=1)
    return obj


def eligibility(cfg: dict[str, Any], sessions: list[str], sides: list[pd.DataFrame],
                scope: ExecutionScope | None = None) -> tuple[pd.MultiIndex, dict[str, Any]]:
    """E per session. Unknown membership degrades to the observed cross-section and says so."""
    scope = scope or ExecutionScope.from_cfg(cfg)
    desc = scope.describe()
    unknown = sorted({why for d in sessions if (why := scope.unknown_on(d))}) if sessions else []
    if scope.verified and not unknown:
        return scope.table(sessions), {**desc, "basis": "point_in_time_membership"}
    observed = [filter_pred_tradeable(x, cfg).index if scope.tradeable_only else x.index for x in sides if len(x)]
    idx = observed[0] if observed else pd.MultiIndex.from_arrays(
        [pd.DatetimeIndex([]), pd.Index([], dtype=object)], names=["datetime", "instrument"])
    for o in observed[1:]:
        idx = idx.union(o)
    keep = pd.DatetimeIndex(sessions)
    idx = idx[idx.get_level_values("datetime").isin(keep)]
    return pd.MultiIndex.from_arrays([idx.get_level_values("datetime"),
                                      pd.Index(idx.get_level_values("instrument"), dtype=object)],
                                     names=["datetime", "instrument"]), {
        **desc, "membership": "unknown", "reason": desc["reason"] or ",".join(unknown),
        "basis": "observed_cross_section"}


def lock_topk(score: pd.Series, label: pd.Series, topk: int = 10) -> pd.DataFrame:
    """Rank on decision-day scores only; labels are left-joined afterwards."""
    frame = _finite_scores(score).rename("score").reset_index()
    frame = frame.sort_values(["datetime", "score", "instrument"], ascending=[True, False, True], kind="mergesort")
    top = frame.groupby("datetime", sort=False).head(topk).set_index(["datetime", "instrument"])
    if isinstance(label.index, pd.MultiIndex):
        lab = pd.to_numeric(label.reindex(top.index), errors="coerce").astype(float)
        top["label"] = lab.where(np.isfinite(lab))
    else:
        top["label"] = np.nan
    return top


def _rank_digests(score: pd.Series) -> dict[str, str]:
    """Digest of each session's full ranking under TIE_RULE."""
    if score.empty:
        return {}
    f = score.rename("score").reset_index().sort_values(["datetime", "score", "instrument"],
                                                        ascending=[True, False, True], kind="mergesort")
    return {str(pd.Timestamp(dt).date()): hashlib.sha256(",".join(map(str, g["instrument"])).encode()).hexdigest()[:12]
            for dt, g in f.groupby("datetime", sort=False)}


def _topk_days(top: pd.DataFrame, topk: int) -> dict[str, dict[str, Any]]:
    out = {}
    for dt, g in top.groupby(level="datetime", sort=False):
        names = [str(i) for i in g.index.get_level_values("instrument")]
        lab = g["label"]
        settled = int(lab.notna().sum())
        complete = len(g) == topk and settled == topk
        out[str(pd.Timestamp(dt).date())] = {
            "n": len(g), "settled": settled, "complete": complete, "names": names,
            "mean": float(lab.mean()) if complete else None,
            "digest": hashlib.sha256(",".join(names).encode()).hexdigest()[:12]}
    return out


def _topk_summary(days: dict[str, dict[str, Any]], topk: int) -> dict[str, Any]:
    full = {d: r for d, r in days.items() if r["n"] >= topk}
    done = [r["mean"] for r in full.values() if r["complete"]]
    incomplete = sorted(d for d, r in full.items() if not r["complete"])
    hits = sum(m > 0 for m in done)
    n_sel = sum(r["n"] for r in full.values())
    missing = sum(r["n"] - r["settled"] for r in full.values())
    pick_digest = hashlib.sha256("".join(f"{d}:{full[d]['digest']}" for d in sorted(full)).encode()).hexdigest()[:16]
    return {
        "topk": topk,
        "days": len(done),
        "hit_days": hits,
        "positive_label_days": hits,
        "hit_rate": hits / len(done) if done else None,
        "selected_days": len(full),
        "incomplete_days": len(incomplete),
        "incomplete_dates": incomplete,
        "skipped_days_under_topk": len(days) - len(full),
        "selected": n_sel,
        "unsettled": missing,
        "missing_label_rate": missing / n_sel if n_sel else None,
        "selection_digest": pick_digest,
        "tie_rule": TIE_RULE,
        "metric": "topk_positive_label_day_rate",
        "definition": "share of dates whose TopK mean label > 0 (not a per-stock hit or trade win rate)",
        "selection": "decision-day members ranked by score then code; labels attached afterwards",
        "universe": "tradeable_main_board",
    }


def topk_hit_rate(
    pred: pd.DataFrame,
    label: pd.Series,
    cfg: dict[str, Any],
    topk: int = 10,
    *,
    eligible: pd.MultiIndex | None = None,
) -> dict[str, Any]:
    """Lock the TopK on decision-day eligibility and score, then settle their labels."""
    pred_t = _plain(filter_pred_tradeable(pred, cfg))
    score = _finite_scores(pred_t)
    if eligible is None:
        scope = ExecutionScope.from_cfg(cfg)
        days = sorted({str(pd.Timestamp(d).date()) for d in score.index.get_level_values("datetime").unique()})
        if scope.verified and days and not any(scope.unknown_on(d) for d in days):
            eligible = scope.table(days)
    if eligible is not None:
        score = score[score.index.isin(eligible)]
    if isinstance(label.index, pd.MultiIndex):
        label = _plain(label)
    return _topk_summary(_topk_days(lock_topk(score, label, topk), topk), topk)


def ratio(a: int, b: int) -> float | None:
    return a / b if b else None


def _per_day(index) -> dict[str, int]:
    if not len(index):
        return {}
    c = index.get_level_values("datetime").value_counts()
    return {str(pd.Timestamp(k).date()): int(v) for k, v in c.items()}


def _stats(vals: list[float]) -> tuple[float | None, float | None]:
    if not vals:
        return None, None
    s = pd.Series(vals)
    mean = float(s.mean())
    std = float(s.std(ddof=1)) if len(s) >= 2 else 0.0
    return round(mean, 6), (round(mean / std, 6) if len(s) >= 2 and std > 1e-12 else None)


def _ic_summary(rows: list[dict[str, Any]], side: str) -> dict[str, Any]:
    ic = [r[f"ic_{side}"] for r in rows if r["ic_valid"]]
    ric = [r[f"rank_ic_{side}"] for r in rows if r["rank_ic_valid"]]
    m, ir = _stats(ic)
    rm, rir = _stats(ric)
    return {"ic_mean": m, "icir": ir, "rank_ic_mean": rm, "rank_icir": rir, "n_days": len(ic)}


def scored_days(a: pd.Series, b: pd.Series, y: pd.Series) -> dict[str, tuple]:
    """Per-session (ic_a, ic_b, ric_a, ric_b) or the reason the session cannot be paired."""
    out: dict[str, tuple] = {}
    if not len(y):
        return out
    df = pd.DataFrame({"a": a, "b": b, "y": y})
    for dt, g in df.groupby(level="datetime", sort=False):
        d = str(pd.Timestamp(dt).date())
        if len(g) < MIN_IC_NAMES:
            out[d] = ("too_few_pairs",)
            continue
        const = [n for n, c in (("label_constant", "y"), ("base_constant", "a"), ("candidate_constant", "b"))
                 if g[c].nunique() < 2]
        if const:
            out[d] = (const[0],)
            continue
        r = g.rank()
        out[d] = (float(g["a"].corr(g["y"])), float(g["b"].corr(g["y"])),
                  float(r["a"].corr(r["y"])), float(r["b"].corr(r["y"])))
    return out


def paired_sample(base: pd.DataFrame, cand: pd.DataFrame, E: pd.MultiIndex) -> dict[str, pd.Series]:
    a0, b0 = _finite_scores(base), _finite_scores(cand)
    a, b = a0[a0.index.isin(E)], b0[b0.index.isin(E)]
    C = a.index.intersection(b.index)
    return {"a": a, "b": b, "C": C, "a_out": a0[~a0.index.isin(E)], "b_out": b0[~b0.index.isin(E)]}


def _window_sessions(cfg: dict[str, Any], pred: pd.DataFrame, start: str, end: str) -> list[str]:
    from app.services.production.time_contract import provider_calendar

    s, e = str(start)[:10], str(end)[:10]
    uri = (cfg.get("paths") or {}).get("provider_uri")
    if uri and Path(str(uri), "calendars", "day.txt").is_file():
        cal = provider_calendar(uri)
        cut = last_mature_date(cfg, cal)
        return [d for d in cal if s <= d <= min(e, cut)]
    return sorted({str(pd.Timestamp(d).date()) for d in pred.index.get_level_values("datetime").unique()
                   if s <= str(pd.Timestamp(d).date()) <= e})


def _side_report(cfg, scope_desc, rows, side, top_days, topk, label_rows, pred_rows, E_n, fin_n, y_n,
                 pools=None):
    rng = {"start": rows[0]["session"], "end": rows[-1]["session"]} if rows else {"start": None, "end": None}
    return {
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "range": rng,
        "label": cfg.get("label"),
        "ic_main_board": _ic_summary(rows, side),
        "topk_main_board": _topk_summary(top_days, topk),
        "sample": {
            "pred_rows": pred_rows, "universe_rows": E_n, "rows_in_universe": fin_n, "labeled_rows": y_n,
            "universe_coverage": ratio(fin_n, E_n), "label_coverage": ratio(y_n, fin_n),
            "universe": scope_desc.get("pool"), "label_rows": label_rows,
        },
        "scope": {**(pools if pools is not None else scopes(cfg)), "execution": scope_desc},
        "protocol": _protocol(cfg),
    }


def on_sessions(frame: pd.DataFrame, sessions: list[str]) -> pd.DataFrame:
    return frame[frame.index.get_level_values("datetime").isin(pd.DatetimeIndex(sessions))]


def _member_digests(E: pd.MultiIndex) -> dict[str, str]:
    if not len(E):
        return {}
    f = E.to_frame(index=False).sort_values(["datetime", "instrument"])
    return {str(pd.Timestamp(dt).date()): hashlib.sha256(",".join(map(str, g["instrument"])).encode()).hexdigest()[:12]
            for dt, g in f.groupby("datetime", sort=False)}


def evaluate_pair(cfg: dict[str, Any], base: pd.DataFrame, cand: pd.DataFrame, sessions: list[str], *,
                  topk: int = 10, scope: ExecutionScope | None = None, label: pd.Series | None = None,
                  diagnostics: bool = False, prepared: dict[str, Any] | None = None) -> dict[str, Any]:
    """Fixed-session comparison: IC on Y = C ∩ labeled, TopK locked on A and B independently.

    ``prepared`` carries eligibility, scope and paired sample already resolved by the caller;
    nothing in it is resolved again here.
    """
    base, cand = _plain(base), _plain(cand)
    pools = None
    if prepared is None:
        E, desc = eligibility(cfg, sessions, [base, cand], scope)
        base, cand = on_sessions(base, sessions), on_sessions(cand, sessions)
        p = paired_sample(base, cand, E)
    else:
        E, desc, p, pools = prepared["E"], prepared["scope"], prepared["sample"], prepared.get("pools")
        base, cand = on_sessions(base, sessions), on_sessions(cand, sessions)
        if prepared.get("label") is not None:
            cfg = {**cfg, "label": prepared["label"]}
    if label is None:
        label = load_labels(cfg, sessions[0], sessions[-1]) if sessions else load_labels(cfg, "", "")
    label = label.where(np.isfinite(label)) if len(label) else label
    y = label.reindex(p["C"]).dropna()
    ics = scored_days(p["a"].reindex(y.index), p["b"].reindex(y.index), y)
    ta, tb = (_topk_days(lock_topk(x, label, topk), topk) for x in (p["a"], p["b"]))
    cnt = {k: _per_day(v) for k, v in (("E", E), ("A", p["a"].index), ("B", p["b"].index), ("C", p["C"]),
                                         ("Y", y.index), ("oa", p["a_out"].index), ("ob", p["b_out"].index))}
    ranks_a, ranks_b = _rank_digests(p["a"]), _rank_digests(p["b"])
    members = _member_digests(E)
    rows = []
    for d in sessions:
        e, a, b, c, yy = (cnt[k].get(d, 0) for k in "EABCY")
        ic = ics.get(d, ("no_mature_pairs",))
        ok = len(ic) == 4
        ra, rb = ta.get(d), tb.get(d)
        why = []
        if not e:
            why.append("empty_scope")
        if not a:
            why.append("base_missing_day")
        if not b:
            why.append("candidate_missing_day")
        if a and b and a < e:
            why.append("base_partial")
        if b and b < e:
            why.append("candidate_partial")
        if yy < c:
            why.append("labels_unsettled")
        if not ok:
            why.append(ic[0])
        for side, r in (("base", ra), ("candidate", rb)):
            if r is not None and r["n"] < topk:
                why.append(f"{side}_under_topk")
            elif r is not None and not r["complete"]:
                why.append(f"{side}_topk_unsettled")
        rows.append({
            "session": d, "scope_id": desc["scope_id"], "expected": e, "members": members.get(d), "finite_base": a, "finite_candidate": b,
            "finite_both": c, "mature_labeled": yy,
            "outside_base": cnt["oa"].get(d, 0), "outside_candidate": cnt["ob"].get(d, 0),
            "ic_valid": ok, "rank_ic_valid": bool(ok and np.isfinite(ic[2]) and np.isfinite(ic[3])),
            "ic_base": ic[0] if ok else None, "ic_candidate": ic[1] if ok else None,
            "rank_ic_base": ic[2] if ok else None, "rank_ic_candidate": ic[3] if ok else None,
            "topk_complete_base": bool(ra and ra["complete"]),
            "topk_complete_candidate": bool(rb and rb["complete"]),
            "topk_base": ra["digest"] if ra else None, "topk_candidate": rb["digest"] if rb else None,
            "topk_overlap": len(set(ra["names"]) & set(rb["names"])) if ra and rb else None,
            "ranking_base": ranks_a.get(d), "ranking_candidate": ranks_b.get(d),
            "reason_codes": why,
        })
    both = [d for d in sessions if d in ta and d in tb and ta[d]["complete"] and tb[d]["complete"]]
    paired_topk = {"days": len(both), "base_positive": sum(ta[d]["mean"] > 0 for d in both),
                   "candidate_positive": sum(tb[d]["mean"] > 0 for d in both),
                   "base_short": sum(r["n"] < topk for r in ta.values()),
                   "candidate_short": sum(r["n"] < topk for r in tb.values()),
                   "mean_overlap": float(np.mean([r["topk_overlap"] for r in rows if r["topk_overlap"] is not None]))
                   if any(r["topk_overlap"] is not None for r in rows) else None}
    side_a = _side_report(cfg, desc, rows, "base", ta, topk, len(label), len(base), len(E), len(p["a"]), len(y), pools)
    side_b = _side_report(cfg, desc, rows, "candidate", tb, topk, len(label), len(cand), len(E), len(p["b"]), len(y),
                          pools)
    out = {"base": side_a, "candidate": side_b, "days": rows, "topk_paired": paired_topk, "scope": desc,
           "protocol": EVAL_PROTOCOL}
    if diagnostics:
        out["diagnostics"] = _diagnostics(cfg, base, cand, sessions, label)
    return out


def _diagnostics(cfg, base, cand, sessions, label) -> dict[str, Any]:
    """Side columns on the full execution pool and the diagnostic pool's main board."""
    sc = scopes(cfg)
    views = {"execution_all": ExecutionScope.from_cfg(cfg, tradeable_only=False)}
    if sc["diagnostic_pool"]:
        views[f"{sc['diagnostic_pool']}_main"] = ExecutionScope.from_cfg(cfg, pool=sc["diagnostic_pool"])
    out = {}
    for name, v in views.items():
        if not v.verified or not sessions or any(v.unknown_on(d) for d in sessions):
            out[name] = {"status": "membership_unknown", "scope_id": v.scope_id}
            continue
        r = evaluate_pair(cfg, base, cand, sessions, scope=v, label=label)
        out[name] = {"scope_id": v.scope_id, "expected": sum(x["expected"] for x in r["days"]),
                     "mature_labeled": sum(x["mature_labeled"] for x in r["days"]),
                     "base": r["base"]["ic_main_board"], "candidate": r["candidate"]["ic_main_board"]}
    return out


def evaluate_pred_frame(
    cfg: dict[str, Any],
    pred: pd.DataFrame,
    *,
    start: str | None = None,
    end: str | None = None,
    topk: int = 10,
) -> dict[str, Any]:
    """One prediction frame scored on the execution scope's own eligibility."""
    if start is None or end is None:
        if isinstance(pred.index, pd.MultiIndex):
            dts = pred.index.get_level_values("datetime")
            start = start or str(pd.Timestamp(dts.min()).date())
            end = end or str(pd.Timestamp(dts.max()).date())
        else:
            start = start or "2025-01-01"
            end = end or datetime.now().strftime("%Y-%m-%d")
    label = load_labels(cfg, start, end)
    if not isinstance(pred.index, pd.MultiIndex):
        empty = compute_ic_metrics(pred, label)
        return {"range": {"start": start, "end": end}, "ic_all": empty, "ic_main_board": empty,
                "topk_main_board": {}, "sample": {}, "protocol": _protocol(cfg)}
    pred = _plain(pred)
    dts = pred.index.get_level_values("datetime")
    pred_w = pred.loc[(dts >= pd.Timestamp(start)) & (dts <= pd.Timestamp(end))]
    sessions = _window_sessions(cfg, pred_w, start, end)
    r = evaluate_pair(cfg, pred_w, pred_w, sessions, topk=topk, label=label, diagnostics=True)
    out = r["base"]
    diag = r["diagnostics"]
    out["range"] = {"start": start, "end": end}
    out["ic_all"] = (diag.get("execution_all") or {}).get("base") or compute_ic_metrics(pred_w, label)
    out["diagnostics"] = {k: {kk: vv for kk, vv in v.items() if kk != "candidate"} for k, v in diag.items()}
    out["sessions"] = {"planned": len(sessions), "ic_valid": out["ic_main_board"]["n_days"],
                       "missing": [x["session"] for x in r["days"] if not x["finite_base"]]}
    return out


_REAL_EVALUATE = evaluate_pred_frame


def _protocol(cfg: dict[str, Any]) -> dict[str, Any]:
    try:
        horizon = label_horizon(cfg)
    except Exception:
        horizon = None
    return {"id": EVAL_PROTOCOL, "icir": "mean/std(ddof=1)", "label_horizon_sessions": horizon,
            "min_ic_names": MIN_IC_NAMES, "topk_tie_rule": TIE_RULE,
            "note": "n_days counts correlated, overlapping-label dates, not independent samples"}


def recent_window_bounds(
    cfg: dict[str, Any],
    pred: pd.DataFrame,
    *,
    lookback_days: int = 40,
) -> tuple[str, str]:
    """Last ``lookback_days`` pred dates whose label has matured on the provider calendar.

    Raises ``InsufficientSample`` instead of falling back to immature dates.
    """
    from app.services.production.evaluation_contract import mature_window, pred_dates

    start, end, _ = mature_window(cfg, pred_dates(pred), lookback_days=lookback_days)
    return start, end


def report_identity(cfg: dict[str, Any], cur: dict[str, Any]) -> dict[str, Any]:
    """Bind a report to the one release its numbers were computed from."""
    from app.services.production.publication import data_version, history_classes, label_id, open_release

    out: dict[str, Any] = {"release_id": cur.get("release_id"), "evaluation_label_id": label_id(cfg.get("label")),
                           "evaluation_data_version": data_version(cfg), "evaluation_protocol": EVAL_PROTOCOL,
                           "scopes": scopes(cfg),
                           "scope_id": ExecutionScope.from_cfg(cfg).scope_id}
    if cur.get("release_id"):
        rel = open_release(cfg, cur["release_id"])
        for k in ("model_version", "data_version", "label_id", "asof", "published_at", "effective_from"):
            out[k] = rel.meta.get(k)
        out["history"] = history_classes(cfg, rel)
        from app.services.production.publication import OFFICIAL

        out["score_kind"] = OFFICIAL
        ledger = rel.ledger()
        out["scores_release_id"] = ledger.get(max(ledger)) if ledger else None
    return out


def evaluate_production_signal(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    from app.services.production.publication import current_signal_paths

    cfg = cfg or load_pipeline_config()
    cur = current_signal_paths(cfg)
    pred = _pinned_signal(cfg, cur)
    if isinstance(pred.index, pd.MultiIndex):
        dts = pred.index.get_level_values("datetime")
        start = str(pd.Timestamp(dts.min()).date())
        end = min(str(pd.Timestamp(dts.max()).date()), last_mature_date(cfg))
        if end < start:
            raise InsufficientSample(f"no mature signal date on or before {end}")
    else:
        start, end = "2025-01-01", datetime.now().strftime("%Y-%m-%d")
    out = evaluate_pred_frame(cfg, pred, start=start, end=end)
    out["identity"] = report_identity(cfg, cur)
    path = Path(cfg["paths"]["report_dir"]) / "latest_eval.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def run_accuracy_report(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Multi-window IC/ICIR on the live champion signal (production SoT).

    Windows:
      - full: all labeled dates in the signal
      - test_segment: cfg.segments.test_start → usable end
      - recent_252 / recent_40: rolling labeled lookbacks (official-style stability)
    """
    from app.services.production.common import dump_json, state_path
    from app.services.production.evaluation_contract import label_horizon, last_mature_date

    from app.services.production.publication import current_signal_paths

    cfg = cfg or load_pipeline_config()
    cur = current_signal_paths(cfg)
    pred = _pinned_signal(cfg, cur)
    if not isinstance(pred.index, pd.MultiIndex) or "datetime" not in (pred.index.names or []):
        raise ValueError("production signal must be MultiIndex(datetime, instrument)")

    full_start, full_end = recent_window_bounds(cfg, pred, lookback_days=10_000)
    test_start = str((cfg.get("segments") or {}).get("test_start") or full_start)
    # Clamp test window into labeled usable range.
    test_lo = max(pd.Timestamp(test_start), pd.Timestamp(full_start))
    test_hi = pd.Timestamp(full_end)
    windows: dict[str, tuple[str, str]] = {
        "full": (full_start, full_end),
        "test_segment": (str(test_lo.date()), str(test_hi.date())),
        "recent_252": recent_window_bounds(cfg, pred, lookback_days=252),
        "recent_40": recent_window_bounds(cfg, pred, lookback_days=40),
    }

    meta_path = cur["meta"]
    identity = report_identity(cfg, cur)
    signal_meta = {}
    if meta_path.exists():
        try:
            signal_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            signal_meta = {}

    out: dict[str, Any] = {
        "ok": True,
        "identity": identity,
        "signal_meta": {
            "asof": signal_meta.get("asof"),
            "published_at": signal_meta.get("published_at"),
            "promoted_at": signal_meta.get("promoted_at"),
            "instruments": signal_meta.get("instruments"),
            "lgb_lr": ((signal_meta.get("lgb_kwargs_applied") or {}).get("learning_rate")),
            "trained_models": signal_meta.get("trained_models"),
        },
        "windows": {},
        "maturity": {"label_horizon_sessions": label_horizon(cfg), "last_mature_date": last_mature_date(cfg)},
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    for name, (start, end) in windows.items():
        out["windows"][name] = {**evaluate_pred_frame(cfg, pred, start=start, end=end), "identity": identity}
    out["window_note"] = "recent_40 is a subset of recent_252"

    report_dir = Path(cfg["paths"]["report_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "accuracy_report.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    dump_json(state_path(cfg, "last_accuracy_report.json"), out)
    # Keep latest_eval aligned to the long usable window (SoT for dashboards).
    dump_json(report_dir / "latest_eval.json", out["windows"]["full"])
    return out
