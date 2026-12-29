"""Route 1/2: IC & main-board TopK hit-rate evaluation on production signal."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.services.production.config import load_pipeline_config
from app.services.production.evaluation_contract import InsufficientSample, label_horizon, last_mature_date, normalize_index
from app.services.production.universe import filter_pred_tradeable, is_tradeable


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


def _label_frame(cfg: dict[str, Any], start: str, end: str) -> pd.Series:
    import qlib
    from qlib.constant import REG_CN
    from qlib.data import D

    qlib.init(provider_uri=cfg["paths"]["provider_uri"], region=REG_CN)
    instruments = D.instruments(cfg["market"]["instruments"])
    expr = cfg["label"]["expression"]
    df = D.features(instruments, [expr], start_time=start, end_time=end, freq="day")
    if df is None or df.empty:
        return pd.Series(dtype=float)
    s = normalize_index(df.iloc[:, 0]).copy()
    s.name = "label"
    return s


def compute_ic_metrics(pred: pd.DataFrame, label: pd.Series) -> dict[str, Any]:
    if isinstance(label.index, pd.MultiIndex) and isinstance(pred.index, pd.MultiIndex):
        pred, label = normalize_index(pred), normalize_index(label)
    aligned = pred["score"].align(label, join="inner")
    score, lab = aligned[0], aligned[1]
    if score.empty:
        return {"ic_mean": None, "icir": None, "rank_ic_mean": None, "rank_icir": None, "n_days": 0}
    df = pd.DataFrame({"score": score, "label": lab}).dropna()
    if not isinstance(df.index, pd.MultiIndex):
        return {"ic_mean": None, "icir": None, "rank_ic_mean": None, "rank_icir": None, "n_days": 0}

    ics = []
    rics = []
    for _, g in df.groupby(level="datetime"):
        if len(g) < 5:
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


def topk_hit_rate(
    pred: pd.DataFrame,
    label: pd.Series,
    cfg: dict[str, Any],
    topk: int = 10,
) -> dict[str, Any]:
    """Lock the TopK on decision-day eligibility and score, then settle their labels."""
    pred_t = normalize_index(filter_pred_tradeable(pred, cfg))
    score = pd.to_numeric(pred_t["score"], errors="coerce")
    score = score[np.isfinite(score.to_numpy(dtype=float))]
    if isinstance(label.index, pd.MultiIndex):
        label = normalize_index(label)
        # Rows of the label frame are that day's index members, whether or not their label exists.
        score = score[score.index.isin(label.index)]
    else:
        score = score.iloc[0:0]
    frame = score.rename("score").reset_index()
    frame = frame.sort_values(["datetime", "score", "instrument"], ascending=[True, False, True], kind="mergesort")
    sizes = frame.groupby("datetime")["score"].transform("size")
    short_days = int(frame.loc[sizes < topk, "datetime"].nunique())
    top = frame[sizes >= topk].groupby("datetime", sort=False).head(topk).set_index(["datetime", "instrument"])
    top["label"] = label.reindex(top.index) if len(top) else pd.Series(dtype=float)
    days = hits = 0
    incomplete: list[str] = []
    for dt, g in top.groupby(level="datetime"):
        if g["label"].isna().any():
            incomplete.append(str(pd.Timestamp(dt).date()))
            continue
        days += 1
        hits += int(float(g["label"].mean()) > 0)
    n_top = int(len(top))
    missing = int(top["label"].isna().sum()) if n_top else 0
    return {
        "topk": topk,
        "days": days,
        "hit_days": hits,
        "hit_rate": None if days == 0 else round(hits / days, 4),
        "selected_days": days + len(incomplete),
        "incomplete_days": len(incomplete),
        "incomplete_dates": incomplete,
        "skipped_days_under_topk": short_days,
        "missing_label_rate": round(missing / n_top, 4) if n_top else None,
        "definition": "share of dates whose TopK mean label > 0 (not a per-stock hit or trade win rate)",
        "selection": "decision-day members ranked by score then code; labels attached afterwards",
        "universe": "tradeable_main_board",
    }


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


def evaluate_pred_frame(
    cfg: dict[str, Any],
    pred: pd.DataFrame,
    *,
    start: str | None = None,
    end: str | None = None,
    topk: int = 10,
) -> dict[str, Any]:
    """Evaluate an arbitrary pred frame (used by champion/challenger gates)."""
    if start is None or end is None:
        if isinstance(pred.index, pd.MultiIndex):
            dts = pred.index.get_level_values("datetime")
            start = start or str(pd.Timestamp(dts.min()).date())
            end = end or str(pd.Timestamp(dts.max()).date())
        else:
            start = start or "2025-01-01"
            end = end or datetime.now().strftime("%Y-%m-%d")
    # Slice pred to window when MultiIndex
    if isinstance(pred.index, pd.MultiIndex) and "datetime" in (pred.index.names or []):
        dts = pred.index.get_level_values("datetime")
        mask = (dts >= pd.Timestamp(start)) & (dts <= pd.Timestamp(end))
        pred_w = pred.loc[mask]
    else:
        pred_w = pred
    label = _label_frame(cfg, start, end)
    if isinstance(pred_w.index, pd.MultiIndex):
        pred_w = normalize_index(pred_w)
    metrics = compute_ic_metrics(pred_w, label)
    if isinstance(label.index, pd.MultiIndex) and isinstance(pred_w.index, pd.MultiIndex):
        in_universe = label.reindex(pred_w.index[pred_w.index.isin(label.index)])
        n_in, n_labeled = int(len(in_universe)), int(in_universe.notna().sum())
    else:
        n_in = n_labeled = 0
    hit = topk_hit_rate(pred_w, label, cfg, topk=topk)
    metrics_mb = compute_ic_metrics(filter_pred_tradeable(pred_w, cfg), label)
    return {
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "range": {"start": start, "end": end},
        "label": cfg.get("label"),
        "ic_all": metrics,
        "ic_main_board": metrics_mb,
        "topk_main_board": hit,
        "sample": {
            "pred_rows": int(len(pred_w)),
            "universe_rows": int(len(label)),
            "rows_in_universe": n_in,
            "labeled_rows": n_labeled,
            "universe_coverage": round(n_in / len(label), 4) if len(label) else None,
            "label_coverage": round(n_labeled / n_in, 4) if n_in else None,
            "universe": (cfg.get("market") or {}).get("instruments"),
        },
        "protocol": _protocol(cfg),
    }


def _protocol(cfg: dict[str, Any]) -> dict[str, Any]:
    try:
        horizon = label_horizon(cfg)
    except Exception:
        horizon = None
    return {"icir": "mean/std(ddof=1)", "label_horizon_sessions": horizon,
            "note": "n_days counts correlated, overlapping-label dates, not independent samples"}


def report_identity(cfg: dict[str, Any], cur: dict[str, Any]) -> dict[str, Any]:
    """Bind a report to the one release its numbers were computed from."""
    from app.services.production.publication import data_version, history_classes, label_id, open_release

    out: dict[str, Any] = {"release_id": cur.get("release_id"), "evaluation_label_id": label_id(cfg.get("label")),
                           "evaluation_data_version": data_version(cfg)}
    if cur.get("release_id"):
        rel = open_release(cfg, cur["release_id"])
        for k in ("model_version", "data_version", "label_id", "asof", "published_at", "effective_from"):
            out[k] = rel.meta.get(k)
        out["history"] = history_classes(cfg, rel)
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
