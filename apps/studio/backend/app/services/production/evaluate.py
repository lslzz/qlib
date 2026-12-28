"""Route 1/2: IC & main-board TopK hit-rate evaluation on production signal."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.services.production.config import load_pipeline_config
from app.services.production.universe import filter_pred_tradeable, is_tradeable


def _load_pred(cfg: dict[str, Any]) -> pd.DataFrame:
    import pickle

    from app.services.production.publication import current_signal_paths

    path = current_signal_paths(cfg)["pred"]
    if not path.exists():
        raise FileNotFoundError(f"missing signal: {path}")
    with path.open("rb") as f:
        pred = pickle.load(f)
    if isinstance(pred, pd.Series):
        pred = pred.to_frame(name="score")
    return pred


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
    s = df.iloc[:, 0]
    s.name = "label"
    return s


def compute_ic_metrics(pred: pd.DataFrame, label: pd.Series) -> dict[str, Any]:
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
        std = float(s.std(ddof=0))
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
    """Main-board only: fraction of days where mean label of TopK > 0."""
    pred_t = filter_pred_tradeable(pred, cfg)
    aligned = pred_t["score"].align(label, join="inner")
    score, lab = aligned[0], aligned[1]
    df = pd.DataFrame({"score": score, "label": lab}).dropna()
    hits = 0
    days = 0
    for _, g in df.groupby(level="datetime"):
        if len(g) < topk:
            continue
        top = g.nlargest(topk, "score")
        days += 1
        if float(top["label"].mean()) > 0:
            hits += 1
    return {
        "topk": topk,
        "days": days,
        "hit_days": hits,
        "hit_rate": None if days == 0 else round(hits / days, 4),
        "definition": "share of dates whose TopK mean label > 0 (not a per-stock hit or trade win rate)",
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
    metrics = compute_ic_metrics(pred_w, label)
    hit = topk_hit_rate(pred_w, label, cfg, topk=topk)
    metrics_mb = compute_ic_metrics(filter_pred_tradeable(pred_w, cfg), label)
    return {
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "range": {"start": start, "end": end},
        "label": cfg.get("label"),
        "ic_all": metrics,
        "ic_main_board": metrics_mb,
        "topk_main_board": hit,
    }


def evaluate_production_signal(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_pipeline_config()
    pred = _load_pred(cfg)
    if isinstance(pred.index, pd.MultiIndex):
        dts = pred.index.get_level_values("datetime")
        start = str(pd.Timestamp(dts.min()).date())
        end = str(pd.Timestamp(dts.max()).date())
    else:
        start, end = "2025-01-01", datetime.now().strftime("%Y-%m-%d")
    out = evaluate_pred_frame(cfg, pred, start=start, end=end)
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

    cfg = cfg or load_pipeline_config()
    pred = _load_pred(cfg)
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

    from app.services.production.publication import current_signal_paths

    meta_path = current_signal_paths(cfg)["meta"]
    signal_meta = {}
    if meta_path.exists():
        try:
            signal_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            signal_meta = {}

    out: dict[str, Any] = {
        "ok": True,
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
        out["windows"][name] = evaluate_pred_frame(cfg, pred, start=start, end=end)

    report_dir = Path(cfg["paths"]["report_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "accuracy_report.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    dump_json(state_path(cfg, "last_accuracy_report.json"), out)
    # Keep latest_eval aligned to the long usable window (SoT for dashboards).
    dump_json(report_dir / "latest_eval.json", out["windows"]["full"])
    return out
