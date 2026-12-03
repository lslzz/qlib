"""Route 1/2: IC & main-board TopK hit-rate evaluation on production signal."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.services.production.config import load_pipeline_config, signal_pred_path
from app.services.production.universe import filter_pred_tradeable, is_tradeable


def _load_pred(cfg: dict[str, Any]) -> pd.DataFrame:
    import pickle

    path = signal_pred_path(cfg)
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
        std = float(s.std(ddof=0)) or 1e-12
        return mean, mean / std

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
        "universe": "tradeable_main_board",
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
    label = _label_frame(cfg, start, end)
    metrics = compute_ic_metrics(pred, label)
    hit = topk_hit_rate(pred, label, cfg, topk=10)
    # tradeable-only IC
    metrics_mb = compute_ic_metrics(filter_pred_tradeable(pred, cfg), label)
    out = {
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "range": {"start": start, "end": end},
        "label": cfg["label"],
        "ic_all": metrics,
        "ic_main_board": metrics_mb,
        "topk_main_board": hit,
    }
    path = Path(cfg["paths"]["report_dir"]) / "latest_eval.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out
