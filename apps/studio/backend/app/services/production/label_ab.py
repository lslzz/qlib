"""Weekly label A/B: train LGB on RET1/RET5/RET20, compare on common RET5 economics."""

from __future__ import annotations

import pickle
from datetime import datetime
from pathlib import Path
from typing import Any

from app.services.production.common import dump_json, state_path
from app.services.production.config import load_pipeline_config
from app.services.production.evaluate import evaluate_pred_frame, recent_window_bounds
from app.services.production.evolve import _evo_cfg, _ic_mean, gate_pair
from app.services.production.train_ensemble import train_and_publish


DEFAULT_LABELS = [
    {
        "name": "RET1",
        "expression": "Ref($close, -2) / Ref($close, -1) - 1",
        "horizon_days": 2,
    },
    {
        "name": "RET5",
        "expression": "Ref($close, -5) / Ref($close, -1) - 1",
        "horizon_days": 5,
    },
    {
        "name": "RET20",
        "expression": "Ref($close, -20) / Ref($close, -1) - 1",
        "horizon_days": 20,
    },
]


def _cfg_with_label(cfg: dict[str, Any], label: dict[str, Any]) -> dict[str, Any]:
    return {**cfg, "label": {**(cfg.get("label") or {}), **label}}


def run_label_ab(
    cfg: dict[str, Any] | None = None,
    *,
    instruments: str | None = None,
) -> dict[str, Any]:
    cfg = cfg or load_pipeline_config()
    evo = _evo_cfg(cfg)
    labels = list((cfg.get("evolution") or {}).get("label_ab") or DEFAULT_LABELS)
    common = dict(cfg.get("label") or DEFAULT_LABELS[1])
    out: dict[str, Any] = {
        "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "common_label": common,
        "rows": [],
    }
    trained: list[dict[str, Any]] = []
    preds: dict[int, Any] = {}
    econ_cfg = _cfg_with_label(cfg, common)
    for spec in labels:
        row: dict[str, Any] = {"label": spec}
        try:
            meta = train_and_publish(
                cfg,
                dataset_kind="Alpha158",
                publish=False,
                model_names=["lightgbm"],
                label=spec,
                instruments=instruments,
            )
            pred_path = Path(meta["signal_path"])
            with pred_path.open("rb") as f:
                pred = pickle.load(f)
            if hasattr(pred, "to_frame") and not hasattr(pred, "columns"):
                pred = pred.to_frame(name="score")
            start, end = recent_window_bounds(
                econ_cfg, pred, lookback_days=int(evo.get("lookback_days") or 40)
            )
            ev = evaluate_pred_frame(econ_cfg, pred, start=start, end=end)
            row.update(
                {
                    "ok": True,
                    "train": {"asof": meta.get("asof"), "n_rows": meta.get("n_rows"),
                              "segments": meta.get("segments"), "time_contract": meta.get("time_contract")},
                    "econ_eval": ev,
                    "ic": _ic_mean(ev),
                    "hit_rate": ((ev.get("topk_main_board") or {}).get("hit_rate")),
                }
            )
            preds[id(row)] = pred
            trained.append(row)
        except Exception as e:
            row["ok"] = False
            row["error"] = str(e)
        out["rows"].append(row)
        try:
            import gc

            gc.collect()
        except Exception:
            pass

    current_name = str((cfg.get("label") or {}).get("name") or "RET5")
    current = next((r for r in trained if (r.get("label") or {}).get("name") == current_name), None)
    ranked = [r for r in trained if r.get("ic") is not None]
    ranked.sort(key=lambda r: float(r["ic"]), reverse=True)
    winner = ranked[0] if ranked else None
    out["winner"] = None if winner is None else winner.get("label")
    decision = "kept_label"
    if winner and current and winner is not current:
        # The winner was picked among several labels on this same window, so this is a
        # research finding; switching the production label needs a later, unseen window.
        g = gate_pair(econ_cfg, preds[id(current)], preds[id(winner)], evo)
        ok, reason = g["promote"], g["reason"]
        out["gate_reason"] = reason
        out["comparison"] = {k: g["short"].get(k) for k in ("status", "reason", "range", "coverage")}
        out["evidence"] = f"research:selected_among_{len(ranked)}_labels_on_same_window"
        decision = "research_winner" if ok else "rejected_label"
    elif winner and current and winner is current:
        decision = "current_label_best"
    out["decision"] = decision
    out["ok"] = True
    out["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    dump_json(state_path(cfg, "last_label_ab.json"), out)
    return out

