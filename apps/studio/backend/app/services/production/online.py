"""Route 4: online layer — Rolling OnlineManager preferred, else pred update / retrain.

Inspired by qlib.workflow.online (OnlineManager / OnlineToolR).
"""

from __future__ import annotations

import pickle
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from app.services.production.common import calendar_end
from app.services.production.config import load_pipeline_config, signal_meta_path, signal_pred_path
from app.services.production.datasets import build_handler_dataset, predict_to_frame
from app.services.production.train_ensemble import (
    _ensemble_blend_params,
    average_ensemble,
    combine_ensemble,
    train_and_publish,
)
from app.services.production.universe import filter_pred_tradeable


def _signal_age_days(cfg: dict[str, Any]) -> float | None:
    meta_p = signal_meta_path(cfg)
    if not meta_p.exists():
        return None
    try:
        import json

        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        asof = meta.get("asof")
        if not asof:
            return None
        return float((pd.Timestamp(datetime.now().date()) - pd.Timestamp(asof)).days)
    except Exception:
        return None


def need_retrain(cfg: dict[str, Any] | None = None) -> tuple[bool, str]:
    cfg = cfg or load_pipeline_config()
    mode = (cfg.get("online") or {}).get("mode", "auto")
    if mode == "retrain":
        return True, "mode=retrain"
    if mode == "update_pred":
        return False, "mode=update_pred"
    if not signal_pred_path(cfg).exists():
        return True, "missing_signal"
    age = _signal_age_days(cfg)
    max_age = float((cfg.get("online") or {}).get("max_signal_age_days", 2))
    if age is None or age > max_age:
        return True, f"stale_or_unknown_age:{age}"
    weekday = datetime.now().weekday()
    if weekday == int((cfg.get("online") or {}).get("retrain_weekday", 6)):
        return True, "scheduled_retrain_weekday"
    model_dir = Path(cfg["paths"]["signal_dir"]) / "models"
    if not any(model_dir.glob("*.pkl")):
        return True, "missing_models"
    return False, "incremental_ok"


def update_online_pred(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Reload saved models, rebuild dataset to latest calendar, republish ensemble pred."""
    cfg = cfg or load_pipeline_config()
    import qlib
    from qlib.constant import REG_CN

    provider = cfg["paths"]["provider_uri"]
    qlib.init(provider_uri=provider, region=REG_CN)
    end = calendar_end(provider)
    # Pin feature set to live signal meta so dim matches saved models
    # (promoted factors may have grown since last successful train).
    built = build_handler_dataset(cfg, end, align_signal_meta=True)
    dataset = built["dataset"]
    model_dir = Path(cfg["paths"]["signal_dir"]) / "models"
    pred_map: dict[str, pd.DataFrame] = {}
    used = []
    predict_errors: dict[str, str] = {}
    for path in sorted(model_dir.glob("*.pkl")):
        with path.open("rb") as f:
            model = pickle.load(f)
        name = path.stem
        try:
            pred_map[name] = predict_to_frame(model, dataset)
            used.append(name)
        except Exception as e:
            predict_errors[name] = str(e)
            continue
    if predict_errors and not pred_map:
        raise RuntimeError(f"online predict failed for all models: {predict_errors}")
    if not pred_map:
        raise FileNotFoundError("no saved models for online update")
    import json

    prev: dict = {}
    meta_path = signal_meta_path(cfg)
    if meta_path.exists():
        try:
            prev = json.loads(meta_path.read_text(encoding="utf-8")) or {}
        except Exception:
            prev = {}
    cfg_norm, cfg_ema, _, _, _, _ = _ensemble_blend_params(cfg)
    norm = str(prev.get("ensemble_norm") or cfg_norm)
    ema_span = int(prev.get("ensemble_ema_span") or cfg_ema)
    weights = prev.get("ensemble_weights") if isinstance(prev.get("ensemble_weights"), dict) else None
    ens = combine_ensemble(pred_map, weights=weights, norm=norm, ema_span=ema_span)
    ens_t = filter_pred_tradeable(ens, cfg)
    out = signal_pred_path(cfg)
    with out.open("wb") as f:
        pickle.dump(ens, f)
    with (out.parent / "pred_tradeable.pkl").open("wb") as f:
        pickle.dump(ens_t, f)
    asof = str(pd.Timestamp(ens.index.get_level_values("datetime").max()).date())
    meta = {
        "published_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "asof": asof,
        "calendar_end": end,
        "mode": "update_online_pred",
        "models": used,
        "label": cfg["label"],
        "signal_path": str(out),
        "n_rows": int(len(ens)),
        # Preserve train-time feature + ensemble contract so later online/adapt stays aligned.
        "extra_features": built.get("extra_features")
        if built.get("extra_features") is not None
        else prev.get("extra_features"),
        "handler_class": built.get("handler_class") or prev.get("handler_class"),
        "feature_dim_hint": 158 + len(built.get("extra_features") or prev.get("extra_features") or []),
        "dataset": prev.get("dataset"),
        "instruments": prev.get("instruments") or built.get("instruments"),
        "lgb_kwargs_applied": prev.get("lgb_kwargs_applied"),
        "promoted_at": prev.get("promoted_at"),
        "ensemble_method": prev.get("ensemble_method") or (cfg.get("ensemble") or {}).get("method"),
        "ensemble_norm": norm,
        "ensemble_ema_span": ema_span,
        "ensemble_weights": weights,
        "valid_model_metrics": prev.get("valid_model_metrics"),
    }
    if predict_errors:
        meta["predict_errors"] = predict_errors
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def run_online_step(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_pipeline_config()
    # Capability #1: if Rolling OnlineManager already bootstrapped, prefer routine.
    # first_train is heavy — only via CLI `rolling-online first` / verify-all.
    rolling_error = None
    if (cfg.get("online") or {}).get("prefer_rolling_online") and (
        (cfg.get("capabilities") or {}).get("rolling_online") or {}
    ).get("enabled", True):
        try:
            from app.services.production.rolling_online import _manager_path, routine

            if _manager_path(cfg).exists():
                meta = routine(cfg)
                meta["online_decision"] = {"retrain": False, "reason": "rolling_online_routine"}
                # Rolling routine writes pred_rolling.pkl without overwriting live champion;
                # ensure live champion pred_latest.pkl also advances to latest calendar_end.
                pub = meta.get("published") or {}
                if not pub.get("published_live"):
                    try:
                        import json

                        end = calendar_end(cfg["paths"]["provider_uri"])
                        live_asof = None
                        if signal_meta_path(cfg).exists():
                            live_asof = (
                                json.loads(signal_meta_path(cfg).read_text(encoding="utf-8")) or {}
                            ).get("asof")
                        if not live_asof or str(live_asof) < str(end):
                            meta["champion_online_update"] = update_online_pred(cfg)
                    except Exception as ue:
                        meta["champion_online_update_error"] = str(ue)
                return meta
        except Exception as e:
            rolling_error = str(e)

    retrain, reason = need_retrain(cfg)
    if retrain:
        meta = train_and_publish(cfg)
        meta["online_decision"] = {"retrain": True, "reason": reason, "rolling_error": rolling_error}
        return meta
    try:
        meta = update_online_pred(cfg)
        meta["online_decision"] = {"retrain": False, "reason": reason, "rolling_error": rolling_error}
        return meta
    except Exception as e:
        meta = train_and_publish(cfg)
        meta["online_decision"] = {
            "retrain": True,
            "reason": f"update_failed:{e}",
            "rolling_error": rolling_error,
        }
        return meta
