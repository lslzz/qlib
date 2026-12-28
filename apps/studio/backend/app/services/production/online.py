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
from app.services.production.fitted_state import FittedStateError
from app.services.production.train_ensemble import (
    _ensemble_blend_params,
    average_ensemble,
    _atomic_pickle,
    _atomic_text,
    combine_ensemble,
)
from app.services.production.universe import filter_pred_tradeable


def _sessions_after(cfg: dict[str, Any], asof: str) -> int | None:
    """Provider trading sessions strictly after ``asof``; None if no calendar."""
    cal_path = Path((cfg.get("paths") or {}).get("provider_uri") or "") / "calendars" / "day.txt"
    if not cal_path.is_file():
        return None
    day = str(pd.Timestamp(asof).date())
    return sum(1 for x in cal_path.read_text(encoding="utf-8").split() if x > day)


def _signal_age_days(cfg: dict[str, Any]) -> float | None:
    """Signal age in trading sessions behind the provider calendar.

    Falls back to natural days only when the provider calendar is unavailable,
    so a Friday signal on Monday is 1 session old, not 3 days.
    """
    meta_p = signal_meta_path(cfg)
    if not meta_p.exists():
        return None
    try:
        import json

        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        asof = meta.get("asof")
        if not asof:
            return None
        sessions = _sessions_after(cfg, asof)
        if sessions is not None:
            return float(sessions)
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
    model_dir = Path(cfg["paths"]["signal_dir"]) / "models"
    import json

    prev: dict = {}
    meta_path = signal_meta_path(cfg)
    if meta_path.exists():
        try:
            prev = json.loads(meta_path.read_text(encoding="utf-8")) or {}
        except Exception:
            prev = {}
    pred_map, fitted, pinned_ensemble, built = _predict_live_members(cfg, model_dir, end)
    used = sorted(pred_map)
    norm, ema_span, weights = live_blend(cfg, prev, fitted, pinned_ensemble, used)
    ens = combine_ensemble(pred_map, weights=weights, norm=norm, ema_span=ema_span)
    ens_t = filter_pred_tradeable(ens, cfg)
    out = signal_pred_path(cfg)
    _atomic_pickle(out, ens)
    _atomic_pickle(out.parent / "pred_tradeable.pkl", ens_t)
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
        "fitted_state": fitted,
    }
    _atomic_text(meta_path, json.dumps(meta, ensure_ascii=False, indent=2))
    return meta


def live_blend(
    cfg: dict[str, Any],
    prev: dict[str, Any],
    fitted: dict[str, Any],
    pinned_ensemble: dict[str, Any] | None,
    members: list[str],
) -> tuple[str, int, dict[str, float] | None]:
    """(norm, ema_span, weights) for the live members.

    Signal-meta blend params (e.g. adapted weights) apply only when they were
    produced on this same fitted state; otherwise the manifest's are used.
    Weights must cover exactly ``members``: a partial set is refused, never
    silently re-normalized over whoever loaded.
    """
    prev_fit = prev.get("fitted_state") or {}
    same_fit = pinned_ensemble is None or all(
        prev_fit.get(k) is not None and prev_fit.get(k) == fitted.get(k) for k in ("fingerprint", "members_digest")
    )
    src = (
        {"norm": prev.get("ensemble_norm"), "ema_span": prev.get("ensemble_ema_span"),
         "weights": prev.get("ensemble_weights")}
        if same_fit
        else dict(pinned_ensemble or {})
    )
    cfg_norm, cfg_ema, _, _, _, _ = _ensemble_blend_params(cfg)
    norm = str(src.get("norm") or (pinned_ensemble or {}).get("norm") or cfg_norm)
    ema_span = int(src.get("ema_span") or (pinned_ensemble or {}).get("ema_span") or cfg_ema)
    weights = next(
        (w for w in (src.get("weights"), (pinned_ensemble or {}).get("weights")) if isinstance(w, dict)), None
    )
    if weights is not None and set(weights) != set(members):
        raise FittedStateError(
            f"ensemble weights {sorted(weights)} do not match loaded members {sorted(members)}; refuse to re-weight"
        )
    return norm, ema_span, weights


def _live_meta_fitted_mode(cfg: dict[str, Any]) -> str | None:
    import json

    try:
        meta = json.loads(signal_meta_path(cfg).read_text(encoding="utf-8")) or {}
    except Exception:
        return None
    return (meta.get("fitted_state") or {}).get("mode")


def _predict_live_members(
    cfg: dict[str, Any], model_dir: Path, end: str
) -> tuple[dict[str, pd.DataFrame], dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
    """Predict every live member on the pinned dataset; any failure aborts the publish.

    Returns ``(pred_map, fitted_state_info, pinned_ensemble_or_None, built_like)``.
    """
    from app.services.production import fitted_state as fs

    manifest = fs.read_manifest(model_dir)
    if manifest is not None:
        members = fs.load_members(model_dir, manifest)
        test_start = ((manifest.get("segments") or {}).get("test") or [None])[0] or cfg["segments"]["test_start"]
        dataset = fs.load_fitted_dataset(model_dir, manifest, start=str(test_start), end=end)
        fitted = {
            "mode": "pinned",
            "fingerprint": manifest["fitted_fingerprint"],
            "members_digest": fs.members_digest(manifest["members"]),
            "feature_schema_sha256": manifest["feature_schema"]["sha256"],
            "members": sorted(members),
        }
        ensemble = manifest.get("ensemble") or None
        built = {
            "extra_features": manifest.get("extra_features"),
            "handler_class": manifest.get("handler_class"),
            "instruments": manifest.get("instruments"),
        }
    else:
        if _live_meta_fitted_mode(cfg) == "pinned":
            raise fs.FittedStateError("live signal was pinned but the model dir has no manifest (partial copy?)")
        # Pre-manifest dir: only safe when inference has no fitted processor state.
        # Pin feature set to live signal meta so dim matches saved models.
        built = build_handler_dataset(cfg, end, align_signal_meta=True)
        dataset = built["dataset"]
        stateful = fs.stateful_infer_processors(dataset.handler)
        if stateful:
            raise fs.FittedStateError(
                f"models have no saved fitted state and inference needs fitted processors {stateful}; "
                "retrain into a candidate instead of re-fitting"
            )
        schema = fs.feature_schema(dataset.handler)
        members = {}
        for path in sorted(model_dir.glob("*.pkl")):
            with path.open("rb") as f:
                members[path.stem] = pickle.load(f)
        if not members:
            raise FileNotFoundError("no saved models for online update")
        for name, model in members.items():
            fs.check_member_schema(name, model, schema)
        fitted = {
            "mode": "legacy_unpinned",
            "feature_schema_sha256": schema["sha256"],
            "members": sorted(members),
        }
        ensemble = None
    pred_map: dict[str, pd.DataFrame] = {}
    for name, model in members.items():
        try:
            pred_map[name] = predict_to_frame(model, dataset)
        except Exception as e:
            raise fs.FittedStateError(f"{name}: predict failed, live signal left untouched: {e}") from e
    return pred_map, fitted, ensemble, built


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

    # The daily path never trains into live: a wanted retrain is only reported, and
    # candidates go through the evolve challenger gate or an explicit `train --publish`.
    retrain, reason = need_retrain(cfg)
    decision = {
        "retrain": False,
        "retrain_wanted": retrain,
        "reason": reason,
        "rolling_error": rolling_error,
    }
    try:
        meta = update_online_pred(cfg)
    except Exception as e:
        return {
            "ok": False,
            "error": f"update_failed:{e}",
            "signal_age_sessions": _signal_age_days(cfg),
            "online_decision": decision,
        }
    meta["ok"] = True
    meta["online_decision"] = decision
    return meta
