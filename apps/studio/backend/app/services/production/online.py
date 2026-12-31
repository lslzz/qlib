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
from app.services.production.config import load_pipeline_config
from app.services.production.datasets import build_handler_dataset, predict_to_frame
from app.services.production.fitted_state import FittedStateError
from app.services.production.publication import (
    AdmissionRefused,
    current_release_id,
    current_signal_paths,
    data_version,
    publish_release,
    read_current_meta,
)
from app.services.production.train_ensemble import (
    _ensemble_blend_params,
    combine_ensemble,
    member_drift,
)


def _sessions_after(cfg: dict[str, Any], asof: str) -> int | None:
    """Provider trading sessions strictly after ``asof``; None if no calendar."""
    cal_path = Path((cfg.get("paths") or {}).get("provider_uri") or "") / "calendars" / "day.txt"
    if not cal_path.is_file():
        return None
    day = str(pd.Timestamp(asof).date())
    return sum(1 for x in cal_path.read_text(encoding="utf-8").split() if x > day)


def _signal_age_days(cfg: dict[str, Any]) -> float | None:
    """Signal age in trading sessions behind the provider calendar; None when unknown."""
    meta = read_current_meta(cfg)
    if not meta:
        return None
    try:
        asof = meta.get("asof")
        if not asof:
            return None
        sessions = _sessions_after(cfg, asof)
        return None if sessions is None else float(sessions)
    except Exception:
        return None


def need_retrain(cfg: dict[str, Any] | None = None) -> tuple[bool, str]:
    cfg = cfg or load_pipeline_config()
    mode = (cfg.get("online") or {}).get("mode", "auto")
    if mode == "retrain":
        return True, "mode=retrain"
    if mode == "update_pred":
        return False, "mode=update_pred"
    if not current_signal_paths(cfg)["pred"].exists():
        return True, "missing_signal"
    age = _signal_age_days(cfg)
    max_age = float((cfg.get("online") or {}).get("max_signal_age_days", 2))
    if age is None:
        return False, "unknown_signal_age"
    if age > max_age:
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

    from app.services.production import admission
    from app.services.production.train_ensemble import checked_floors

    checked_floors(cfg)
    provider = cfg["paths"]["provider_uri"]
    used_version = data_version(cfg)
    admitted = None
    if admission.required(cfg):
        rep = admission.admit(cfg, held=admission.holdings())
        admitted = admission.summary(rep)
        if admitted["status"] == "blocked":
            reasons = sorted(admitted["blocked"], key=lambda r: (r != "unknown_baseline", r))
            raise DataBlocked("data_admission_blocked:" + ",".join(reasons[:8]))
        if admitted.get("data_version") and admitted["data_version"] != used_version:
            raise DataBlocked(f"admission_version:{admitted['data_version']}!=used:{used_version}")
        try:
            admission.verify(cfg, admitted, purpose="daily", used=used_version)
        except admission.AdmissionError as e:
            raise DataBlocked(str(e)) from e
    qlib.init(provider_uri=provider, region=REG_CN)
    end = calendar_end(provider)
    resumed = _resume(cfg, used_version, str(end)[:10])
    if resumed is not None:
        return resumed
    model_dir = Path(cfg["paths"]["signal_dir"]) / "models"
    base = current_release_id(cfg)
    prev = read_current_meta(cfg)
    pred_map, fitted, pinned_ensemble, built = _predict_live_members(cfg, model_dir, end)
    used = sorted(pred_map)
    norm, ema_span, weights = live_blend(cfg, prev, fitted, pinned_ensemble, used)
    if weights is None and fitted.get("mode") == "legacy_unpinned" and prev.get("models") \
            and sorted(prev["models"]) != used:
        raise FittedStateError(f"loaded members {used} differ from live {sorted(prev['models'])}; refuse to re-weight")
    scope = blend_scope(cfg, end)
    blend: dict[str, Any] = {}
    ens = combine_ensemble(pred_map, weights=weights, norm=norm, ema_span=ema_span, diagnostics=blend, scope=scope)
    _check_coverage(cfg, blend, ens)
    prev_blend = (prev.get("blend") or {}).get("blend_id")
    blend["previous_blend_id"] = prev_blend
    blend["continuous"] = prev_blend == blend["blend_id"] if prev_blend else None
    from app.services.production.universe import ExecutionScope, scopes

    meta = {
        "calendar_end": end,
        "expected_session": str(end)[:10],
        "input_data_version": used_version,
        "data_admission": admitted,
        "blend": blend,
        "member_drift": _drift(cfg, pred_map, weights),
        "execution_scope": ExecutionScope.from_cfg(cfg).describe(),
        "scope": scopes(cfg),
        "mode": "update_online_pred",
        "models": used,
        "label": cfg["label"],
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
        "generated_at": _clock(),
    }
    for k in ("trained_at", "model_data_cutoff", "segments", "time_contract", "candidate_id", "approved_by",
              "approved_at", "gate_report", "extra_feature_ids", "trained_models"):
        if k in prev:
            meta[k] = prev[k]
    try:
        return publish_release(cfg, ens, meta, producer="online_update", base=base)
    except AdmissionRefused as e:
        raise DataBlocked(str(e)) from e


def _resume(cfg: dict[str, Any], used: str | None, session: str) -> dict[str, Any] | None:
    """A retried batch (the daily script falls back under the same run id) publishes once."""
    import os

    run_id = os.environ.get("QLIB_JOB_RUN_ID")
    if not run_id or not (cfg.get("paths") or {}).get("state_dir"):
        return None
    from app.services.production import jobs, ops_state, publication

    rec = ops_state.read(jobs._batch_file(cfg, run_id))
    if not isinstance(rec, dict) or rec.get("run_id") != run_id:
        return None
    return publication.resume_release(cfg, producer="online_update", run_id=run_id, used=used, session=session)


def _drift(cfg: dict[str, Any], pred_map: dict[str, pd.DataFrame], weights: dict[str, float] | None,
           window: int = 20) -> dict[str, Any]:
    from app.services.production.evaluate import compute_ic_metrics, eligibility
    from app.services.production.evaluation_contract import _slice, normalize_index, planned_sessions
    from app.services.production.time_contract import provider_calendar

    out = member_drift(pred_map, weights, window)
    try:
        from qlib.data import D

        days = planned_sessions(cfg, provider_calendar(cfg["paths"]["provider_uri"]), lookback_days=window)
        parts = {n: _slice(normalize_index(pred_map[n]), days[0], days[-1]) for n in out["members"]}
        E, _ = eligibility(cfg, days, list(parts.values()))
        codes = sorted(set(E.get_level_values("instrument")))
        y = normalize_index(D.features(codes, [cfg["label"]["expression"]], start_time=days[0],
                                       end_time=days[-1]).iloc[:, 0])
        y = y.reindex(E)
        for n, x in parts.items():
            ic = compute_ic_metrics(x[x.index.isin(E)], y)
            out["members"][n]["rolling_ic"] = {"mean": ic["ic_mean"], "rank_mean": ic["rank_ic_mean"],
                                               "n_days": ic["n_days"]}
        out["rolling_ic_window"] = [days[0], days[-1]]
    except Exception as e:
        out["rolling_ic_error"] = f"{type(e).__name__}: {e}"
    out["warnings"] = sorted(f"{n}:{why}" for n, m in out["members"].items() for why, hit in (
        ("missing", m["missing_rate"] > 0),
        ("dispersion", m["dispersion_vs_window"] is not None and not 0.5 <= m["dispersion_vs_window"] <= 2),
        ("negative_rolling_ic", ((m.get("rolling_ic") or {}).get("mean") or 0) < 0)) if hit)
    return out


class DataBlocked(RuntimeError):
    pass


def blend_scope(cfg: dict[str, Any], end: str) -> Any:
    """The cross-section every member is normalized on."""
    from app.services.production import admission
    from app.services.production.universe import ExecutionScope

    scope = ExecutionScope.from_cfg(cfg, tradeable_only=False)
    why = scope.unknown_on(str(end)[:10])
    if why and (admission.required(cfg) or (cfg.get("market") or {}).get("require_scope")):
        raise FittedStateError(f"execution scope {scope.pool} unavailable on {end}: {why}")
    return None if why else scope


def _check_coverage(cfg: dict[str, Any], blend: dict[str, Any], pred: pd.DataFrame | None = None) -> None:
    from app.services.production.train_ensemble import enforce_coverage

    enforce_coverage(cfg, blend, pred)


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
    return (read_current_meta(cfg).get("fitted_state") or {}).get("mode")


def _predict_live_members(
    cfg: dict[str, Any], model_dir: Path, end: str
) -> tuple[dict[str, pd.DataFrame], dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
    """Predict every live member on the pinned dataset; any failure aborts the publish.

    Returns ``(pred_map, fitted_state_info, pinned_ensemble_or_None, built_like)``.
    """
    from app.services.production import fitted_state as fs

    manifest = fs.read_manifest(model_dir)
    if manifest is not None:
        frozen = manifest.get("extra_feature_exprs") or manifest.get("extra_feature_ids") or {}
        if frozen:
            from app.services.production.factor_promote import frozen_feature_problems

            held = frozen_feature_problems(cfg, frozen)
            if held:
                raise fs.FittedStateError(f"frozen features are no longer trusted: {', '.join(held)}")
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
            "extra_feature_ids": manifest.get("extra_feature_ids"),
        }
    else:
        if _live_meta_fitted_mode(cfg) == "pinned":
            raise fs.FittedStateError("live signal was pinned but the model dir has no manifest (partial copy?)")
        # Pre-manifest dir: only safe when inference has no fitted processor state.
        # Pin feature set to live signal meta so dim matches saved models.
        built = build_handler_dataset(cfg, end, align_signal_meta=True)
        if built.get("extra_feature_exprs"):
            from app.services.production.factor_promote import frozen_feature_problems

            held = frozen_feature_problems(cfg, built["extra_feature_exprs"])
            if held:
                raise fs.FittedStateError(f"frozen features are no longer trusted: {', '.join(held)}")
        dataset = built["dataset"]
        stateful = fs.stateful_infer_processors(dataset.handler)
        if stateful:
            raise fs.FittedStateError(
                f"models have no saved fitted state and inference needs fitted processors {stateful}; "
                "retrain into a candidate instead of re-fitting"
            )
        schema = fs.feature_schema(dataset.handler)
        prev_schema = (read_current_meta(cfg).get("fitted_state") or {}).get("feature_schema_sha256")
        if prev_schema and prev_schema != schema["sha256"]:
            raise fs.FittedStateError("legacy model feature schema changed; refuse to re-infer")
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
    # Rolling is a research candidate and never part of the daily update.
    rolling_error = "rolling_isolated" if (cfg.get("online") or {}).get("prefer_rolling_online") else None

    # The daily path never trains into live: a wanted retrain is only reported, and
    # candidates go live only through validation and approval in candidates.py.
    retrain, reason = need_retrain(cfg)
    decision = {
        "retrain": False,
        "retrain_wanted": retrain,
        "reason": reason,
        "rolling_error": rolling_error,
    }
    try:
        if (cfg.get("paths") or {}).get("signal_dir"):
            from app.services.production.candidates import settle_interrupted

            settle_interrupted(cfg)
        meta = update_online_pred(cfg)
    except Exception as e:
        age = _signal_age_days(cfg)
        state = ("data_blocked" if isinstance(e, DataBlocked) else
                 "model_missing" if isinstance(e, FileNotFoundError) else
                 "model_invalid" if isinstance(e, (FittedStateError, ValueError)) else "inference_failed")
        return {
            "ok": False,
            "status": state,
            "error": f"update_failed:{e}",
            "signal_age_sessions": age,
            "signal_age_unknown": age is None,
            "online_decision": decision,
        }
    meta["ok"] = True
    meta["online_decision"] = decision
    return meta


def _clock() -> str:
    from app.services.production.publication import clock

    return clock()
