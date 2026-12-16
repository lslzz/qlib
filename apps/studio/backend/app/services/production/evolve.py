"""Champion/challenger evolution loop (Online Serving–style).

Daily path:
  1) sync instruments → online routine/update → backfill/eval
  2) append IC trajectory
  3) adapt ensemble weights by recent per-model IC (light daily evolve)
  4) when due: full challenger retrain gated by recent-window IC lift
  5) auto-promote newly accepted factors (optional)

Promotion never happens blindly — challenger must beat champion on the
same recent labeled window (official OnlineManager promotes new rolling
models; we add an explicit accuracy gate on top).
"""

from __future__ import annotations

import json
import pickle
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.services.production.common import dump_json, ensure_qlib, state_path
from app.services.production.config import load_pipeline_config, signal_meta_path, signal_pred_path
from app.services.production.evaluate import (
    compute_ic_metrics,
    evaluate_pred_frame,
    recent_window_bounds,
)
from app.services.production.universe import filter_pred_tradeable


def _evo_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    defaults = {
        "enabled": True,
        "challenger_every_n_days": 5,
        "lookback_days": 40,
        "promote_min_ic_lift": 0.001,
        "promote_min_icir_lift": -0.02,
        "force_challenger_on_ic_drop": 0.008,
        "auto_factor_promote": True,
        "auto_factor_promote_max": 8,
        "adapt_ensemble_weights": True,
        "adapt_temperature": 8.0,
        "adapt_min_ic_lift": 0.0005,
        "record_ic_history": True,
        "sync_instruments_on_daily": True,
        "daily_signal_challengers": True,
        "daily_portfolio_refresh": True,
        "snapshot_dir": "champion_snapshot",
    }
    raw = dict(cfg.get("evolution") or {})
    defaults.update(raw)
    return defaults


def ic_history_path(cfg: dict[str, Any]) -> Path:
    return Path(cfg["paths"]["report_dir"]) / "ic_history.jsonl"


def append_ic_history(cfg: dict[str, Any], eval_row: dict[str, Any]) -> None:
    evo = _evo_cfg(cfg)
    if not evo.get("record_ic_history", True):
        return
    path = ic_history_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    ic_mb = (eval_row or {}).get("ic_main_board") or {}
    topk = (eval_row or {}).get("topk_main_board") or {}
    rec = {
        "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "asof": ((eval_row or {}).get("range") or {}).get("end"),
        "ic_mean": ic_mb.get("ic_mean"),
        "icir": ic_mb.get("icir"),
        "rank_ic_mean": ic_mb.get("rank_ic_mean"),
        "topk_hit_rate": topk.get("hit_rate"),
        "n_days": ic_mb.get("n_days"),
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _read_ic_history(cfg: dict[str, Any], n: int = 60) -> list[dict[str, Any]]:
    path = ic_history_path(cfg)
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    return rows[-n:]


def _champion_dir(cfg: dict[str, Any]) -> Path:
    evo = _evo_cfg(cfg)
    p = Path(cfg["paths"]["state_dir"]) / str(evo.get("snapshot_dir") or "champion_snapshot")
    p.mkdir(parents=True, exist_ok=True)
    return p


def snapshot_champion(cfg: dict[str, Any]) -> dict[str, Any]:
    """Freeze current production signal + models before a challenger train."""
    signal_dir = Path(cfg["paths"]["signal_dir"])
    snap = _champion_dir(cfg)
    models_src = signal_dir / "models"
    models_dst = snap / "models"
    if models_dst.exists():
        shutil.rmtree(models_dst)
    if models_src.exists():
        shutil.copytree(models_src, models_dst)
    copied: list[str] = []
    for name in ("pred_latest.pkl", "pred_tradeable.pkl", "pred_latest.meta.json"):
        src = signal_dir / name
        if src.exists():
            shutil.copy2(src, snap / name)
            copied.append(name)
    meta = {
        "snapshotted_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "copied": copied,
        "n_models": len(list(models_dst.glob("*.pkl"))) if models_dst.exists() else 0,
    }
    dump_json(snap / "snapshot_meta.json", meta)
    return meta


def keep_stronger_champion(cfg: dict[str, Any]) -> dict[str, Any]:
    """If rolling/online publish is weaker than the last gated champion, restore and refresh."""
    snap = _champion_dir(cfg)
    snap_pred_path = snap / "pred_latest.pkl"
    if not snap_pred_path.exists() or not signal_pred_path(cfg).exists():
        return {"ok": True, "skipped": True, "reason": "no_snapshot_or_signal"}

    live = _load_pred_any(signal_pred_path(cfg))
    champ = _load_pred_any(snap_pred_path)
    live_ev = evaluate_recent_window(cfg, live)
    champ_ev = evaluate_recent_window(cfg, champ)
    live_ic = _ic_mean(live_ev)
    champ_ic = _ic_mean(champ_ev)
    out: dict[str, Any] = {
        "live_eval": {"ic_main_board": (live_ev or {}).get("ic_main_board"), "range": (live_ev or {}).get("range")},
        "champion_eval": {"ic_main_board": (champ_ev or {}).get("ic_main_board"), "range": (champ_ev or {}).get("range")},
        "live_ic": live_ic,
        "champion_ic": champ_ic,
    }
    if live_ic is None or champ_ic is None:
        out.update({"ok": True, "decision": "keep_live", "reason": "ic_missing"})
        return out
    # Require live to beat champion; otherwise restore gated champion.
    min_lift = float(_evo_cfg(cfg).get("promote_min_ic_lift") or 0.0)
    if live_ic >= champ_ic + min_lift:
        snapshot_champion(cfg)  # live became the new champion
        out.update({"ok": True, "decision": "keep_live", "reason": f"live_ic={live_ic:.6f}>=champ+{min_lift}"})
        return out

    restored = restore_champion(cfg)
    refresh = None
    refresh_error = None
    try:
        from app.services.production.online import update_online_pred

        refresh = update_online_pred(cfg)
    except Exception as e:
        refresh_error = str(e)
    out.update(
        {
            "ok": True,
            "decision": "restored_champion",
            "reason": f"live_ic={live_ic:.6f} < champ_ic={champ_ic:.6f}+{min_lift}",
            "restored": restored,
            "refresh": refresh,
            "refresh_error": refresh_error,
        }
    )
    return out


def restore_champion(cfg: dict[str, Any]) -> dict[str, Any]:
    signal_dir = Path(cfg["paths"]["signal_dir"])
    snap = _champion_dir(cfg)
    if not (snap / "pred_latest.pkl").exists():
        return {"ok": False, "error": "no champion snapshot"}
    models_src = snap / "models"
    models_dst = signal_dir / "models"
    if models_dst.exists():
        shutil.rmtree(models_dst)
    if models_src.exists():
        shutil.copytree(models_src, models_dst)
    restored: list[str] = []
    for name in ("pred_latest.pkl", "pred_tradeable.pkl", "pred_latest.meta.json"):
        src = snap / name
        if src.exists():
            shutil.copy2(src, signal_dir / name)
            restored.append(name)
    return {"ok": True, "restored": restored}


def _promote_challenger_artifacts(
    cfg: dict[str, Any],
    *,
    kind: str,
    pred_path: Path,
    train_meta: dict[str, Any],
) -> dict[str, Any]:
    """Copy gated challenger models/signal into production paths."""
    from app.services.production.universe import filter_pred_tradeable

    signal_dir = Path(cfg["paths"]["signal_dir"])
    src_models = signal_dir / "models_challenger" / kind.lower()
    dst_models = signal_dir / "models"
    if src_models.exists():
        if dst_models.exists():
            shutil.rmtree(dst_models)
        shutil.copytree(src_models, dst_models)
    pred = _load_pred_any(pred_path)
    shutil.copy2(pred_path, signal_pred_path(cfg))
    tradeable = filter_pred_tradeable(pred, cfg)
    with (signal_dir / "pred_tradeable.pkl").open("wb") as f:
        pickle.dump(tradeable, f)
    meta = dict(train_meta)
    meta["publish"] = True
    meta["promoted_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    meta["signal_path"] = str(signal_pred_path(cfg))
    signal_meta_path(cfg).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (Path(cfg["paths"]["state_dir"]) / "last_train.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"ok": True, "models": str(dst_models), "signal": str(signal_pred_path(cfg))}


def _load_pred_any(path: Path) -> pd.DataFrame:
    with path.open("rb") as f:
        pred = pickle.load(f)
    if isinstance(pred, pd.Series):
        return pred.to_frame(name="score")
    if isinstance(pred, pd.DataFrame):
        if "score" not in pred.columns:
            num = pred.select_dtypes("number").columns
            pred = pred.rename(columns={num[0]: "score"})
        return pred[["score"]]
    raise TypeError(type(pred))


def evaluate_recent_window(
    cfg: dict[str, Any],
    pred: pd.DataFrame | None = None,
    *,
    lookback_days: int | None = None,
) -> dict[str, Any]:
    """IC / TopK on the most recent labeled window (excludes incomplete horizon)."""
    evo = _evo_cfg(cfg)
    lb = int(lookback_days or evo.get("lookback_days") or 40)
    if pred is None:
        pred = _load_pred_any(signal_pred_path(cfg))
    start, end = recent_window_bounds(cfg, pred, lookback_days=lb)
    return evaluate_pred_frame(cfg, pred, start=start, end=end)


def _ic_mean(ev: dict[str, Any]) -> float | None:
    return ((ev or {}).get("ic_main_board") or {}).get("ic_mean")


def _icir(ev: dict[str, Any]) -> float | None:
    return ((ev or {}).get("ic_main_board") or {}).get("icir")


def should_run_challenger(cfg: dict[str, Any], *, force: bool = False) -> tuple[bool, str]:
    evo = _evo_cfg(cfg)
    if force:
        return True, "force"
    if not evo.get("enabled", True):
        return False, "evolution_disabled"
    last = _read_json(state_path(cfg, "last_evolve.json")) or {}
    last_chal = last.get("last_challenger_at") or last.get("challenger", {}).get("finished_at")
    every = max(1, int(evo.get("challenger_every_n_days") or 5))
    if last_chal:
        try:
            age = (pd.Timestamp(datetime.now().date()) - pd.Timestamp(str(last_chal)[:10])).days
            if age < every:
                # Still allow force via IC drop
                hist = _read_ic_history(cfg, n=max(every * 2, 10))
                drop = float(evo.get("force_challenger_on_ic_drop") or 0)
                if drop > 0 and len(hist) >= 4:
                    recent = [r.get("ic_mean") for r in hist[-3:] if r.get("ic_mean") is not None]
                    prior = [r.get("ic_mean") for r in hist[-6:-3] if r.get("ic_mean") is not None]
                    if recent and prior and (float(np.mean(prior)) - float(np.mean(recent))) >= drop:
                        return True, f"ic_drop:{float(np.mean(prior)) - float(np.mean(recent)):.4f}"
                return False, f"cooldown:{age}<{every}"
        except Exception:
            pass
    else:
        # Warm up with light daily adapt + IC history before first full retrain.
        hist = _read_ic_history(cfg, n=every + 1)
        if len(hist) < every:
            return False, f"warmup_history:{len(hist)}<{every}"
        return True, "first_challenger"
    return True, f"due_every_{every}d"


def gate_promote(
    champion_ev: dict[str, Any],
    challenger_ev: dict[str, Any],
    evo: dict[str, Any],
) -> tuple[bool, str]:
    c_ic, n_ic = _ic_mean(champion_ev), _ic_mean(challenger_ev)
    c_ir, n_ir = _icir(champion_ev), _icir(challenger_ev)
    if n_ic is None:
        return False, "challenger_ic_missing"
    if c_ic is None:
        return True, "champion_ic_missing_accept"
    min_lift = float(evo.get("promote_min_ic_lift") or 0.0)
    min_ir = float(evo.get("promote_min_icir_lift") or -1.0)
    ic_ok = n_ic >= c_ic + min_lift
    ir_ok = True if (c_ir is None or n_ir is None) else (n_ir >= c_ir + min_ir)
    if ic_ok and ir_ok:
        return True, f"ic_lift={n_ic - c_ic:.6f};icir_delta={(0 if c_ir is None or n_ir is None else n_ir - c_ir):.6f}"
    return False, f"reject:ic={n_ic:.6f} vs {c_ic:.6f};icir={n_ir} vs {c_ir}"


def run_challenger_retrain(cfg: dict[str, Any] | None = None, *, force: bool = False) -> dict[str, Any]:
    """Train a challenger ensemble; promote only if recent-window IC improves."""
    cfg = cfg or load_pipeline_config()
    evo = _evo_cfg(cfg)
    due, reason = should_run_challenger(cfg, force=force)
    out: dict[str, Any] = {
        "action": "challenger",
        "due": due,
        "due_reason": reason,
        "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    if not due:
        out["ok"] = True
        out["skipped"] = True
        return out

    # Evaluate current champion on window before mutating.
    try:
        champ_pred = _load_pred_any(signal_pred_path(cfg))
        champ_ev = evaluate_recent_window(cfg, champ_pred)
    except Exception as e:
        out["ok"] = False
        out["error"] = f"champion_eval_failed:{e}"
        return out

    snap = snapshot_champion(cfg)
    out["snapshot"] = snap

    from app.services.production.train_ensemble import train_and_publish

    kind = str(((cfg.get("capabilities") or {}).get("dataset") or "Alpha158"))
    tag = kind.lower().replace("alpha", "a")
    chal_pred_path = Path(cfg["paths"]["signal_dir"]) / f"pred_{tag}.pkl"
    try:
        # Keep live champion untouched until the IC gate decides.
        train_meta = train_and_publish(cfg, publish=False)
        out["train"] = {
            "trained_models": train_meta.get("trained_models"),
            "skipped_models": train_meta.get("skipped_models"),
            "asof": train_meta.get("asof"),
            "dataset": train_meta.get("dataset"),
            "handler_class": train_meta.get("handler_class"),
            "instruments": train_meta.get("instruments"),
            "lgb_kwargs_applied": train_meta.get("lgb_kwargs_applied"),
            "publish": False,
        }
        chal_pred = _load_pred_any(chal_pred_path)
        chal_ev = evaluate_recent_window(cfg, chal_pred)
    except Exception as e:
        restore_champion(cfg)
        out["ok"] = False
        out["error"] = f"challenger_train_failed:{e}"
        out["restored"] = True
        return out

    promote, gate_reason = gate_promote(champ_ev, chal_ev, evo)
    out["champion_eval"] = champ_ev
    out["challenger_eval"] = chal_ev
    out["promote"] = promote
    out["gate_reason"] = gate_reason
    if promote:
        _promote_challenger_artifacts(cfg, kind=kind, pred_path=chal_pred_path, train_meta=train_meta)
        snapshot_champion(cfg)
        out["decision"] = "promoted"
        out["promoted_from"] = str(chal_pred_path)
    else:
        restore_champion(cfg)
        out["decision"] = "kept_champion"
        out["restored"] = True
    out["ok"] = True
    out["last_challenger_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    out["finished_at"] = out["last_challenger_at"]
    return out


def _softmax(xs: np.ndarray, temperature: float) -> np.ndarray:
    t = max(float(temperature), 1e-6)
    z = xs / t
    z = z - np.max(z)
    e = np.exp(z)
    s = e.sum()
    if s <= 0:
        return np.ones_like(xs) / len(xs)
    return e / s


def adapt_ensemble_weights(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Reweight saved models by recent IC; publish only if gated lift vs equal-weight."""
    cfg = cfg or load_pipeline_config()
    evo = _evo_cfg(cfg)
    out: dict[str, Any] = {
        "action": "adapt_weights",
        "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    if not evo.get("adapt_ensemble_weights", True):
        out["ok"] = True
        out["skipped"] = True
        out["reason"] = "disabled"
        return out

    ensure_qlib(cfg)
    from app.services.production.datasets import build_handler_dataset, predict_to_frame
    from app.services.production.common import calendar_end

    model_dir = Path(cfg["paths"]["signal_dir"]) / "models"
    models = sorted(model_dir.glob("*.pkl"))
    if len(models) < 2:
        out["ok"] = True
        out["skipped"] = True
        out["reason"] = "need>=2_models"
        return out

    end = calendar_end(cfg["paths"]["provider_uri"])
    built = build_handler_dataset(cfg, end)
    dataset = built["dataset"]
    pred_map: dict[str, pd.DataFrame] = {}
    model_ics: dict[str, float] = {}
    lb = int(evo.get("lookback_days") or 40)

    for path in models:
        with path.open("rb") as f:
            model = pickle.load(f)
        name = path.stem
        try:
            pred = predict_to_frame(model, dataset)
        except Exception as e:
            out.setdefault("predict_errors", {})[name] = str(e)
            continue
        pred_map[name] = pred
        try:
            ev = evaluate_recent_window(cfg, pred, lookback_days=lb)
            ic = _ic_mean(ev)
            if ic is not None:
                model_ics[name] = float(ic)
        except Exception as e:
            out.setdefault("eval_errors", {})[name] = str(e)

    if len(pred_map) < 2 or len(model_ics) < 2:
        out["ok"] = True
        out["skipped"] = True
        out["reason"] = "insufficient_model_ics"
        out["model_ics"] = model_ics
        return out

    # Equal-weight baseline (same as production AverageEnsemble)
    from app.services.production.train_ensemble import average_ensemble

    equal = average_ensemble(pred_map)
    equal_ev = evaluate_recent_window(cfg, equal, lookback_days=lb)

    names = list(model_ics.keys())
    ics = np.array([model_ics[n] for n in names], dtype=float)
    # Floor negative IC models lightly so they don't dominate via softmin
    ics_pos = np.maximum(ics, 0.0)
    if float(ics_pos.sum()) <= 1e-12:
        out["ok"] = True
        out["skipped"] = True
        out["reason"] = "all_model_ic_nonpositive"
        out["model_ics"] = model_ics
        return out
    weights = _softmax(ics_pos, float(evo.get("adapt_temperature") or 8.0))
    weight_map = {n: float(w) for n, w in zip(names, weights)}

    # Weighted zscore ensemble
    frames = []
    for n in names:
        frames.append(pred_map[n]["score"].rename(n))
    wide = pd.concat(frames, axis=1)

    def _z(g: pd.DataFrame) -> pd.DataFrame:
        return (g - g.mean()) / (g.std(ddof=0).replace(0, np.nan))

    if isinstance(wide.index, pd.MultiIndex) and "datetime" in (wide.index.names or []):
        z = wide.groupby(level="datetime", group_keys=False).apply(_z)
    else:
        z = _z(wide)
    w = pd.Series(weight_map)
    weighted = z.mul(w, axis=1).sum(axis=1).to_frame(name="score").sort_index()
    weighted_ev = evaluate_recent_window(cfg, weighted, lookback_days=lb)

    promote, gate_reason = gate_promote(
        equal_ev,
        weighted_ev,
        {
            "promote_min_ic_lift": float(evo.get("adapt_min_ic_lift") or 0.0005),
            "promote_min_icir_lift": float(evo.get("promote_min_icir_lift") or -0.02),
        },
    )
    out.update(
        {
            "ok": True,
            "model_ics": model_ics,
            "weights": weight_map,
            "equal_eval": equal_ev,
            "weighted_eval": weighted_ev,
            "promote": promote,
            "gate_reason": gate_reason,
        }
    )
    if promote:
        ens_t = filter_pred_tradeable(weighted, cfg)
        out_path = signal_pred_path(cfg)
        with out_path.open("wb") as f:
            pickle.dump(weighted, f)
        with (out_path.parent / "pred_tradeable.pkl").open("wb") as f:
            pickle.dump(ens_t, f)
        asof = None
        if isinstance(weighted.index, pd.MultiIndex):
            asof = str(pd.Timestamp(weighted.index.get_level_values("datetime").max()).date())
        meta = {
            "published_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "asof": asof,
            "calendar_end": end,
            "mode": "adapt_ensemble_weights",
            "weights": weight_map,
            "model_ics": model_ics,
            "n_rows": int(len(weighted)),
            "signal_path": str(out_path),
        }
        # merge prior meta fields when present
        prev = {}
        if signal_meta_path(cfg).exists():
            try:
                prev = json.loads(signal_meta_path(cfg).read_text(encoding="utf-8"))
            except Exception:
                prev = {}
        for k in ("dataset", "label", "trained_models", "handler_class"):
            if k in prev and k not in meta:
                meta[k] = prev[k]
        signal_meta_path(cfg).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        dump_json(state_path(cfg, "last_weight_adapt.json"), meta)
        out["decision"] = "published_weighted"
        out["meta"] = meta
    else:
        out["decision"] = "kept_equal_weight"
    out["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return out


def auto_promote_factors(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Promote newly accepted gate-passed factors (bounded per day)."""
    cfg = cfg or load_pipeline_config()
    evo = _evo_cfg(cfg)
    if not evo.get("auto_factor_promote", True):
        return {"ok": True, "skipped": True, "reason": "disabled"}
    from app.services.production.factor_promote import (
        accepted_path,
        load_promoted,
        promote_accepted_factors,
    )

    ap = accepted_path(cfg)
    if not ap.exists():
        return {"ok": True, "skipped": True, "reason": "no_accepted_factors"}
    try:
        accepted = json.loads(ap.read_text(encoding="utf-8"))
    except Exception as e:
        return {"ok": False, "error": str(e)}
    if not isinstance(accepted, list):
        return {"ok": False, "error": "accepted_factors malformed"}

    promoted = load_promoted(cfg)
    have_expr = {
        str(f.get("expression"))
        for f in (promoted.get("factors") or [])
        if isinstance(f, dict) and f.get("expression")
    }
    candidates: list[str] = []
    for row in accepted:
        if not isinstance(row, dict) or not row.get("passed"):
            continue
        name = str(row.get("name") or "").strip()
        expr = str(row.get("expression") or "").strip()
        if not name or not expr or expr in have_expr:
            continue
        candidates.append(name)
    max_n = int(evo.get("auto_factor_promote_max") or 8)
    pick = candidates[:max_n]
    if not pick:
        return {"ok": True, "skipped": True, "reason": "nothing_new", "n_candidates": 0}
    result = promote_accepted_factors(cfg, names=pick, reviewer="auto_evolve")
    result["n_candidates"] = len(candidates)
    result["picked"] = pick
    return result


def run_evolve_steps(
    cfg: dict[str, Any] | None = None,
    *,
    skip_challenger: bool = False,
    force_challenger: bool = False,
) -> dict[str, Any]:
    """Post-online evolution steps (weights → optional challenger → factors)."""
    cfg = cfg or load_pipeline_config()
    evo = _evo_cfg(cfg)
    steps: dict[str, Any] = {
        "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "enabled": bool(evo.get("enabled", True)),
    }
    if not evo.get("enabled", True):
        steps["ok"] = True
        steps["skipped"] = True
        return steps

    try:
        steps["adapt_weights"] = adapt_ensemble_weights(cfg)
    except Exception as e:
        steps["adapt_weights_error"] = str(e)

    if skip_challenger:
        steps["challenger"] = {"ok": True, "skipped": True, "reason": "skip_challenger"}
    else:
        try:
            steps["challenger"] = run_challenger_retrain(cfg, force=force_challenger)
        except Exception as e:
            steps["challenger_error"] = str(e)

    try:
        steps["auto_factor_promote"] = auto_promote_factors(cfg)
    except Exception as e:
        steps["auto_factor_promote_error"] = str(e)

    if evo.get("daily_signal_challengers", True):
        try:
            from app.services.production.challengers import run_signal_challengers

            steps["signal_challengers"] = run_signal_challengers(cfg)
        except Exception as e:
            steps["signal_challengers_error"] = str(e)

    steps["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    steps["ok"] = True
    # Persist with challenger timestamp if present
    chal = steps.get("challenger") or {}
    if chal.get("last_challenger_at"):
        steps["last_challenger_at"] = chal["last_challenger_at"]
    elif ( _read_json(state_path(cfg, "last_evolve.json")) or {}).get("last_challenger_at"):
        steps["last_challenger_at"] = (_read_json(state_path(cfg, "last_evolve.json")) or {}).get(
            "last_challenger_at"
        )
    dump_json(state_path(cfg, "last_evolve.json"), steps)
    return steps


def run_evolve_daily(
    cfg: dict[str, Any] | None = None,
    *,
    skip_challenger: bool = False,
    force_challenger: bool = False,
) -> dict[str, Any]:
    """Full daily loop: instruments → online → backfill/eval → evolve."""
    from app.services.board_cache import cache_clear
    from app.services.prediction_tracker import backfill_prediction_outcomes, learning_stats
    from app.services.production.evaluate import evaluate_production_signal
    from app.services.production.instruments_sync import sync_instrument_ends
    from app.services.production.online import run_online_step

    cfg = cfg or load_pipeline_config()
    evo = _evo_cfg(cfg)
    steps: dict[str, Any] = {"started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

    if evo.get("sync_instruments_on_daily", True):
        try:
            steps["instruments_sync"] = sync_instrument_ends(cfg)
        except Exception as e:
            steps["instruments_sync_error"] = str(e)

    steps["online"] = run_online_step(cfg)
    # Rolling routine may overwrite a gated champion; keep the stronger recent-window signal.
    try:
        steps["champion_guard"] = keep_stronger_champion(cfg)
    except Exception as e:
        steps["champion_guard_error"] = str(e)
    if cfg.get("loop", {}).get("backfill_on_daily", True):
        steps["backfill"] = backfill_prediction_outcomes()
        steps["learning"] = learning_stats()
    try:
        steps["eval"] = evaluate_production_signal(cfg)
        append_ic_history(cfg, steps["eval"])
        try:
            steps["recent_eval"] = evaluate_recent_window(cfg)
        except Exception as e:
            steps["recent_eval_error"] = str(e)
    except Exception as e:
        steps["eval_error"] = str(e)

    steps["evolve"] = run_evolve_steps(
        cfg, skip_challenger=skip_challenger, force_challenger=force_challenger
    )

    if evo.get("daily_portfolio_refresh", True):
        try:
            from app.services.production.portfolio_run import refresh_portfolio_if_stale

            steps["portfolio"] = refresh_portfolio_if_stale(cfg)
        except Exception as e:
            steps["portfolio_error"] = str(e)

    if cfg.get("loop", {}).get("clear_board_cache", True):
        cache_clear()
        steps["board_cache"] = "cleared"
    steps["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    dump_json(state_path(cfg, "last_daily.json"), steps)
    dump_json(state_path(cfg, "last_evolve_daily.json"), steps)
    return steps


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def evolution_status(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_pipeline_config()
    evo = _evo_cfg(cfg)
    hist = _read_ic_history(cfg, n=10)
    due, reason = should_run_challenger(cfg)
    return {
        "config": {k: evo[k] for k in evo if k != "snapshot_dir"},
        "last_evolve": _read_json(state_path(cfg, "last_evolve.json")),
        "last_evolve_daily": _read_json(state_path(cfg, "last_evolve_daily.json")),
        "last_weight_adapt": _read_json(state_path(cfg, "last_weight_adapt.json")),
        "challenger_due": due,
        "challenger_due_reason": reason,
        "ic_history_tail": hist,
        "ic_history_path": str(ic_history_path(cfg)),
    }
