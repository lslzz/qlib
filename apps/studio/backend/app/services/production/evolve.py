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
from typing import Any, Callable

import numpy as np
import pandas as pd

from app.services.production.common import dump_json, ensure_qlib, state_path
from app.services.production.config import load_pipeline_config
from app.services.production.evaluate import (
    compute_ic_metrics,
    evaluate_pred_frame,
    recent_window_bounds,
)
from app.services.production.evaluation_contract import (
    InsufficientSample,
    capped_weights,
    compare_on_common_sample,
    mature_window,
    pred_dates,
    threshold,
)


def _evo_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    defaults = {
        "enabled": True,
        "challenger_every_n_days": 5,
        "lookback_days": 40,
        "long_lookback_days": 252,
        "promote_min_ic_lift": 0.001,
        "promote_min_icir_lift": -0.02,
        "promote_long_icir_lift": 0.02,
        "promote_long_max_ic_drop": 0.003,
        "force_challenger_on_ic_drop": 0.008,
        "auto_factor_promote": True,
        "auto_factor_promote_max": 8,
        "adapt_ensemble_weights": True,
        "adapt_temperature": 0.03,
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


def _replace_dir_copy(src: Path, dst: Path) -> None:
    """Copy ``src`` beside ``dst`` first, then swap it in by rename.

    Readers never see a half-copied model dir (e.g. ``*.pkl`` without its manifest).
    """
    import os

    tmp = dst.with_name(f".{dst.name}.tmp-{os.getpid()}")
    old = dst.with_name(f".{dst.name}.old-{os.getpid()}")
    for p in (tmp, old):
        if p.exists():
            shutil.rmtree(p)
    shutil.copytree(src, tmp)
    if dst.exists():
        os.replace(dst, old)
    os.replace(tmp, dst)
    shutil.rmtree(old, ignore_errors=True)


def _champion_dir(cfg: dict[str, Any]) -> Path:
    evo = _evo_cfg(cfg)
    p = Path(cfg["paths"]["state_dir"]) / str(evo.get("snapshot_dir") or "champion_snapshot")
    p.mkdir(parents=True, exist_ok=True)
    return p


def _swap_in_copy(src: Path, dst: Path) -> Callable[[], None]:
    """Copy ``src`` beside ``dst``, swap it in, and return an undo for the swap."""
    import os

    tmp = dst.with_name(f".{dst.name}.tmp-{os.getpid()}")
    old = dst.with_name(f".{dst.name}.old-{os.getpid()}")
    for p in (tmp, old):
        if p.exists():
            shutil.rmtree(p)
    shutil.copytree(src, tmp)
    had_old = dst.exists()
    if had_old:
        os.replace(dst, old)
    os.replace(tmp, dst)

    def _undo() -> None:
        shutil.rmtree(dst, ignore_errors=True)
        if had_old:
            os.replace(old, dst)

    return _undo


def _drop_swapped_out(dst: Path) -> None:
    import os

    shutil.rmtree(dst.with_name(f".{dst.name}.old-{os.getpid()}"), ignore_errors=True)


def snapshot_champion(cfg: dict[str, Any]) -> dict[str, Any]:
    """Record the current release as the gated champion and freeze its models."""
    from app.services.production.publication import (
        _bootstrap_legacy,
        current_release_id,
        pin_release,
        publish_lock,
    )

    with publish_lock(cfg):
        signal_dir = Path(cfg["paths"]["signal_dir"])
        snap = _champion_dir(cfg)
        release_id = current_release_id(cfg) or _bootstrap_legacy(cfg)
        models_src = signal_dir / "models"
        models_dst = snap / "models"
        meta_p = snap / "snapshot_meta.json"
        # Invalidate first so a crash mid-copy never pairs a release with other models.
        meta_p.unlink(missing_ok=True)
        for name in ("pred_latest.pkl", "pred_tradeable.pkl", "pred_latest.meta.json"):
            (snap / name).unlink(missing_ok=True)
        if models_src.exists():
            _replace_dir_copy(models_src, models_dst)
        elif models_dst.exists():
            shutil.rmtree(models_dst)
        if release_id:
            pin_release(cfg, release_id, role="champion")
        meta = {
            "snapshotted_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "release_id": release_id,
            "n_models": len(list(models_dst.glob("*.pkl"))) if models_dst.exists() else 0,
        }
        dump_json(meta_p, meta)
    return meta


def _champion_release_id(cfg: dict[str, Any]) -> str | None:
    return (_read_json(_champion_dir(cfg) / "snapshot_meta.json") or {}).get("release_id")


def _champion_pred(cfg: dict[str, Any]) -> pd.DataFrame | None:
    """The champion's own scores: its release replay, or a pre-release snapshot file."""
    from app.services.production.publication import PRED, open_release

    rid = _champion_release_id(cfg)
    if rid:
        return open_release(cfg, rid).load(PRED)
    legacy = _champion_dir(cfg) / "pred_latest.pkl"
    return _load_pred_any(legacy) if legacy.exists() else None


def _live_replay_pred(cfg: dict[str, Any]) -> pd.DataFrame | None:
    from app.services.production.publication import current_signal_paths

    p = current_signal_paths(cfg)["replay"]
    return _load_pred_any(p) if p.exists() else None


def keep_stronger_champion(cfg: dict[str, Any]) -> dict[str, Any]:
    """If the live release is weaker than the last gated champion, republish the champion."""
    from app.services.production.publication import current_release_id

    base = current_release_id(cfg)
    champ = _champion_pred(cfg)
    live = _live_replay_pred(cfg)
    if champ is None or live is None:
        return {"ok": True, "skipped": True, "reason": "no_snapshot_or_signal"}

    evo = _evo_cfg(cfg)
    # Keep live if equal/better (0 lift tolerance for identical champion) or beats via multi-horizon gate.
    keep_evo = dict(evo)
    keep_evo["promote_min_ic_lift"] = 0.0
    keep_evo["promote_min_icir_lift"] = -0.005
    g = gate_pair(cfg, champ, live, keep_evo)
    short = g["short"]
    out: dict[str, Any] = {
        "comparison": {k: short.get(k) for k in ("status", "reason", "range", "coverage")},
        "live_eval": {"ic_main_board": (short.get("challenger") or {}).get("ic_main_board")},
        "champion_eval": {"ic_main_board": (short.get("champion") or {}).get("ic_main_board")},
        "live_ic": _ic_mean(short.get("challenger") or {}),
        "champion_ic": _ic_mean(short.get("champion") or {}),
    }
    ok_keep, keep_reason = g["promote"], g["reason"]
    if not ok_keep and keep_reason.startswith("pending:"):
        out.update({"ok": True, "decision": "keep_live", "reason": keep_reason})
        return out
    if ok_keep:
        snapshot_champion(cfg)  # live became the new champion
        out.update({"ok": True, "decision": "keep_live", "reason": keep_reason})
        return out

    restored = restore_champion(cfg, base=base)
    if not restored.get("ok"):
        out.update({"ok": False, "decision": "keep_live", "reason": keep_reason, "restored": restored})
        return out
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
            "reason": keep_reason,
            "restored": restored,
            "refresh": refresh,
            "refresh_error": refresh_error,
        }
    )
    return out


def restore_champion(cfg: dict[str, Any], *, base: str | None = None) -> dict[str, Any]:
    """Republish the champion's models and scores as a new release.

    Dates already published keep their official scores; the champion only
    supplies later dates.
    """
    from app.services.production.publication import current_release_id, publish_release, republish

    base = base or current_release_id(cfg)

    signal_dir = Path(cfg["paths"]["signal_dir"])
    snap = _champion_dir(cfg)
    models_src = snap / "models"
    if not models_src.is_dir() or not any(models_src.glob("*.pkl")):
        return {"ok": False, "error": "champion snapshot has no models"}
    swap = lambda: _swap_in_copy(models_src, signal_dir / "models")  # noqa: E731
    rid = _champion_release_id(cfg)
    if rid:
        rel = republish(cfg, rid, producer="restore_champion", base=base, pre_commit=swap, model_dir=models_src)
    else:
        pred = _champion_pred(cfg)
        if pred is None:
            return {"ok": False, "error": "no champion snapshot"}
        legacy_meta = _read_json(snap / "pred_latest.meta.json") or {}
        rel = publish_release(cfg, pred, legacy_meta, producer="restore_champion", base=base,
                              pre_commit=swap, model_dir=models_src)
    _drop_swapped_out(signal_dir / "models")
    return {"ok": True, "release_id": rel["release_id"], "from_release": rid}


def _promote_challenger_artifacts(
    cfg: dict[str, Any],
    *,
    kind: str,
    pred_path: Path,
    train_meta: dict[str, Any],
    base: str | None,
) -> dict[str, Any]:
    """Publish the gated challenger's models and scores as one release."""
    from app.services.production.publication import publish_release

    signal_dir = Path(cfg["paths"]["signal_dir"])
    src_models = signal_dir / "models_challenger" / kind.lower()
    if not src_models.is_dir() or not (src_models / "manifest.json").is_file():
        raise RuntimeError(f"challenger models missing or unpinned: {src_models}")
    dst_models = signal_dir / "models"
    meta = dict(train_meta)
    meta["publish"] = True
    meta["promoted_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    meta["model_dir"] = str(dst_models)
    rel = publish_release(
        cfg, _load_pred_any(pred_path), meta, producer="challenger_retrain", base=base,
        pre_commit=lambda: _swap_in_copy(src_models, dst_models), model_dir=src_models,
    )
    _drop_swapped_out(dst_models)
    (Path(cfg["paths"]["state_dir"]) / "last_train.json").write_text(
        json.dumps(rel, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    return {"ok": True, "models": str(dst_models), "release_id": rel["release_id"]}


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
        from app.services.production.publication import current_signal_paths

        pred = _load_pred_any(current_signal_paths(cfg)["pred"])
    try:
        start, end = recent_window_bounds(cfg, pred, lookback_days=lb)
    except InsufficientSample as e:
        return {"status": "pending", "reason": f"insufficient_sample:{e}", "ic_main_board": None}
    return evaluate_pred_frame(cfg, pred, start=start, end=end)


def gate_pair(
    cfg: dict[str, Any],
    champion: pd.DataFrame,
    challenger: pd.DataFrame,
    evo: dict[str, Any],
    *,
    lookback_days: int | None = None,
    long_lookback_days: int | None = None,
) -> dict[str, Any]:
    """Gate a challenger against the champion on common mature samples (short + long window)."""
    lb = int(lookback_days or evo.get("lookback_days") or 40)
    long_lb = int(long_lookback_days or evo.get("long_lookback_days") or 252)
    min_cov = threshold(evo, "min_common_coverage", 0.9)
    short = compare_on_common_sample(cfg, champion, challenger, lookback_days=lb, min_coverage=min_cov)
    if short["status"] != "ok":
        return {"promote": False, "reason": f"pending:{short['reason']}", "short": short, "long": None}
    long = compare_on_common_sample(cfg, champion, challenger, lookback_days=long_lb, min_coverage=min_cov)
    long_ok = long["status"] == "ok"
    promote, reason = gate_promote(
        short["champion"],
        short["challenger"],
        evo,
        champion_long_ev=long["champion"] if long_ok else None,
        challenger_long_ev=long["challenger"] if long_ok else None,
    )
    return {"promote": promote, "reason": reason, "short": short, "long": long}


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
    *,
    champion_long_ev: dict[str, Any] | None = None,
    challenger_long_ev: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    c_ic, n_ic = _ic_mean(champion_ev), _ic_mean(challenger_ev)
    c_ir, n_ir = _icir(champion_ev), _icir(challenger_ev)
    # Missing evidence is never a win: no auto-accept when the champion cannot be scored.
    if n_ic is None:
        return False, "pending:challenger_ic_missing"
    if c_ic is None:
        return False, "pending:champion_ic_missing"
    if c_ir is None or n_ir is None:
        return False, "pending:icir_undefined"
    min_lift = threshold(evo, "promote_min_ic_lift", 0.0)
    min_ir = threshold(evo, "promote_min_icir_lift", -1.0)
    ic_ok = n_ic >= c_ic + min_lift
    ir_ok = n_ir >= c_ir + min_ir
    if ic_ok and ir_ok:
        return True, f"ic_lift={n_ic - c_ic:.6f};icir_delta={n_ir - c_ir:.6f}"

    # Multi-horizon stability gate: prevents noisy 40d luck from locking in an inferior champion
    # when challenger beats BOTH 1-year ICIR and recent ICIR decisively without losing 1-year IC.
    if champion_long_ev is not None and challenger_long_ev is not None:
        cl_ic, nl_ic = _ic_mean(champion_long_ev), _ic_mean(challenger_long_ev)
        cl_ir, nl_ir = _icir(champion_long_ev), _icir(challenger_long_ev)
        long_ir_lift = threshold(evo, "promote_long_icir_lift", 0.02)
        long_max_ic_drop = threshold(evo, "promote_long_max_ic_drop", 0.003)
        if cl_ic is not None and nl_ic is not None and cl_ir is not None and nl_ir is not None:
            long_ir_ok = (nl_ir - cl_ir) >= long_ir_lift
            long_ic_ok = (nl_ic - cl_ic) >= -long_max_ic_drop
            short_ir_ok = (n_ir - c_ir) >= long_ir_lift
            if long_ir_ok and long_ic_ok and short_ir_ok:
                return (
                    True,
                    f"multi_horizon_icir_win:long_icir_delta={nl_ir - cl_ir:.6f};"
                    f"long_ic_delta={nl_ic - cl_ic:.6f};short_icir_delta={n_ir - c_ir:.6f}",
                )

    return False, f"reject:ic={n_ic:.6f} vs {c_ic:.6f};icir={n_ir} vs {c_ir}"


def run_challenger_retrain(cfg: dict[str, Any] | None = None, *, force: bool = False) -> dict[str, Any]:
    """Train a challenger ensemble; promote only if gated accuracy improves."""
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

    # Freeze the champion before training; both sides are scored later on common samples.
    from app.services.production.publication import current_release_id

    try:
        base = current_release_id(cfg)
        champ_pred = _live_replay_pred(cfg)
        if champ_pred is None:
            raise FileNotFoundError("no live signal")
    except Exception as e:
        out["ok"] = False
        out["error"] = f"champion_load_failed:{e}"
        return out

    snap = snapshot_champion(cfg)
    out["snapshot"] = snap

    from app.services.production.train_ensemble import train_and_publish

    kind = str(((cfg.get("capabilities") or {}).get("dataset") or "Alpha158"))
    tag = kind.lower().replace("alpha", "a")
    chal_pred_path = Path(cfg["paths"]["signal_dir"]) / f"pred_{tag}.pkl"
    try:
        # Keep live champion untouched until the accuracy gate decides.
        train_meta = train_and_publish(cfg, publish=False)
        out["train"] = {
            "trained_models": train_meta.get("trained_models"),
            "skipped_models": train_meta.get("skipped_models"),
            "asof": train_meta.get("asof"),
            "dataset": train_meta.get("dataset"),
            "handler_class": train_meta.get("handler_class"),
            "instruments": train_meta.get("instruments"),
            "lgb_kwargs_applied": train_meta.get("lgb_kwargs_applied"),
            "ensemble_method": train_meta.get("ensemble_method"),
            "ensemble_norm": train_meta.get("ensemble_norm"),
            "ensemble_ema_span": train_meta.get("ensemble_ema_span"),
            "ensemble_weights": train_meta.get("ensemble_weights"),
            "valid_model_metrics": train_meta.get("valid_model_metrics"),
            "publish": False,
        }
        chal_pred = _load_pred_any(chal_pred_path)
        g = gate_pair(cfg, champ_pred, chal_pred, evo)
    except Exception as e:
        # Challenger training writes only its own dirs; the live release is untouched.
        out["ok"] = False
        out["error"] = f"challenger_train_failed:{e}"
        out["live_untouched"] = True
        return out

    promote, gate_reason = g["promote"], g["reason"]
    short, long = g["short"], g["long"] or {}
    out["comparison"] = {k: short.get(k) for k in ("status", "reason", "range", "coverage")}
    out["champion_eval"] = short.get("champion")
    out["challenger_eval"] = short.get("challenger")
    out["champion_long_eval"] = long.get("champion")
    out["challenger_long_eval"] = long.get("challenger")
    out["promote"] = promote
    out["gate_reason"] = gate_reason
    if promote:
        try:
            pub = _promote_challenger_artifacts(
                cfg, kind=kind, pred_path=chal_pred_path, train_meta=train_meta, base=base
            )
        except Exception as e:
            out.update({"ok": False, "decision": "kept_champion", "error": f"challenger_publish_failed:{e}",
                        "live_untouched": True})
            return out
        snapshot_champion(cfg)
        out["decision"] = "promoted"
        out["promoted_from"] = str(chal_pred_path)
        out["release_id"] = pub["release_id"]
    else:
        out["decision"] = "kept_champion"
        out["live_untouched"] = True
    out["ok"] = True
    out["last_challenger_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    out["finished_at"] = out["last_challenger_at"]
    return out


def adapt_ensemble_weights(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Reweight live members by ICIR on a selection window; publish only if the new
    weights beat the current ones on a later, unseen validation window."""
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
    from app.services.production.common import calendar_end
    from app.services.production.online import _predict_live_members, live_blend

    model_dir = Path(cfg["paths"]["signal_dir"]) / "models"
    models = sorted(model_dir.glob("*.pkl"))
    if len(models) < 2:
        out["ok"] = True
        out["skipped"] = True
        out["reason"] = "need>=2_models"
        return out

    from app.services.production.publication import current_release_id, publish_release, read_current_meta

    base_release = current_release_id(cfg)
    end = calendar_end(cfg["paths"]["provider_uri"])
    # Same members/dataset as the live online update; any member failure raises.
    pred_map, fitted, pinned_ensemble, built = _predict_live_members(cfg, model_dir, end)
    out["extra_features"] = built.get("extra_features") or []
    out["fitted_state"] = fitted
    model_ics: dict[str, float] = {}
    model_icirs: dict[str, float] = {}
    lb = int(evo.get("lookback_days") or 40)
    val_days = int(evo.get("adapt_validation_days") or 20)

    # Select weights on mature dates *before* the validation window, then judge them only
    # on the later validation window they never saw.
    dates = pred_dates(next(iter(pred_map.values())))
    try:
        sel_start, sel_end, _ = mature_window(cfg, dates, lookback_days=lb, skip_last=val_days)
    except InsufficientSample as e:
        out.update({"ok": True, "skipped": True, "reason": f"insufficient_selection_window:{e}"})
        return out
    out["selection_window"] = {"start": sel_start, "end": sel_end}
    for name, pred in pred_map.items():
        try:
            ev = evaluate_pred_frame(cfg, pred, start=sel_start, end=sel_end)
            ic = _ic_mean(ev)
            ir = _icir(ev)
            if ic is not None:
                model_ics[name] = float(ic)
            if ir is not None:
                model_icirs[name] = float(ir)
        except Exception as e:
            out.setdefault("eval_errors", {})[name] = str(e)

    if set(model_ics) != set(pred_map) or set(model_icirs) != set(pred_map):
        # Weights must cover every live member; a partial map would be refused online.
        out["ok"] = True
        out["skipped"] = True
        out["reason"] = "incomplete_model_ics"
        out["model_ics"] = model_ics
        out["model_icirs"] = model_icirs
        return out

    # Use live ensemble contract (norm / ema_span / prior weights) as baseline
    from app.services.production.train_ensemble import _ensemble_blend_params, combine_ensemble

    prev = read_current_meta(cfg)
    norm, ema_span, base_weights = live_blend(cfg, prev, fitted, pinned_ensemble, sorted(pred_map))

    if sum(max(v, 0.0) for v in model_icirs.values()) <= 1e-12:
        out.update({"ok": True, "skipped": True, "reason": "all_model_icir_nonpositive",
                    "model_ics": model_ics, "model_icirs": model_icirs})
        return out
    _, _, _, _, min_w, max_w = _ensemble_blend_params(cfg)
    try:
        weight_map = capped_weights(
            model_icirs,
            temperature=float(evo.get("adapt_temperature") or 0.03),
            min_weight=min_w,
            max_weight=max_w,
        )
    except ValueError as e:
        out.update({"ok": True, "skipped": True, "reason": f"weight_constraints:{e}"})
        return out

    base = combine_ensemble(pred_map, weights=base_weights, norm=norm, ema_span=ema_span)
    weighted = combine_ensemble(pred_map, weights=weight_map, norm=norm, ema_span=ema_span)
    one_over_n = combine_ensemble(pred_map, weights=None, norm=norm, ema_span=ema_span)
    adapt_gate = {
        "promote_min_ic_lift": threshold(evo, "adapt_min_ic_lift", 0.0005),
        "promote_min_icir_lift": threshold(evo, "promote_min_icir_lift", -0.02),
    }
    validation = compare_on_common_sample(cfg, base, weighted, lookback_days=val_days, min_coverage=1.0)
    if validation["status"] != "ok":
        promote, gate_reason = False, f"pending:{validation['reason']}"
    else:
        promote, gate_reason = gate_promote(validation["champion"], validation["challenger"], adapt_gate)
    vr = validation.get("range") or {}
    equal_ev = (
        evaluate_pred_frame(cfg, one_over_n, start=vr["start"], end=vr["end"]) if vr else None
    )
    out.update(
        {
            "ok": True,
            "model_ics": model_ics,
            "model_icirs": model_icirs,
            "weights": weight_map,
            "weight_bounds": [min_w, max_w],
            "ensemble_norm": norm,
            "ensemble_ema_span": ema_span,
            "validation_window": vr or None,
            "base_eval": validation.get("champion"),
            "weighted_eval": validation.get("challenger"),
            "equal_eval": equal_ev,
            "promote": promote,
            "gate_reason": gate_reason,
        }
    )
    if promote:
        meta = {
            "calendar_end": end,
            "mode": "adapt_ensemble_weights",
            "weights": weight_map,
            "ensemble_weights": weight_map,
            "ensemble_norm": norm,
            "ensemble_ema_span": ema_span,
            "model_ics": model_ics,
            "model_icirs": model_icirs,
            "extra_features": built.get("extra_features")
            if built.get("extra_features") is not None
            else prev.get("extra_features"),
            "feature_dim_hint": 158 + len(built.get("extra_features") or prev.get("extra_features") or []),
            "models": sorted(pred_map),
            "fitted_state": fitted,
        }
        for k in (
            "dataset",
            "instruments",
            "label",
            "trained_models",
            "handler_class",
            "lgb_kwargs_applied",
            "promoted_at",
            "ensemble_method",
            "valid_model_metrics",
        ):
            if k in prev and k not in meta:
                meta[k] = prev[k]
        meta = publish_release(cfg, weighted, meta, producer="adapt_weights", base=base_release)
        dump_json(state_path(cfg, "last_weight_adapt.json"), meta)
        out["decision"] = "published_weighted"
        out["meta"] = meta
    else:
        out["decision"] = "kept_current_weights"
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
        from app.services.production.evaluate import run_accuracy_report

        steps["eval"] = evaluate_production_signal(cfg)
        append_ic_history(cfg, steps["eval"])
        try:
            steps["accuracy_report"] = run_accuracy_report(cfg)
        except Exception as e:
            steps["accuracy_report_error"] = str(e)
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

    # Record daily account NAV snapshot for live vs shadow tracking
    try:
        from app.db.database import SessionLocal
        from app.services.rebalance_service import record_daily_nav_snapshot

        _db = SessionLocal()
        try:
            steps["account_nav_snapshot"] = record_daily_nav_snapshot(_db)
        finally:
            _db.close()
    except Exception as e:
        steps["account_nav_snapshot_error"] = str(e)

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
