"""Champion/challenger evolution loop.

Daily path:
  1) sync instruments and refresh scores from the live models
  2) advance the one shadow candidate on sessions after its freeze
  3) when idle: stage adapted weights or a retrained challenger as a candidate
  4) evaluate the release that is actually live

Nothing here replaces the live models; that takes ``candidates.approve``.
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
    coverage_rule,
    mature_window,
    pred_dates,
    selection_skip,
    threshold,
    assert_purged,
    check_weights,
    last_mature_date,
)


def _evo_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    defaults = {
        "enabled": True,
        "challenger_every_n_days": 5,
        "lookback_days": 40,
        "long_lookback_days": 252,
        "promote_min_ic_lift": 0.001,
        "promote_min_icir_lift": -0.02,
        "promote_long_max_icir_drop": 0.02,
        "adapt_every_n_days": 5,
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
    defaults["_explicit"] = sorted(raw)
    return defaults


GATE_DEFAULTS = {"promote_min_ic_lift": 0.001, "promote_min_icir_lift": -0.02,
                 "promote_long_max_ic_drop": 0.003, "promote_long_max_icir_drop": 0.02}


def _number(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
        return None
    return float(v)


def gate_rules(evo: dict[str, Any]) -> dict[str, Any]:
    """Effective ranking limits with their source; ambiguous or invalid keys are errors."""
    import hashlib

    explicit = set(evo["_explicit"]) if "_explicit" in evo else set(evo)

    def pick(key):
        src = f"config:{key}" if key in explicit and evo.get(key) is not None else f"default:{key}"
        v = evo.get(key)
        return (GATE_DEFAULTS[key] if v is None else v), src

    rules, errors = {}, []
    for name, key in (("ic_lift", "promote_min_ic_lift"), ("icir_lift", "promote_min_icir_lift")):
        raw, src = pick(key)
        v = _number(raw)
        if v is None:
            errors.append(f"invalid:{key}")
        rules[name] = {"limit": v, "source": src}

    def noninf(key):
        raw, src = pick(key)
        v = _number(raw)
        if v is None or v < 0:
            errors.append(f"invalid:{key}:expected_non_negative_drop")
            return {"limit": None, "source": src}
        return {"limit": -v, "source": src}

    rules["long_ic_lift"] = noninf("promote_long_max_ic_drop")
    lift_key, drop_key = "promote_long_icir_lift", "promote_long_max_icir_drop"
    has_lift, has_drop = lift_key in explicit, drop_key in explicit
    mode = evo.get("long_icir_rule")
    if mode not in (None, "lift", "noninferiority"):
        errors.append("invalid:long_icir_rule")
        rules["long_icir_lift"] = {"limit": None, "source": "config:long_icir_rule"}
    elif mode == "lift":
        v = _number(evo.get(lift_key))
        if v is None:
            errors.append(f"invalid:{lift_key}")
        rules["long_icir_lift"] = {"limit": v, "source": f"config:{lift_key}"}
    elif mode == "noninferiority":
        rules["long_icir_lift"] = noninf(drop_key)
    elif has_lift:
        errors.append(f"ambiguous:long_icir:{lift_key}{'_and_' + drop_key if has_drop else ''}:set long_icir_rule")
        rules["long_icir_lift"] = {"limit": None, "source": f"config:{lift_key}"}
    else:
        rules["long_icir_lift"] = noninf(drop_key)
    for name, r in rules.items():
        r["kind"] = None if r["limit"] is None else "noninferiority" if r["limit"] < 0 else "improvement"
        r["expression"] = f"{name} >= {r['limit']}" if r["limit"] is not None else f"{name}: unresolved"
    digest = hashlib.sha256(json.dumps(rules, sort_keys=True).encode()).hexdigest()[:12]
    return {"rules": rules, "errors": errors, "digest": digest}


def ic_history_path(cfg: dict[str, Any]) -> Path:
    return Path(cfg["paths"]["report_dir"]) / "ic_history.jsonl"


def append_ic_history(cfg: dict[str, Any], eval_row: dict[str, Any]) -> None:
    """One observation per evaluated date; reruns of the same date add nothing."""
    evo = _evo_cfg(cfg)
    if not evo.get("record_ic_history", True):
        return
    path = ic_history_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    ic_mb = (eval_row or {}).get("ic_main_board") or {}
    topk = (eval_row or {}).get("topk_main_board") or {}
    ident = (eval_row or {}).get("identity") or {}
    asof = ((eval_row or {}).get("range") or {}).get("end")
    proto = ((eval_row or {}).get("protocol") or {}).get("id") or "legacy_eval_v1"
    if asof and any(r.get("asof") == asof for r in _read_ic_history(cfg, n=20, protocol=proto)):
        return
    rec = {
        "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "asof": asof,
        "release_id": ident.get("release_id"),
        "model_version": ident.get("model_version"),
        "ic_mean": ic_mb.get("ic_mean"),
        "icir": ic_mb.get("icir"),
        "rank_ic_mean": ic_mb.get("rank_ic_mean"),
        "topk_hit_rate": topk.get("hit_rate"),
        "n_days": ic_mb.get("n_days"),
        "protocol": proto,
        "scope_id": (((eval_row or {}).get("scope") or {}).get("execution") or {}).get("scope_id"),
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _read_ic_history(cfg: dict[str, Any], n: int = 60, protocol: str | None = None) -> list[dict[str, Any]]:
    """Observations of one evaluation protocol; the newest protocol by default."""
    path = ic_history_path(cfg)
    if not path.exists():
        return []
    parsed = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            parsed.append(json.loads(line))
        except ValueError:
            continue
    if protocol is None and parsed:
        protocol = parsed[-1].get("protocol") or "legacy_eval_v1"
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in parsed:
        if (row.get("protocol") or "legacy_eval_v1") != protocol:
            continue
        key = row.get("asof")
        if key in seen:
            continue
        if key:
            seen.add(key)
        rows.append(row)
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


def swap_leftovers(dst: Path) -> list[Path]:
    return sorted([*dst.parent.glob(f".{dst.name}.old-*"), *dst.parent.glob(f".{dst.name}.tmp-*")])


def settle_swap(dst: Path, want: str | None, *, what: str = "swap_recovery") -> bool:
    """Under the publish lock, make ``dst`` hold the models ``want`` again after a killed swap.

    Returns True when swapped-out models had to be put back.
    """
    import os

    from app.services.production.publication import PublishError, model_version

    left = swap_leftovers(dst)
    restored = False
    if not want or model_version(dst) != want:
        olds = [p for p in left if p.name.startswith(f".{dst.name}.old-") and want and model_version(p) == want]
        if len(olds) != 1:
            raise PublishError(f"{what}: live models do not match {want} and no single saved copy does")
        if dst.exists():
            gone = dst.with_name(f".{dst.name}.tmp-undone-{os.getpid()}")
            os.replace(dst, gone)
        os.replace(olds[0], dst)
        restored = True
    for p in swap_leftovers(dst):
        shutil.rmtree(p, ignore_errors=True)
    return restored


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
    """Compare live with the last snapshot for inspection; rollback is a manual choice."""
    champ = _champion_pred(cfg)
    live = _live_replay_pred(cfg)
    if champ is None or live is None:
        return {"ok": True, "skipped": True, "reason": "no_snapshot_or_signal"}

    evo = _evo_cfg(cfg)
    keep_evo = dict(evo)
    keep_evo["promote_min_ic_lift"] = 0.0
    keep_evo["promote_min_icir_lift"] = -0.005
    refresh = None
    try:
        c_end, l_end = pred_dates(champ)[-1], pred_dates(live)[-1]
    except (ValueError, IndexError) as e:
        return {"ok": True, "decision": "keep_live", "reason": f"pending:invalid_pred:{e}"}
    if c_end < l_end:
        try:
            champ = _refresh_champion(cfg, l_end)
            refresh = {"from": c_end, "to": l_end}
        except Exception as e:
            return {"ok": True, "decision": "keep_live", "reason": f"pending:champion_cutoff_{c_end}<{l_end}:{e}"}
    g = gate_pair(cfg, champ, live, keep_evo)
    short = g["short"]
    return {
        "ok": True,
        "decision": "keep_live",
        "champion_refreshed": refresh,
        "reason": g["reason"],
        "live_at_least_as_good": bool(g["promote"]),
        "comparison": {k: short.get(k) for k in ("status", "reason", "range", "coverage")},
        "live_eval": {"ic_main_board": (short.get("challenger") or {}).get("ic_main_board")},
        "champion_eval": {"ic_main_board": (short.get("champion") or {}).get("ic_main_board")},
        "live_ic": _ic_mean(short.get("challenger") or {}),
        "champion_ic": _ic_mean(short.get("champion") or {}),
    }


def _refresh_champion(cfg: dict[str, Any], end: str) -> pd.DataFrame:
    """Score the frozen champion models through ``end`` in memory; nothing is written."""
    from app.services.production.online import _predict_live_members, blend_scope, live_blend
    from app.services.production.publication import open_release
    from app.services.production.train_ensemble import combine_ensemble

    rid = _champion_release_id(cfg)
    if not rid:
        from app.services.production.publication import model_version, open_current, release_bundle

        # A pre-release snapshot can only be scored when it is the live bundle itself.
        snap = _champion_dir(cfg)
        legacy = _read_json(snap / "pred_latest.meta.json") or {}
        models = model_version(snap / "models")
        live = open_current(cfg)
        if models and legacy and live and release_bundle(legacy, models) == release_bundle(live.meta):
            return _live_replay_pred(cfg)
        raise FileNotFoundError("snapshot has no release to re-infer")
    ensure_qlib(cfg)
    pred_map, fitted, pinned, _ = _predict_live_members(cfg, _champion_dir(cfg) / "models", end)
    norm, ema, weights = live_blend(cfg, open_release(cfg, rid).meta, fitted, pinned, sorted(pred_map))
    return combine_ensemble(pred_map, weights=weights, norm=norm, ema_span=ema, scope=blend_scope(cfg, end))


def restore_champion(cfg: dict[str, Any], *, base: str | None = None,
                     extra: dict[str, Any] | None = None, operator: str | None = None) -> dict[str, Any]:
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
        rel = republish(cfg, rid, producer="restore_champion", base=base, pre_commit=swap, model_dir=models_src,
                        extra=extra, operator=operator)
    else:
        from app.services.production import admission
        from app.services.production.publication import AdmissionRefused

        if admission.required(cfg):
            raise AdmissionRefused("restore_refused: champion snapshot has no verifiable release")
        pred = _champion_pred(cfg)
        if pred is None:
            return {"ok": False, "error": "no champion snapshot"}
        legacy_meta = {**(_read_json(snap / "pred_latest.meta.json") or {}), **(extra or {})}
        rel = publish_release(cfg, pred, legacy_meta, producer="restore_champion", base=base,
                              pre_commit=swap, model_dir=models_src)
    _drop_swapped_out(signal_dir / "models")
    return {"ok": True, "release_id": rel["release_id"], "from_release": rid}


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


def screen_rule(evo: dict[str, Any], days: int, min_cov: float) -> dict[str, Any]:
    """Screening uses the same daily and aggregate limits a frozen candidate will face."""
    promo = evo.get("promotion") if isinstance(evo.get("promotion"), dict) else {}
    lab = _number(promo.get("min_label_coverage"))
    return coverage_rule("screen", min_cov, min_valid_days=days, max_missing_days=0,
                         min_label_coverage=lab if lab is not None and 0 <= lab <= 1 else None,
                         label_scope="daily" if promo.get("label_coverage_scope") == "daily" else "aggregate")


def _strict(cfg, a, b, days: int, min_cov: float, evo: dict[str, Any] | None = None, **kw) -> dict[str, Any]:
    """A window counts only when every planned session is mature and scored on both sides."""
    out = compare_on_common_sample(cfg, a, b, lookback_days=days, min_coverage=min_cov, min_days=days,
                                   rule=screen_rule(evo or {}, days, min_cov), **kw)
    return out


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
    from app.services.production.publication import data_version, label_id

    lb = int(lookback_days or evo.get("lookback_days") or 40)
    long_lb = int(long_lookback_days or evo.get("long_lookback_days") or 252)
    min_cov = threshold(evo, "min_common_coverage", 0.9)
    rules = gate_rules(evo)
    ident = {"data_version": data_version(cfg), "label_id": label_id(cfg.get("label")), "gate": rules,
             "through": last_mature_date(cfg)}
    short = _strict(cfg, champion, challenger, lb, min_cov, evo, diagnostics=True)
    ident["scope_id"] = (short.get("scope") or {}).get("scope_id")
    if short["status"] != "ok":
        return {"promote": False, "reason": f"pending:{short['reason']}", "short": short, "long": None,
                "criteria": [], "identity": ident}
    long = _strict(cfg, champion, challenger, long_lb, min_cov, evo)
    long_ok = long["status"] == "ok" and long["range"]["end"] == short["range"]["end"]
    criteria = gate_criteria(
        short["champion"],
        short["challenger"],
        evo,
        champion_long_ev=long["champion"] if long_ok else None,
        challenger_long_ev=long["challenger"] if long_ok else None,
    )
    promote, reason = _verdict(criteria)
    return {"promote": promote, "reason": reason, "short": short, "long": long, "criteria": criteria,
            "identity": ident, "window_note": "the short window is a subset of the long window"}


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
    from app.services.production.research_store import locate

    last = _read_json(state_path(cfg, "last_evolve.json")) or {}
    last_chal = max(filter(None, (last.get("last_challenger_at") or (last.get("challenger") or {}).get("finished_at"),
                                  (_read_json(locate(cfg, "state_dir", "last_challenger.json")) or {}).get(
                                      "last_challenger_at"))), default=None)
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


def gate_criteria(
    champion_ev: dict[str, Any],
    challenger_ev: dict[str, Any],
    evo: dict[str, Any],
    *,
    champion_long_ev: dict[str, Any] | None = None,
    challenger_long_ev: dict[str, Any] | None = None,
    require_long: bool = True,
) -> list[dict[str, Any]]:
    """Every ranking criterion with its value and limit; none short-circuits another."""

    resolved = gate_rules(evo)

    def crit(name, base_v, new_v, missing, ev):
        r = resolved["rules"][name]
        limit = r["limit"]
        row = {"name": name, "value": None, "threshold": limit, "direction": ">=", "kind": r["kind"],
               "rule": r["expression"], "source": r["source"], "unit": "rank_metric_delta",
               "base": base_v, "candidate": new_v,
               "denominator": ((ev or {}).get("ic_main_board") or {}).get("n_days")}
        if limit is None:
            return {**row, "result": "missing", "detail": f"config:{';'.join(resolved['errors'])}"}
        if new_v is None or base_v is None:
            return {**row, "result": "missing", "detail": missing[1] if new_v is None else missing[0]}
        delta = round(new_v - base_v, 9)
        return {**row, "value": delta, "result": "pass" if delta >= limit else "fail"}

    ir_names = ("icir_undefined", "icir_undefined")
    out = [
        crit("ic_lift", _ic_mean(champion_ev), _ic_mean(challenger_ev),
             ("champion_ic_missing", "challenger_ic_missing"), challenger_ev),
        crit("icir_lift", _icir(champion_ev), _icir(challenger_ev), ir_names, challenger_ev),
    ]
    if require_long:
        cl, nl = champion_long_ev or {}, challenger_long_ev or {}
        names = ("long_window_missing", "long_window_missing")
        out += [crit("long_ic_lift", _ic_mean(cl), _ic_mean(nl), names, nl),
                crit("long_icir_lift", _icir(cl), _icir(nl), names, nl)]
    return out


def _verdict(criteria: list[dict[str, Any]]) -> tuple[bool, str]:
    missing = [c for c in criteria if c["result"] == "missing"]
    if missing:
        return False, f"pending:{missing[0]['detail']}"
    detail = ";".join(f"{c['name']}={c['value']:.6f}" for c in criteria)
    failed = [c["name"] for c in criteria if c["result"] == "fail"]
    if failed:
        return False, f"reject:{','.join(failed)};{detail}"
    return True, detail


def gate_promote(
    champion_ev: dict[str, Any],
    challenger_ev: dict[str, Any],
    evo: dict[str, Any],
    *,
    champion_long_ev: dict[str, Any] | None = None,
    challenger_long_ev: dict[str, Any] | None = None,
    require_long: bool = True,
) -> tuple[bool, str]:
    """Ranking eligibility only: short lift AND long stability."""
    return _verdict(gate_criteria(champion_ev, challenger_ev, evo, champion_long_ev=champion_long_ev,
                                  challenger_long_ev=challenger_long_ev, require_long=require_long))


def run_challenger_retrain(cfg: dict[str, Any] | None = None, *, force: bool = False,
                           defer_offer: bool = False) -> dict[str, Any]:
    """Train a challenger candidate; a passing screen sends it to shadow."""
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

    from app.services.production import candidates
    from app.services.production.publication import current_release_id, ensure_bootstrapped

    busy = candidates.active(cfg)
    if busy is not None:
        out.update({"ok": True, "skipped": True, "reason": f"candidate_in_flight:{busy['candidate_id']}"})
        return out
    # Freeze the champion before training; both sides are scored later on common samples.
    try:
        base = current_release_id(cfg) or ensure_bootstrapped(cfg)
        base_bundle = candidates.bundle_id(cfg)
        champ_pred = _live_replay_pred(cfg)
        if champ_pred is None:
            raise FileNotFoundError("no live signal")
    except Exception as e:
        out["ok"] = False
        out["error"] = f"champion_load_failed:{e}"
        return out

    from app.services.production.train_ensemble import train_and_publish
    try:
        # Keep live champion untouched until the accuracy gate decides.
        train_meta = train_and_publish(cfg, publish=False, source="retrain")
        chal_pred_path = Path(train_meta["signal_path"])
        out["candidate_id"] = train_meta["candidate_id"]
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
    out["comparison"] = {k: short.get(k) for k in ("status", "reason", "range", "coverage", "sessions", "topk_paired")}
    out["comparison_identity"] = g.get("identity")
    out["champion_eval"] = short.get("champion")
    out["challenger_eval"] = short.get("challenger")
    out["champion_long_eval"] = long.get("champion")
    out["challenger_long_eval"] = long.get("challenger")
    out["promote"] = False
    out["screen_passed"] = promote
    out["gate_reason"] = gate_reason
    out["criteria"] = g.get("criteria")
    if defer_offer:
        out["offer"] = {"screen": g, "base_bundle": base_bundle, "base_release": base}
    else:
        cand = candidates.offer(cfg, train_meta["candidate_id"], g, evo, base_bundle=base_bundle, base_release=base)
        out["candidate_status"] = cand["status"]
        out["decision"] = "shadowed" if cand["status"] == "shadow" else "kept_champion"
    out["live_untouched"] = True
    out["ok"] = True
    out["last_challenger_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    out["finished_at"] = out["last_challenger_at"]
    return out


def schedule_challenger(cfg: dict[str, Any], *, force: bool = False) -> dict[str, Any]:
    """Daily path: decide here, train later on the research lane."""
    from app.services.production import candidates, research

    due, reason = should_run_challenger(cfg, force=force)
    out: dict[str, Any] = {"action": "challenger", "due": due, "due_reason": reason, "ok": True, "skipped": True}
    if not due:
        return out
    busy = candidates.active(cfg)
    if busy is not None:
        return {**out, "reason": f"candidate_in_flight:{busy['candidate_id']}"}
    return {**out, **research.enqueue(cfg, "challenger", reason)}


def adapt_ensemble_weights(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Reweight live members on a selection window, screen the result past a purge
    gap, and stage passing weights as a shadow candidate."""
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

    from app.services.production import candidates

    busy = candidates.active(cfg)
    if busy is not None:
        out.update({"ok": True, "skipped": True, "reason": f"candidate_in_flight:{busy['candidate_id']}"})
        return out
    last = (_read_json(state_path(cfg, "last_weight_adapt.json")) or {}).get("finished_at")
    every = int(evo.get("adapt_every_n_days") or 0)
    if last and every and (pd.Timestamp(datetime.now().date()) - pd.Timestamp(str(last)[:10])).days < every:
        out.update({"ok": True, "skipped": True, "reason": f"cooldown:since_{str(last)[:10]}"})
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

    from app.services.production.publication import current_release_id, read_current_meta

    base_release = current_release_id(cfg)
    base_bundle = candidates.bundle_id(cfg)
    end = calendar_end(cfg["paths"]["provider_uri"])
    # Same members/dataset as the live online update; any member failure raises.
    pred_map, fitted, pinned_ensemble, built = _predict_live_members(cfg, model_dir, end)
    out["extra_features"] = built.get("extra_features") or []
    out["fitted_state"] = fitted
    model_ics: dict[str, float] = {}
    model_icirs: dict[str, float] = {}
    lb = int(evo.get("lookback_days") or 40)
    val_days = int(evo.get("adapt_validation_days") or 20)

    # Selection labels must be closed before the screening window opens.
    from app.services.production.evaluation_contract import _slice, normalize_index
    from app.services.production.online import blend_scope
    from app.services.production.universe import scopes

    scope = blend_scope(cfg, end)
    pred_map = {n: normalize_index(x) for n, x in pred_map.items()}
    dates = pred_dates(next(iter(pred_map.values())))
    try:
        sel_start, sel_end, _ = mature_window(cfg, dates, lookback_days=lb, skip_last=selection_skip(cfg, val_days))
    except InsufficientSample as e:
        out.update({"ok": True, "skipped": True, "reason": f"insufficient_selection_window:{e}"})
        return out
    out["selection_window"] = {"start": sel_start, "end": sel_end}
    windowed = {}
    common = None
    for name, pred in pred_map.items():
        w_ = _slice(pred, sel_start, sel_end)
        w_ = w_[np.isfinite(pd.to_numeric(w_["score"], errors="coerce").to_numpy(dtype=float))]
        windowed[name] = w_
        common = w_.index if common is None else common.intersection(w_.index)
    out["selection_common_rows"] = int(len(common))
    for name, pred in windowed.items():
        try:
            ev = evaluate_pred_frame(cfg, pred.loc[common], start=sel_start, end=sel_end)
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
        bad = check_weights(weight_map, min_weight=min_w, max_weight=max_w, members=list(pred_map))
        if bad:
            raise ValueError(",".join(bad))
    except ValueError as e:
        out.update({"ok": True, "skipped": True, "reason": f"weight_constraints:{e}"})
        return out

    blend_kw = {"norm": norm, "ema_span": ema_span, "scope": scope}
    base = combine_ensemble(pred_map, weights=base_weights, **blend_kw)
    weighted = combine_ensemble(pred_map, weights=weight_map, **blend_kw)
    one_over_n = combine_ensemble(pred_map, weights=None, **blend_kw)
    adapt_gate = {
        "promote_min_ic_lift": threshold(evo, "adapt_min_ic_lift", 0.0005),
        "promote_min_icir_lift": threshold(evo, "promote_min_icir_lift", -0.02),
    }
    validation = compare_on_common_sample(cfg, base, weighted, lookback_days=val_days,
                                          min_coverage=threshold(evo, "min_common_coverage", 0.9),
                                          min_days=val_days,
                                          rule=screen_rule(evo, val_days,
                                                           threshold(evo, "min_common_coverage", 0.9)))
    criteria: list[dict[str, Any]] = []
    vr = validation.get("range") or {}
    if validation["status"] != "ok":
        promote, gate_reason = False, f"pending:{validation['reason']}"
    else:
        out["purge_sessions"] = assert_purged(cfg, sel_end, vr["start"])
        criteria = gate_criteria(validation["champion"], validation["challenger"], adapt_gate, require_long=False)
        promote, gate_reason = _verdict(criteria)
    equal_ev = (
        evaluate_pred_frame(cfg, one_over_n, start=vr["start"], end=vr["end"]) if vr else None
    )
    out.update(
        {
            "ok": True,
            "base_weight_problems": check_weights(base_weights, min_weight=min_w, max_weight=max_w)
            if base_weights else [],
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
            "promote": False,
            "screen_passed": promote,
            "gate_reason": gate_reason,
            "criteria": criteria,
            "decision": "kept_current_weights",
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
            "scope": scopes(cfg),
            "weight_bounds": [min_w, max_w],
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
            "trained_at",
            "model_data_cutoff",
            "segments",
            "time_contract",
            "extra_feature_ids",
        ):
            if k in prev and k not in meta:
                meta[k] = prev[k]
        staged = candidates.stage(cfg, weighted, meta, source="adapt_weights")
        screen = {"promote": promote, "reason": gate_reason, "short": validation, "criteria": criteria}
        cand = candidates.offer(cfg, staged["candidate_id"], screen,
                                {**evo, **adapt_gate, "_explicit": sorted({*evo.get("_explicit", []), *adapt_gate})},
                                base_bundle=base_bundle, base_release=base_release,
                                selection=out["selection_window"])
        out["candidate_id"] = staged["candidate_id"]
        out["candidate_status"] = cand["status"]
        if cand["status"] == "shadow":
            out["decision"] = "shadowed"
    out["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    dump_json(state_path(cfg, "last_weight_adapt.json"), out)
    return out


def auto_promote_factors(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """List gate-passed factors awaiting manual review; never writes the registry."""
    cfg = cfg or load_pipeline_config()
    evo = _evo_cfg(cfg)
    if not evo.get("auto_factor_promote", True):
        return {"ok": True, "skipped": True, "reason": "disabled"}
    from app.services.production.factor_contract import FactorRejected, validate_factor
    from app.services.production.factor_promote import accepted_path, load_promoted, quarantine_reason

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
    have: set[str] = set()
    taken = {str(x) for x in promoted.get("parked") or []}
    for f in promoted.get("factors") or []:
        if not isinstance(f, dict):
            continue
        taken.add(str(f.get("name") or ""))
        try:
            have.add(validate_factor(str(f.get("expression") or "")).factor_id)
        except FactorRejected:
            continue
    candidates: list[str] = []
    for row in accepted:
        if not isinstance(row, dict) or not row.get("passed"):
            continue
        name = str(row.get("name") or "").strip()
        expr = str(row.get("expression") or "").strip()
        if not name or name in taken or row.get("usage") == "research_only":
            continue
        try:
            spec = validate_factor(expr)
        except FactorRejected:
            continue
        if spec.factor_id in have or quarantine_reason(cfg, name, expr):
            continue
        have.add(spec.factor_id)
        candidates.append(name)
    max_n = int(evo.get("auto_factor_promote_max") or 8)
    pick = candidates[:max_n]
    if not pick:
        return {"ok": True, "skipped": True, "reason": "nothing_new", "n_candidates": 0}
    return {"ok": True, "skipped": True, "reason": "manual_review_required",
            "n_candidates": len(candidates), "pending_review": pick}


def run_evolve_steps(
    cfg: dict[str, Any] | None = None,
    *,
    skip_challenger: bool = False,
    force_challenger: bool = False,
) -> dict[str, Any]:
    """Post-online evolution steps (shadow → optional challenger → weights → factors)."""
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

    from app.services.production import candidates

    try:
        steps["shadow"] = candidates.advance(cfg)
    except Exception as e:
        steps["shadow_error"] = str(e)

    if skip_challenger:
        steps["challenger"] = {"ok": True, "skipped": True, "reason": "skip_challenger"}
    else:
        try:
            steps["challenger"] = schedule_challenger(cfg, force=force_challenger)
        except Exception as e:
            steps["challenger_error"] = str(e)

    try:
        steps["adapt_weights"] = adapt_ensemble_weights(cfg)
    except Exception as e:
        steps["adapt_weights_error"] = str(e)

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
    from app.services.production.research_store import locate

    chal_at = max(filter(None, ((_read_json(state_path(cfg, "last_evolve.json")) or {}).get("last_challenger_at"),
                                (_read_json(locate(cfg, "state_dir", "last_challenger.json")) or {}).get(
                                    "last_challenger_at"))), default=None)
    if chal_at:
        steps["last_challenger_at"] = chal_at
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
    import os

    from app.services.production.ops_state import set_stage

    steps: dict[str, Any] = {"started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                             "job_run_id": os.environ.get("QLIB_JOB_RUN_ID")}

    if evo.get("sync_instruments_on_daily", True):
        set_stage(cfg, "instruments_sync")
        try:
            steps["instruments_sync"] = sync_instrument_ends(cfg)
        except Exception as e:
            steps["instruments_sync_error"] = str(e)

    set_stage(cfg, "online")
    steps["online"] = run_online_step(cfg)
    set_stage(cfg, "evolve")
    try:
        steps["champion_guard"] = keep_stronger_champion(cfg)
    except Exception as e:
        steps["champion_guard_error"] = str(e)
    steps["evolve"] = run_evolve_steps(
        cfg, skip_challenger=skip_challenger, force_challenger=force_challenger
    )

    # Reports describe the release that is live once every step has settled.
    from app.services.production.publication import current_release_id

    steps["release_id"] = current_release_id(cfg)
    set_stage(cfg, "backfill", release_id=steps["release_id"])
    if cfg.get("loop", {}).get("backfill_on_daily", True):
        steps["backfill"] = backfill_prediction_outcomes()
        if cfg.get("loop", {}).get("record_focus_on_daily", True):
            try:
                from app.services.focus_service import record_daily_focus

                steps["focus_record"] = record_daily_focus(job="evolve_daily")
            except Exception as e:
                steps["focus_record_error"] = str(e)
        steps["learning"] = learning_stats()
    set_stage(cfg, "eval")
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

    if evo.get("daily_portfolio_refresh", True):
        try:
            from app.services.production.portfolio_run import refresh_portfolio_if_stale

            steps["portfolio"] = refresh_portfolio_if_stale(cfg)
        except Exception as e:
            steps["portfolio_error"] = str(e)

    set_stage(cfg, "snapshots")
    try:
        from app.services.industry_service import load_industry_map

        # Page reads never bootstrap the industry map.
        steps["industry_map"] = load_industry_map(Path(cfg["paths"]["state_dir"]) / "industry_map.json",
                                                  auto_refresh=True)[1]
    except Exception as e:
        steps["industry_map_error"] = str(e)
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

    try:
        from app.services.production.snapshot_export import export_snapshot

        steps["snapshot_export"] = export_snapshot(cfg, expect_release=((steps.get("eval") or {}).get("identity") or {}).get("release_id"))
    except Exception as e:
        steps["snapshot_export_error"] = str(e)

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
        "config": {k: evo[k] for k in evo if k not in ("snapshot_dir", "_explicit")},
        "last_evolve": _read_json(state_path(cfg, "last_evolve.json")),
        "last_evolve_daily": _read_json(state_path(cfg, "last_evolve_daily.json")),
        "last_weight_adapt": _read_json(state_path(cfg, "last_weight_adapt.json")),
        "challenger_due": due,
        "challenger_due_reason": reason,
        "ic_history_tail": hist,
        "ic_history_path": str(ic_history_path(cfg)),
        "candidates": _candidates_status(cfg),
    }


def _candidates_status(cfg: dict[str, Any]) -> dict[str, Any]:
    from app.services.production import candidates

    try:
        return candidates.list_candidates(cfg)
    except Exception as e:
        return {"error": str(e)}
