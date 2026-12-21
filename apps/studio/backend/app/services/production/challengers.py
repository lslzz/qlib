"""Gated signal challengers: Rolling / Alpha360 / Rolling-LGB / DDG-DA."""

from __future__ import annotations

import pickle
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from app.services.production.common import dump_json, state_path
from app.services.production.config import load_pipeline_config, signal_meta_path, signal_pred_path
from app.services.production.evolve import (
    _evo_cfg,
    _ic_mean,
    evaluate_recent_window,
    gate_promote,
    snapshot_champion,
)
from app.services.production.universe import filter_pred_tradeable


def _candidate_paths(cfg: dict[str, Any]) -> dict[str, Path]:
    signal_dir = Path(cfg["paths"]["signal_dir"])
    report_dir = Path(cfg["paths"]["report_dir"])
    return {
        "rolling_online": signal_dir / "pred_rolling.pkl"
        if (signal_dir / "pred_rolling.pkl").exists()
        else report_dir / "rolling_online" / "signals.pkl",
        "alpha360": signal_dir / "pred_a360.pkl",
        "rolling_lgb": signal_dir / "pred_rolling_lgb.pkl",
        "ddgda": signal_dir / "pred_ddgda.pkl",
        "lgb_applied": signal_dir / "pred_lgb_applied.pkl",
    }


def _load_pred(path: Path) -> pd.DataFrame:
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


def _pred_asof(pred: pd.DataFrame) -> str | None:
    if isinstance(pred.index, pd.MultiIndex) and "datetime" in (pred.index.names or []):
        return str(pd.Timestamp(pred.index.get_level_values("datetime").max()).date())
    return None


def _publish_pred(cfg: dict[str, Any], pred: pd.DataFrame, *, source: str) -> dict[str, Any]:
    tradeable = filter_pred_tradeable(pred, cfg)
    out = signal_pred_path(cfg)
    with out.open("wb") as f:
        pickle.dump(pred, f)
    with (out.parent / "pred_tradeable.pkl").open("wb") as f:
        pickle.dump(tradeable, f)
    asof = _pred_asof(pred)
    meta = {
        "published_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "asof": asof,
        "mode": "signal_challenger",
        "source": source,
        "n_rows": int(len(pred)),
        "n_tradeable_rows": int(len(tradeable)),
        "signal_path": str(out),
    }
    signal_meta_path(cfg).write_text(
        __import__("json").dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return meta


def seed_rolling_candidate(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Copy last rolling signals into pred_rolling.pkl when daily routine has not yet rewritten it."""
    cfg = cfg or load_pipeline_config()
    signal_dir = Path(cfg["paths"]["signal_dir"])
    dest = signal_dir / "pred_rolling.pkl"
    src = Path(cfg["paths"]["report_dir"]) / "rolling_online" / "signals.pkl"
    if dest.exists():
        return {"ok": True, "skipped": True, "reason": "already_present", "path": str(dest)}
    if not src.exists():
        return {"ok": False, "skipped": True, "reason": "no_rolling_signals"}
    shutil.copy2(src, dest)
    return {"ok": True, "copied_from": str(src), "path": str(dest)}


def run_signal_challengers(
    cfg: dict[str, Any] | None = None,
    *,
    names: list[str] | None = None,
    promote: bool = True,
) -> dict[str, Any]:
    """Evaluate available challenger preds; promote the best gated winner."""
    cfg = cfg or load_pipeline_config()
    evo = _evo_cfg(cfg)
    seed = seed_rolling_candidate(cfg)
    out: dict[str, Any] = {
        "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "seed_rolling": seed,
        "candidates": {},
    }
    try:
        champ = _load_pred(signal_pred_path(cfg))
        champ_ev = evaluate_recent_window(cfg, champ)
        champ_asof = _pred_asof(champ)
        out["champion_asof"] = champ_asof
    except Exception as e:
        out.update({"ok": False, "error": f"champion_eval_failed:{e}"})
        dump_json(state_path(cfg, "last_signal_challengers.json"), out)
        return out

    wanted = set(names) if names else None
    ranked: list[tuple[str, float, pd.DataFrame, dict[str, Any], str]] = []
    for name, path in _candidate_paths(cfg).items():
        if wanted is not None and name not in wanted:
            continue
        row: dict[str, Any] = {"path": str(path), "exists": path.exists()}
        if not path.exists():
            row["skipped"] = True
            out["candidates"][name] = row
            continue
        try:
            pred = _load_pred(path)
            asof = _pred_asof(pred)
            row["asof"] = asof
            # Recent-window eval anchors on each pred's own last date; a lagging pred
            # would be scored on a different window than the champion.
            if champ_asof and (not asof or asof < champ_asof):
                row.update({"skipped": True, "stale": True, "promote": False,
                            "gate_reason": f"stale:{asof}<{champ_asof}"})
                out["candidates"][name] = row
                continue
            ev = evaluate_recent_window(cfg, pred)
            promote_ok, reason = gate_promote(champ_ev, ev, evo)
            ic = _ic_mean(ev)
            row.update({"eval": ev, "promote": promote_ok, "gate_reason": reason, "ic": ic})
            if promote_ok and ic is not None:
                ranked.append((name, float(ic), pred, ev, reason))
        except Exception as e:
            row["error"] = str(e)
        out["candidates"][name] = row

    out["champion_eval"] = champ_ev
    if promote and ranked:
        ranked.sort(key=lambda x: x[1], reverse=True)
        winner, ic, pred, ev, reason = ranked[0]
        snapshot_champion(cfg)
        meta = _publish_pred(cfg, pred, source=winner)
        snapshot_champion(cfg)
        out["decision"] = "promoted"
        out["winner"] = winner
        out["winner_ic"] = ic
        out["gate_reason"] = reason
        out["meta"] = meta
        out["winner_eval"] = ev
    else:
        out["decision"] = "kept_champion"
    out["ok"] = True
    out["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    dump_json(state_path(cfg, "last_signal_challengers.json"), out)
    return out
