"""Gated signal challengers: Rolling / Alpha360 / Rolling-LGB / DDG-DA."""

from __future__ import annotations

import pickle
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from app.services.production.common import dump_json, state_path
from app.services.production.config import load_pipeline_config
from app.services.production.evolve import (
    _evo_cfg,
    _ic_mean,
    gate_pair,
)
from app.services.production.publication import current_signal_paths


def _candidate_paths(cfg: dict[str, Any]) -> dict[str, Path]:
    from app.services.production.candidates import latest_pred_path
    from app.services.production.research_store import locate
    from app.services.production.rolling_online import signal_path as rolling_signal

    out = {
        "alpha360": latest_pred_path(cfg, "a360"),
        "rolling_lgb": locate(cfg, "signal_dir", "pred_rolling_lgb.pkl"),
        "ddgda": locate(cfg, "signal_dir", "pred_ddgda.pkl"),
    }
    if ((cfg.get("capabilities") or {}).get("rolling_online") or {}).get("enabled", True):
        out = {"rolling_online": rolling_signal(cfg), **out}
    return out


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


def run_signal_challengers(
    cfg: dict[str, Any] | None = None,
    *,
    names: list[str] | None = None,
    promote: bool = True,
) -> dict[str, Any]:
    """Gate available challenger preds against the champion on common mature samples.

    These are bare signals without restorable models, so none goes live here. A
    sole candidate that passes is ``candidate_ready`` for manual approval; picking
    the best of several on the same window is ``research_only``.
    """
    cfg = cfg or load_pipeline_config()
    evo = _evo_cfg(cfg)
    state_name = "last_signal_challengers.json" if promote else "last_signal_challengers_readonly.json"
    out: dict[str, Any] = {
        "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "candidates": {},
    }
    try:
        champ = _load_pred(current_signal_paths(cfg)["replay"])
        champ_asof = _pred_asof(champ)
        out["champion_asof"] = champ_asof
    except Exception as e:
        out.update({"ok": False, "error": f"champion_eval_failed:{e}"})
        dump_json(state_path(cfg, state_name), out)
        return out

    wanted = set(names) if names else None
    ranked: list[tuple[str, float, pd.DataFrame, dict[str, Any], str]] = []
    n_compared = 0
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
            g = gate_pair(cfg, champ, pred, evo)
            short = g["short"]
            ev = short.get("challenger") or {}
            promote_ok, reason = g["promote"], g["reason"]
            ic = _ic_mean(ev)
            row.update({"eval": ev, "champion_eval": short.get("champion"), "promote": promote_ok,
                        "gate_reason": reason, "ic": ic, "criteria": g.get("criteria"), "identity": g.get("identity"),
                        "comparison": {k: short.get(k) for k in ("status", "range", "coverage", "sessions",
                                                                 "topk_paired")}})
            n_compared += 1
            if promote_ok and ic is not None:
                ranked.append((name, float(ic), pred, ev, reason))
        except Exception as e:
            row["error"] = str(e)
        out["candidates"][name] = row

    out["n_compared"] = n_compared
    out["attempts"] = sorted(k for k, r in out["candidates"].items() if "gate_reason" in r and not r.get("stale"))
    if promote and ranked and n_compared == 1 and ranked[0][0] == "rolling_online":
        out.update(decision="research_only", research_winner="rolling_online",
                   gate_reason="rolling_online_is_research_candidate")
    elif promote and ranked and n_compared > 1:
        # Picking the best of several candidates on one window is selection, not validation.
        out["decision"] = "research_only"
        out["research_winner"] = max(ranked, key=lambda x: x[1])[0]
        out["gate_reason"] = f"selected_among_{n_compared}_candidates_on_same_window"
    elif promote and ranked:
        ranked.sort(key=lambda x: x[1], reverse=True)
        winner, ic, pred, ev, reason = ranked[0]
        out["decision"] = "candidate_ready"
        out["candidate"] = winner
        out["candidate_ic"] = ic
        out["candidate_path"] = out["candidates"][winner]["path"]
        out["gate_reason"] = reason
        out["candidate_eval"] = ev
        out["note"] = "screening evidence only; activation goes through a shadow candidate and manual approval"
    else:
        out["decision"] = "kept_champion"
    out["ok"] = True
    out["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    dump_json(state_path(cfg, state_name), out)
    return out
