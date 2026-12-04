"""Orchestrate the 6 production routes + capabilities 1-9."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from app.services.board_cache import cache_clear
from app.services.prediction_tracker import backfill_prediction_outcomes, learning_stats
from app.services.production.config import load_pipeline_config, signal_meta_path, signal_pred_path
from app.services.production.evaluate import evaluate_production_signal
from app.services.production.factor_gate import run_factor_gates
from app.services.production.online import run_online_step


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _public_report_urls(report_dir: Path, official: dict[str, Any] | None) -> dict[str, Any] | None:
    """Rewrite absolute artifact paths to /api/production/artifacts/... for the UI."""
    if not official:
        return None
    out = dict(official)
    root = report_dir.resolve()
    prefix = "/api/production/artifacts"

    def _rel(p: str) -> str:
        try:
            rel = Path(p).resolve().relative_to(root).as_posix()
            return f"{prefix}/{rel}"
        except Exception:
            name = Path(p).name
            return f"{prefix}/official_report/{name}"

    artifacts = out.get("artifacts") or {}
    graphs = artifacts.get("graphs") or {}
    public_graphs: dict[str, list[str]] = {}
    for key, paths in graphs.items():
        if isinstance(paths, list):
            public_graphs[key] = [_rel(str(p)) for p in paths]
    out["public_graphs"] = public_graphs
    if public_graphs.get("report_graph"):
        out["primary_report_url"] = public_graphs["report_graph"][0]
    elif public_graphs.get("score_ic_graph"):
        out["primary_report_url"] = public_graphs["score_ic_graph"][0]
    return out


def get_production_status(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_pipeline_config()
    meta = _read_json(signal_meta_path(cfg)) or {}
    report = Path(cfg["paths"]["report_dir"])
    state = Path(cfg["paths"]["state_dir"])
    signal_dir = Path(cfg["paths"]["signal_dir"])
    caps = cfg.get("capabilities") or {}
    official = _public_report_urls(report, _read_json(state / "last_official_report.json"))
    portfolio = _read_json(state / "last_portfolio.json") or {}
    soft_topk = _read_json(state / "last_soft_topk.json")
    # Prefer dedicated soft_topk file; fall back if portfolio bundle already embeds it.
    if soft_topk is None and isinstance(portfolio.get("soft_topk"), dict):
        soft_topk = portfolio.get("soft_topk")
    return {
        "roles": cfg.get("roles") or {},
        "label": cfg.get("label") or {},
        "online": cfg.get("online") or {},
        "signal_exists": signal_pred_path(cfg).exists(),
        "signal_meta": meta,
        "learning": learning_stats(),
        "latest_eval": _read_json(report / "latest_eval.json"),
        "weekly_report": _read_json(report / "weekly_report.json"),
        "factor_gates": _read_json(report / "factor_gates_latest.json"),
        "capabilities": {
            "dataset": caps.get("dataset") or meta.get("dataset"),
            "alpha360": {
                "ok": (signal_dir / "pred_a360.pkl").exists(),
                "path": str(signal_dir / "pred_a360.pkl"),
            },
            "rolling_online": _read_json(state / "last_rolling_online.json"),
            "soft_topk": soft_topk,
            "portfolio": portfolio or None,
            "hyperparam": _read_json(state / "last_hyperparam.json"),
            "interpret": _read_json(state / "last_interpret.json"),
            "official_report": official,
            "dynamic_bench": _read_json(state / "last_dynamic_bench.json"),
            "nested": _read_json(state / "last_nested.json"),
            "nested_hf": _read_json(state / "last_nested_hf.json"),
            "train": _read_json(state / "last_train.json"),
            "rdagent_import": _read_json(state / "last_rdagent_import.json"),
            "factor_promote": _read_json(state / "last_factor_promote.json"),
            "snapshot_1_9": _read_json(state / "capabilities_1_9_status.json"),
        },
        "config_path": str(Path(__file__).resolve().parents[4] / "configs" / "production" / "pipeline.yaml"),
    }


def run_daily(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Route 1+2+3+4 (+ rolling online when preferred)."""
    cfg = cfg or load_pipeline_config()
    steps: dict[str, Any] = {"started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    steps["online"] = run_online_step(cfg)
    if cfg.get("loop", {}).get("backfill_on_daily", True):
        steps["backfill"] = backfill_prediction_outcomes()
        steps["learning"] = learning_stats()
    try:
        steps["eval"] = evaluate_production_signal(cfg)
    except Exception as e:
        steps["eval_error"] = str(e)
    if cfg.get("loop", {}).get("clear_board_cache", True):
        cache_clear()
        steps["board_cache"] = "cleared"
    steps["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    Path(cfg["paths"]["state_dir"]).joinpath("last_daily.json").write_text(
        json.dumps(steps, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return steps


def run_weekly_report(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Route 1+5+6: full eval + factor gates + roles snapshot."""
    cfg = cfg or load_pipeline_config()
    report: dict[str, Any] = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "roles": cfg.get("roles"),
        "label": cfg.get("label"),
    }
    try:
        report["eval"] = evaluate_production_signal(cfg)
    except Exception as e:
        report["eval_error"] = str(e)
    try:
        report["factor_gates"] = run_factor_gates(cfg)
    except Exception as e:
        report["factor_gates_error"] = str(e)
    report["learning"] = learning_stats()
    report["signal_meta"] = _read_json(signal_meta_path(cfg)) or {}
    path = Path(cfg["paths"]["report_dir"]) / "weekly_report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return report


def run_capabilities_bundle(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run capabilities 3/5/7 (+ nested) that depend on an existing signal — weekly refresh."""
    cfg = cfg or load_pipeline_config()
    out: dict[str, Any] = {"started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    from app.services.production.interpret import run_interpret
    from app.services.production.nested_day import run_nested
    from app.services.production.official_report import run_official_report
    from app.services.production.portfolio_run import run_portfolio

    try:
        out["portfolio"] = run_portfolio(cfg, mode="all")
    except Exception as e:
        out["portfolio_error"] = str(e)
    try:
        out["interpret"] = run_interpret(cfg)
    except Exception as e:
        out["interpret_error"] = str(e)
    try:
        out["official_report"] = run_official_report(cfg)
    except Exception as e:
        out["official_report_error"] = str(e)
    try:
        out["nested"] = run_nested(cfg, mode="day")
    except Exception as e:
        out["nested_error"] = str(e)
    out["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    Path(cfg["paths"]["state_dir"]).joinpath("last_capabilities_bundle.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return out
