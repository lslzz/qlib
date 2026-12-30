"""Orchestrate the 6 production routes + capabilities 1-9."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from app.services.board_cache import cache_clear
from app.services.prediction_tracker import backfill_prediction_outcomes, learning_stats
from app.services.production.config import DEFAULT_CONFIG, load_pipeline_config
from app.services.production.evaluate import evaluate_production_signal
from app.services.production.factor_gate import run_factor_gates
from app.services.production.online import run_online_step


def _evolve_enabled(cfg: dict[str, Any]) -> bool:
    return bool((cfg.get("evolution") or {}).get("enabled", True))


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _public_report_urls(report_dir: Path, official: dict[str, Any] | None,
                        prefix: str = "/api/production/artifacts") -> dict[str, Any] | None:
    """Rewrite absolute artifact paths to /api/production/artifacts/... for the UI."""
    if not official:
        return None
    out = dict(official)
    root = report_dir.resolve()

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


def _operations(cfg: dict[str, Any]) -> dict[str, Any]:
    from app.services.production.pipeline_status import pipeline_status

    return pipeline_status(cfg)


def get_production_status(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_pipeline_config()
    from app.services.production.candidates import latest_pred_path
    from app.services.production.publication import current_signal_paths, publication_status

    cur = current_signal_paths(cfg)
    meta = _read_json(cur["meta"]) or {}
    try:
        publication = publication_status(cfg, verify=False)
    except Exception as e:
        publication = {"ok": False, "reason": str(e)}
    from app.services.production.research_store import locate, results

    report = Path(cfg["paths"]["report_dir"])
    caps = cfg.get("capabilities") or {}

    def _cap(name: str) -> dict[str, Any] | None:
        return _read_json(locate(cfg, "state_dir", name))

    off = _cap("last_official_report.json")
    rres = results(cfg, "report_dir")
    official = (_public_report_urls(rres, off, "/api/production/research-artifacts")
                if off and str(off.get("report_dir") or "").startswith(str(rres))
                else _public_report_urls(report, off))
    portfolio = _cap("last_portfolio.json") or {}
    soft_topk = _cap("last_soft_topk.json")
    # Prefer dedicated soft_topk file; fall back if portfolio bundle already embeds it.
    if soft_topk is None and isinstance(portfolio.get("soft_topk"), dict):
        soft_topk = portfolio.get("soft_topk")
    if isinstance(soft_topk, dict) and not (soft_topk.get("holdings") or {}).get("holdings"):
        try:
            import pickle
            from app.services.production.portfolio_run import latest_holdings

            pos_path = locate(cfg, "report_dir", "portfolio_soft_topk") / "positions.pkl"
            if pos_path.exists():
                with pos_path.open("rb") as f:
                    soft_topk = {
                        **soft_topk,
                        "holdings": latest_holdings(pickle.load(f), cfg, resolve_names=False),
                    }
        except Exception:
            pass
    hyper = _cap("last_hyperparam.json") or {}
    applied = _cap("applied_lgb_kwargs.json")
    if applied:
        hyper = {**hyper, "ok": True, "applied": applied}
    return {
        "roles": cfg.get("roles") or {},
        "label": cfg.get("label") or {},
        "online": cfg.get("online") or {},
        "signal_exists": cur["pred"].exists(),
        "signal_meta": meta,
        "publication": publication,
        "learning": learning_stats(),
        "latest_eval": _read_json(report / "latest_eval.json"),
        "weekly_report": _read_json(report / "weekly_report.json"),
        "factor_gates": _read_json(report / "factor_gates_latest.json"),
        "factor_states": __import__("app.services.production.factor_promote",
                                    fromlist=["factor_states"]).factor_states(cfg, meta),
        "capabilities": {
            "dataset": caps.get("dataset") or meta.get("dataset"),
            "alpha360": {
                "ok": latest_pred_path(cfg, "a360").exists(),
                "path": str(latest_pred_path(cfg, "a360")),
            },
            "rolling_online": _cap("last_rolling_online.json"),
            "soft_topk": soft_topk,
            "portfolio": {**portfolio, "components": __import__(
                "app.services.production.research", fromlist=["components"]).components(portfolio)}
            if portfolio else None,
            "hyperparam": hyper or None,
            "signal_challengers": _cap("last_signal_challengers.json"),
            "label_ab": _cap("last_label_ab.json"),
            "interpret": _cap("last_interpret.json"),
            "official_report": official,
            "dynamic_bench": _cap("last_dynamic_bench.json"),
            "nested": _cap("last_nested.json"),
            "nested_hf": _cap("last_nested_hf.json"),
            "train": _cap("last_train.json"),
            "rdagent_import": _cap("last_rdagent_import.json"),
            "factor_promote": _cap("last_factor_promote.json"),
            "evolution": (
                __import__(
                    "app.services.production.evolve", fromlist=["evolution_status"]
                ).evolution_status(cfg)
                if _evolve_enabled(cfg)
                else {"enabled": False}
            ),
            "snapshot_1_9": _cap("capabilities_1_9_status.json"),
        },
        "operations": _operations(cfg),
        "config_path": str(DEFAULT_CONFIG),
    }


def run_daily(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Route 1+2+3+4 + champion/challenger evolution (Online Serving–style)."""
    cfg = cfg or load_pipeline_config()
    if _evolve_enabled(cfg):
        from app.services.production.evolve import run_evolve_daily

        return run_evolve_daily(cfg)

    from app.services.production.ops_state import set_stage

    steps: dict[str, Any] = {"started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                             "job_run_id": os.environ.get("QLIB_JOB_RUN_ID")}
    set_stage(cfg, "online")
    steps["online"] = run_online_step(cfg)
    if cfg.get("loop", {}).get("backfill_on_daily", True):
        steps["backfill"] = backfill_prediction_outcomes()
        if cfg.get("loop", {}).get("record_focus_on_daily", True):
            try:
                from app.services.focus_service import record_daily_focus

                steps["focus_record"] = record_daily_focus(job="daily")
            except Exception as e:
                steps["focus_record_error"] = str(e)
        steps["learning"] = learning_stats()
    try:
        steps["eval"] = evaluate_production_signal(cfg)
    except Exception as e:
        steps["eval_error"] = str(e)
    try:
        from app.services.production.snapshot_export import export_snapshot

        steps["snapshot_export"] = export_snapshot(cfg, expect_release=((steps.get("eval") or {}).get("identity") or {}).get("release_id"))
    except Exception as e:
        steps["snapshot_export_error"] = str(e)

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
    """Route 1+5+6: full eval + factor gates + auto-promote + roles snapshot."""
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
    if _evolve_enabled(cfg) and (cfg.get("evolution") or {}).get("auto_factor_promote", True):
        try:
            from app.services.production.evolve import auto_promote_factors

            report["auto_factor_promote"] = auto_promote_factors(cfg)
        except Exception as e:
            report["auto_factor_promote_error"] = str(e)
    if (cfg.get("capabilities") or {}).get("rdagent", {}).get("enabled") and (
        cfg.get("evolution") or {}
    ).get("weekly_rdagent_import", True):
        try:
            from app.services.production.rdagent_import import import_rdagent_factors

            report["rdagent_import"] = import_rdagent_factors(cfg, seed_if_empty=True, run_gates=True)
            if _evolve_enabled(cfg) and (cfg.get("evolution") or {}).get("auto_factor_promote", True):
                from app.services.production.evolve import auto_promote_factors

                report["auto_factor_promote_after_rd"] = auto_promote_factors(cfg)
        except Exception as e:
            report["rdagent_import_error"] = str(e)
    report["learning"] = learning_stats()
    from app.services.production.publication import read_current_meta

    report["signal_meta"] = read_current_meta(cfg)
    from app.services.production.publication import current_release_id, data_version

    errors = sorted(k for k in report if k.endswith("_error"))
    report.update(artifact="weekly_summary", release_id=current_release_id(cfg), data_version=data_version(cfg),
                  asof=(report["signal_meta"] or {}).get("asof"), status="degraded" if errors else "ok",
                  failed=errors)
    path = Path(cfg["paths"]["report_dir"]) / "weekly_report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return report


def _capabilities_plan(cfg: dict[str, Any]) -> list[str]:
    from app.services.production.research_store import locate

    evo = cfg.get("evolution") or {}
    last_hp = _read_json(locate(cfg, "state_dir", "last_hyperparam.json")) or {}
    try:
        finished = datetime.strptime(str(last_hp.get("finished_at") or "")[:10], "%Y-%m-%d")
        fresh = (datetime.now() - finished).days <= 14 and bool(last_hp.get("best_params"))
    except ValueError:
        fresh = False
    from app.services.production.research import weekly_plan

    plan = ["apply_hyperparam" if fresh else "hyperparam", "portfolio", "interpret", "official_report", "nested"]
    if weekly_plan(cfg) == "standalone":
        plan.insert(2, "weekly_replay")
    if evo.get("weekly_alpha360_challenger", True):
        plan.append("alpha360")
    if evo.get("weekly_dynamic_bench", True):
        plan += ["rolling_baseline", "ddgda"]
    if evo.get("weekly_label_ab", True):
        plan.append("label_ab")
    return plan


def run_capabilities_bundle(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Weekly refresh of capabilities 3-9, every stage isolated on the research lane."""
    cfg = cfg or load_pipeline_config()
    from app.services.production import research
    from app.services.production.challengers import run_signal_challengers
    from app.services.production.ops_state import write
    from app.services.production.research_store import results

    def after(out: dict[str, Any]) -> None:
        try:
            out["signal_challengers"] = run_signal_challengers(cfg)
        except Exception as e:
            out["signal_challengers_error"] = str(e)

    out = research.run(cfg, _capabilities_plan(cfg), task="capabilities", after=after)
    if out.get("status") != "busy":
        mode = research.weekly_plan(cfg)
        out["weekly_replay_schedule"] = {"off": "not_scheduled", "conflict": "config_conflict"}.get(mode, mode)
        if mode == "conflict":
            out["weekly_replay_schedule_error"] = "weekly_replay.enabled and weekly_replay.standalone are both set"
            out.update(ok=False, status="failed")
        write(results(cfg, "state_dir") / "last_capabilities_bundle.json", out)
    return out
