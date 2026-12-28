"""Orchestrate the 6 production routes + capabilities 1-9."""

from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from app.services.board_cache import cache_clear
from app.services.prediction_tracker import backfill_prediction_outcomes, learning_stats
from app.services.production.config import load_pipeline_config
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
    from app.services.production.publication import current_signal_paths, publication_status

    cur = current_signal_paths(cfg)
    meta = _read_json(cur["meta"]) or {}
    try:
        publication = publication_status(cfg, verify=False)
    except Exception as e:
        publication = {"ok": False, "reason": str(e)}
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
    if isinstance(soft_topk, dict) and not (soft_topk.get("holdings") or {}).get("holdings"):
        try:
            import pickle
            from app.services.production.portfolio_run import latest_holdings

            pos_path = report / "portfolio_soft_topk" / "positions.pkl"
            if pos_path.exists():
                with pos_path.open("rb") as f:
                    soft_topk = {
                        **soft_topk,
                        "holdings": latest_holdings(pickle.load(f), cfg, resolve_names=False),
                    }
        except Exception:
            pass
    hyper = _read_json(state / "last_hyperparam.json") or {}
    applied = _read_json(state / "applied_lgb_kwargs.json")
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
        "capabilities": {
            "dataset": caps.get("dataset") or meta.get("dataset"),
            "alpha360": {
                "ok": (signal_dir / "pred_a360.pkl").exists(),
                "path": str(signal_dir / "pred_a360.pkl"),
            },
            "rolling_online": _read_json(state / "last_rolling_online.json"),
            "soft_topk": soft_topk,
            "portfolio": portfolio or None,
            "hyperparam": hyper or None,
            "signal_challengers": _read_json(state / "last_signal_challengers.json"),
            "label_ab": _read_json(state / "last_label_ab.json"),
            "interpret": _read_json(state / "last_interpret.json"),
            "official_report": official,
            "dynamic_bench": _read_json(state / "last_dynamic_bench.json"),
            "nested": _read_json(state / "last_nested.json"),
            "nested_hf": _read_json(state / "last_nested_hf.json"),
            "train": _read_json(state / "last_train.json"),
            "rdagent_import": _read_json(state / "last_rdagent_import.json"),
            "factor_promote": _read_json(state / "last_factor_promote.json"),
            "evolution": (
                __import__(
                    "app.services.production.evolve", fromlist=["evolution_status"]
                ).evolution_status(cfg)
                if _evolve_enabled(cfg)
                else {"enabled": False}
            ),
            "snapshot_1_9": _read_json(state / "capabilities_1_9_status.json"),
        },
        "config_path": str(Path(__file__).resolve().parents[4] / "configs" / "production" / "pipeline.yaml"),
    }


def run_daily(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Route 1+2+3+4 + champion/challenger evolution (Online Serving–style)."""
    cfg = cfg or load_pipeline_config()
    if _evolve_enabled(cfg):
        from app.services.production.evolve import run_evolve_daily

        return run_evolve_daily(cfg)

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
    path = Path(cfg["paths"]["report_dir"]) / "weekly_report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return report


def _build_isolated_stage_cmd(
    cli_args: list[str],
    *,
    mem_high_pct: int = 80,
    mem_max_pct: int = 85,
    use_systemd_run: bool | None = None,
) -> list[str]:
    """Build a subprocess command for a heavy pipeline stage with optional cgroup RAM guard."""
    script_path = Path(__file__).resolve().parents[4] / "scripts" / "production_pipeline.py"
    base_cmd = [sys.executable, str(script_path), *cli_args]
    if use_systemd_run is None:
        use_systemd_run = shutil.which("systemd-run") is not None
    if not use_systemd_run:
        return base_cmd
    hi = max(50, min(95, int(mem_high_pct)))
    mx = max(hi, min(95, int(mem_max_pct)))
    return [
        "systemd-run",
        "--user",
        "--scope",
        "--quiet",
        f"-p",
        f"MemoryHigh={hi}%",
        f"-p",
        f"MemoryMax={mx}%",
        "-p",
        "MemorySwapMax=4G",
        "--",
        *base_cmd,
    ]


def _run_isolated_stage(
    cli_args: list[str],
    cfg: dict[str, Any],
    *,
    state_file: str | None = None,
    timeout_sec: int = 7200,
) -> dict[str, Any]:
    """Run a heavy weekly stage in a dedicated child process so OS reclaims 100% RAM on exit."""
    evo = cfg.get("evolution") or {}
    mem_high = int(evo.get("capabilities_memory_high_pct", 80))
    mem_max = int(evo.get("capabilities_memory_max_pct", 85))

    studio_root = Path(__file__).resolve().parents[4]
    env = dict(os.environ)
    # Ensure systemd-run --user works inside headless cron where XDG_RUNTIME_DIR is unset
    uid = os.getuid()
    runtime_dir = env.get("XDG_RUNTIME_DIR") or f"/run/user/{uid}"
    if Path(runtime_dir).exists():
        env.setdefault("XDG_RUNTIME_DIR", runtime_dir)
        bus = Path(runtime_dir) / "bus"
        if bus.exists():
            env.setdefault("DBUS_SESSION_BUS_ADDRESS", f"unix:path={bus}")
    backend_dir = str(studio_root / "backend")
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{backend_dir}:{prev_pp}" if prev_pp else backend_dir
    if cfg.get("paths", {}).get("mlflow_uri"):
        env.setdefault("MLFLOW_TRACKING_URI", str(cfg["paths"]["mlflow_uri"]))

    cmd = _build_isolated_stage_cmd(
        cli_args,
        mem_high_pct=mem_high,
        mem_max_pct=mem_max,
    )
    proc = subprocess.run(
        cmd,
        cwd=str(studio_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    # Fallback without systemd-run if user dbus/systemd session isn't available (e.g., headless cron)
    if proc.returncode != 0 and cmd[0] == "systemd-run" and (
        "Failed to connect to bus" in (proc.stderr or "")
        or "No medium found" in (proc.stderr or "")
        or "systemd-run" in (proc.stderr or "")
    ):
        cmd_plain = _build_isolated_stage_cmd(cli_args, use_systemd_run=False)
        proc = subprocess.run(
            cmd_plain,
            cwd=str(studio_root),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )

    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip()[-400:]
        if proc.returncode in (-9, 137):
            raise RuntimeError(
                f"stage {' '.join(cli_args)} hit {mem_max}% RAM cgroup guard (exit {proc.returncode}); host protected"
            )
        raise RuntimeError(f"stage {' '.join(cli_args)} failed (exit {proc.returncode}): {err_tail}")

    if state_file:
        loaded = _read_json(Path(cfg["paths"]["state_dir"]) / state_file)
        if loaded is not None:
            return loaded
    return {"ok": True, "stage": cli_args, "isolated": True}


def run_capabilities_bundle(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run capabilities 3/5/7 (+ nested) and isolated sequential heavy benchmarks — weekly refresh."""
    cfg = cfg or load_pipeline_config()
    out: dict[str, Any] = {"started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    from app.services.production.challengers import run_signal_challengers
    from app.services.production.dynamic_bench import run_dynamic_bench
    from app.services.production.hyperparam import apply_best_hyperparams, run_hyperparam
    from app.services.production.interpret import run_interpret
    from app.services.production.label_ab import run_label_ab
    from app.services.production.nested_day import run_nested
    from app.services.production.official_report import run_official_report
    from app.services.production.portfolio_run import run_portfolio
    from app.services.production.train_ensemble import train_alpha360

    evo = cfg.get("evolution") or {}
    isolate = bool(evo.get("capabilities_subprocess_isolation", True))
    last_hp = _read_json(Path(cfg["paths"]["state_dir"]) / "last_hyperparam.json") or {}
    stale_hp = True
    try:
        finished = str(last_hp.get("finished_at") or "")[:10]
        if finished:
            from pandas import Timestamp

            stale_hp = (Timestamp(datetime.now().date()) - Timestamp(finished)).days > 14
    except Exception:
        stale_hp = True
    try:
        out["hyperparam"] = run_hyperparam(cfg) if stale_hp else apply_best_hyperparams(cfg)
    except Exception as e:
        out["hyperparam_error"] = str(e)
        try:
            out["hyperparam_apply"] = apply_best_hyperparams(cfg)
        except Exception as e2:
            out["hyperparam_apply_error"] = str(e2)

    try:
        out["portfolio"] = run_portfolio(cfg, mode="all")
    except Exception as e:
        out["portfolio_error"] = str(e)
    gc.collect()
    try:
        out["interpret"] = run_interpret(cfg)
    except Exception as e:
        out["interpret_error"] = str(e)
    gc.collect()
    try:
        out["official_report"] = run_official_report(cfg)
    except Exception as e:
        out["official_report_error"] = str(e)
    gc.collect()
    try:
        out["nested"] = run_nested(cfg, mode="day")
    except Exception as e:
        out["nested_error"] = str(e)
    gc.collect()

    # Heavy benchmarks run strictly sequentially in isolated child processes (85% RAM cgroup cap)
    # so each process exits cleanly and returns 100% of its memory to the OS before the next starts.
    if evo.get("weekly_alpha360_challenger", True):
        try:
            out["alpha360"] = (
                _run_isolated_stage(["train-alpha360", "--no-publish"], cfg, state_file="last_train_a360.json")
                if isolate
                else train_alpha360(cfg, publish=False)
            )
        except Exception as e:
            out["alpha360_error"] = str(e)
        gc.collect()

    if evo.get("weekly_dynamic_bench", True):
        if isolate:
            db_out: dict[str, Any] = {"started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
            try:
                db_out["rolling_baseline"] = _run_isolated_stage(
                    ["dynamic-bench", "rolling"], cfg, state_file="last_rolling_baseline.json"
                )
            except Exception as e:
                db_out["rolling_baseline_error"] = str(e)
            try:
                db_out["ddgda"] = _run_isolated_stage(
                    ["dynamic-bench", "ddgda"], cfg, state_file="last_ddgda.json"
                )
            except Exception as e:
                db_out["ddgda_error"] = str(e)
            db_out["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            Path(cfg["paths"]["state_dir"]).joinpath("last_dynamic_bench.json").write_text(
                json.dumps(db_out, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )
            out["dynamic_bench"] = db_out
        else:
            try:
                out["dynamic_bench"] = run_dynamic_bench(cfg, mode="all")
            except Exception as e:
                out["dynamic_bench_error"] = str(e)
        gc.collect()

    if evo.get("weekly_label_ab", True):
        try:
            out["label_ab"] = (
                _run_isolated_stage(["label-ab"], cfg, state_file="last_label_ab.json")
                if isolate
                else run_label_ab(cfg)
            )
        except Exception as e:
            out["label_ab_error"] = str(e)
        gc.collect()

    try:
        out["signal_challengers"] = run_signal_challengers(cfg)
    except Exception as e:
        out["signal_challengers_error"] = str(e)
    gc.collect()
    out["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    Path(cfg["paths"]["state_dir"]).joinpath("last_capabilities_bundle.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return out
