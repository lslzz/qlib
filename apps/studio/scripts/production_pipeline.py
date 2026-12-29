#!/usr/bin/env python3
"""CLI for Studio production pipeline (6 routes + capabilities 1-9).

Examples:
  python production_pipeline.py daily
  python production_pipeline.py evolve-daily [--skip-challenger|--force-challenger]
  python production_pipeline.py evolve [--skip-challenger|--force-challenger]
  python production_pipeline.py weekly
  python production_pipeline.py status
  python production_pipeline.py publication [status|verify|bootstrap]   # versioned live releases
  python production_pipeline.py factor-gates
  python production_pipeline.py train [Alpha158] [--publish]   # candidate only unless --publish
  python production_pipeline.py train-alpha360 [--publish]
  python production_pipeline.py rolling-online
  python production_pipeline.py portfolio [all|topk_dropout|soft_topk|enhanced|weekly]
  python production_pipeline.py accuracy-report
  python production_pipeline.py hyperparam
  python production_pipeline.py apply-hyperparam
  python production_pipeline.py challengers
  python production_pipeline.py label-ab
  python production_pipeline.py interpret
  python production_pipeline.py official-report
  python production_pipeline.py dynamic-bench
  python production_pipeline.py nested
  python production_pipeline.py capabilities
  python production_pipeline.py verify-all
  python production_pipeline.py rdagent-import [--seed]
  python production_pipeline.py rdagent-fin-factor
  python production_pipeline.py factor-promote --all
  python production_pipeline.py factor-promote neg_turn_z
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

from app.services.production.config import load_pipeline_config  # noqa: E402
from app.services.production.factor_gate import run_factor_gates  # noqa: E402
from app.services.production.online import run_online_step  # noqa: E402
from app.services.production.pipeline import (  # noqa: E402
    get_production_status,
    run_capabilities_bundle,
    run_daily,
    run_weekly_report,
)
from app.services.production.train_ensemble import train_alpha360, train_and_publish  # noqa: E402


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def _wants_publish(argv: list[str]) -> bool:
    return "--publish" in argv[1:]


def main(argv: list[str] | None = None) -> int:
    argv = list(argv or sys.argv[1:])
    if not argv or argv[0] in {"-h", "--help"}:
        print(__doc__)
        return 0
    cmd = argv[0]
    cfg = load_pipeline_config()

    if cmd == "daily":
        _print(run_daily(cfg))
    elif cmd in {"evolve-daily", "evolve_daily"}:
        from app.services.production.evolve import run_evolve_daily

        skip = any(a in {"--skip-challenger", "--skip_challenger"} for a in argv[1:])
        force = any(a in {"--force-challenger", "--force_challenger"} for a in argv[1:])
        _print(run_evolve_daily(cfg, skip_challenger=skip, force_challenger=force))
    elif cmd in {"evolve", "evolution"}:
        from app.services.production.evolve import evolution_status, run_evolve_steps

        if any(a in {"--status", "status"} for a in argv[1:]):
            _print(evolution_status(cfg))
        else:
            skip = any(a in {"--skip-challenger", "--skip_challenger"} for a in argv[1:])
            force = any(a in {"--force-challenger", "--force_challenger"} for a in argv[1:])
            _print(run_evolve_steps(cfg, skip_challenger=skip, force_challenger=force))
    elif cmd == "weekly":
        _print(run_weekly_report(cfg))
    elif cmd == "status":
        _print(get_production_status(cfg))
    elif cmd in {"publication", "releases"}:
        from app.services.production import publication as pub

        sub = argv[1] if len(argv) > 1 else "status"
        if sub == "bootstrap":
            _print({"release_id": pub.ensure_bootstrapped(cfg)})
        elif sub in {"status", "verify"}:
            _print(pub.publication_status(cfg, verify=sub == "verify"))
        else:
            print("usage: publication [status|verify|bootstrap]")
            return 2
    elif cmd in {"factor-gates", "factors"}:
        _print(run_factor_gates(cfg))
    elif cmd in {"factor-promote", "promote"}:
        from app.services.production.factor_promote import promote_accepted_factors

        names = [a for a in argv[1:] if not a.startswith("-")]
        all_accepted = any(a in {"--all", "--all-accepted", "all"} for a in argv[1:])
        _print(promote_accepted_factors(cfg, names=names or None, all_accepted=all_accepted))
    elif cmd == "train":
        positional = [a for a in argv[1:] if not a.startswith("-")]
        dataset = positional[0] if positional else None
        _print(train_and_publish(cfg, dataset_kind=dataset, publish=_wants_publish(argv)))
    elif cmd in {"train-alpha360", "alpha360"}:
        _print(train_alpha360(cfg, publish=_wants_publish(argv)))
    elif cmd == "online":
        _print(run_online_step(cfg))
    elif cmd in {"rolling-online", "rolling"}:
        from app.services.production.rolling_online import run_rolling_online

        mode = argv[1] if len(argv) > 1 else "auto"
        _print(run_rolling_online(cfg, mode=mode))
    elif cmd == "portfolio":
        from app.services.production.portfolio_run import run_portfolio

        mode = argv[1] if len(argv) > 1 else "all"
        _print(run_portfolio(cfg, mode=mode))
    elif cmd in {"accuracy-report", "accuracy_report", "accuracy"}:
        from app.services.production.evaluate import run_accuracy_report

        _print(run_accuracy_report(cfg))
    elif cmd in {"hyperparam", "optuna"}:
        from app.services.production.hyperparam import run_hyperparam

        _print(run_hyperparam(cfg))
    elif cmd in {"apply-hyperparam", "apply_hyperparam"}:
        from app.services.production.hyperparam import apply_best_hyperparams

        _print(apply_best_hyperparams(cfg))
    elif cmd in {"challengers", "signal-challengers"}:
        from app.services.production.challengers import run_signal_challengers

        _print(run_signal_challengers(cfg))
    elif cmd in {"label-ab", "label_ab"}:
        from app.services.production.label_ab import run_label_ab

        _print(run_label_ab(cfg))
    elif cmd == "interpret":
        from app.services.production.interpret import run_interpret

        model = argv[1] if len(argv) > 1 else None
        _print(run_interpret(cfg, model_name=model))
    elif cmd in {"official-report", "report"}:
        from app.services.production.official_report import run_official_report

        _print(run_official_report(cfg))
    elif cmd in {"dynamic-bench", "ddgda"}:
        from app.services.production.dynamic_bench import run_dynamic_bench

        mode = argv[1] if len(argv) > 1 else ("ddgda" if cmd == "ddgda" else "all")
        _print(run_dynamic_bench(cfg, mode=mode))
    elif cmd == "nested":
        from app.services.production.nested_day import run_nested

        mode = argv[1] if len(argv) > 1 else "auto"
        _print(run_nested(cfg, mode=mode))
    elif cmd == "capabilities":
        _print(run_capabilities_bundle(cfg))
    elif cmd in {"rdagent-import", "rdagent_import"}:
        from app.services.production.rdagent_import import import_rdagent_factors

        seed = any(a in {"--seed", "--seed-if-empty", "seed"} for a in argv[1:])
        _print(import_rdagent_factors(cfg, seed_if_empty=seed or True, run_gates=True))
    elif cmd in {"rdagent-fin-factor", "rdagent_fin_factor", "fin_factor"}:
        from app.db.database import SessionLocal
        from app.services.rdagent_runner import start_rdagent_job

        db = SessionLocal()
        try:
            job = start_rdagent_job(
                db,
                scenario="fin_factor",
                working_dir=".",
                extra_args=["--loop-n", "1", "--step-n", "1"],
            )
            _print({"ok": True, "job_id": job.id, "status": job.status, "log_path": job.log_path})
        finally:
            db.close()
    elif cmd == "verify-all":
        # Sequential smoke of capabilities 1-9 (may take long).
        results: dict = {"started": True}
        steps = [
            ("1_rolling_online", lambda: __import__(
                "app.services.production.rolling_online", fromlist=["run_rolling_online"]
            ).run_rolling_online(cfg, mode="auto")),
            ("2_alpha360", lambda: train_alpha360(cfg, publish=False)),
            ("3_portfolio", lambda: __import__(
                "app.services.production.portfolio_run", fromlist=["run_portfolio"]
            ).run_portfolio(cfg, mode="all")),
            ("4_hyperparam", lambda: __import__(
                "app.services.production.hyperparam", fromlist=["run_hyperparam"]
            ).run_hyperparam(cfg)),
            ("5_interpret", lambda: __import__(
                "app.services.production.interpret", fromlist=["run_interpret"]
            ).run_interpret(cfg)),
            ("6_multimodel_train", lambda: train_and_publish(cfg, publish=False)),
            ("7_official_report", lambda: __import__(
                "app.services.production.official_report", fromlist=["run_official_report"]
            ).run_official_report(cfg)),
            ("8_dynamic_bench", lambda: __import__(
                "app.services.production.dynamic_bench", fromlist=["run_dynamic_bench"]
            ).run_dynamic_bench(cfg, mode="all")),
            ("9_nested", lambda: __import__(
                "app.services.production.nested_day", fromlist=["run_nested"]
            ).run_nested(cfg, mode="day")),
        ]
        for name, fn in steps:
            try:
                results[name] = {"ok": True, "result": fn()}
            except Exception as e:
                results[name] = {"ok": False, "error": str(e)}
        Path(cfg["paths"]["state_dir"]).joinpath("last_verify_all.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        _print(results)
    else:
        print(f"unknown command: {cmd}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    import signal

    from app.services.production.scratch import pipeline_scratch

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    with pipeline_scratch():
        code = main()
    raise SystemExit(code)
