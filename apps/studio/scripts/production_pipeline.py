#!/usr/bin/env python3
"""CLI for Studio production pipeline (6 routes + capabilities 1-9).

Examples:
  python production_pipeline.py daily
  python production_pipeline.py evolve-daily [--skip-challenger|--force-challenger]
  python production_pipeline.py evolve [--skip-challenger|--force-challenger]
  python production_pipeline.py weekly
  python production_pipeline.py status
  python production_pipeline.py publication [status|verify|bootstrap]   # versioned live releases
  python production_pipeline.py publication snapshot            # export a JSON snapshot for lslzz
  python production_pipeline.py candidates [list|terms|advance]
  python production_pipeline.py candidates submit <candidate_id> [validation_attempt_id]
  python production_pipeline.py candidates approve <candidate_id> <approver> <acceptance_version> [note]
  python production_pipeline.py candidates dismiss <candidate_id> <who> [note]
  python production_pipeline.py candidates rollback <candidate_id> <who> [note]
  python production_pipeline.py focus-record <who>   # log today's focus events once
  python production_pipeline.py calibration-report [asof]   # walk-forward Brier per event
  python production_pipeline.py factor-gates
  python production_pipeline.py train [Alpha158]          # research lane; stages a candidate
  python production_pipeline.py train-alpha360
  python production_pipeline.py rolling-online [auto|routine|first|restore]
  python production_pipeline.py research [drain|queue|<stage>...]   # isolated research lane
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
  python production_pipeline.py verify-all   # run every research stage in isolation
  python production_pipeline.py rdagent-import [--seed]
  python production_pipeline.py rdagent-fin-factor
  python production_pipeline.py factor-promote --all
  python production_pipeline.py factor-promote neg_turn_z

Heavy commands (train, portfolio, hyperparam, label-ab, interpret, official-report,
dynamic-bench, nested) run on the isolated research lane and write to research/results.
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


def _report(cfg, task: str, result: dict, *, daily: bool) -> int:
    from app.services.production.jobs import report_result

    try:
        return report_result(cfg, task, result, daily=daily)
    except Exception as e:
        print(f"ops report failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 3 if daily else 0


def _batch(cfg, task: str, fn, *, daily: bool) -> int:
    from app.services.production.jobs import batch

    with batch(cfg, task):
        out = fn()
        _print(out)
        return _report(cfg, task, out, daily=daily)


def main(argv: list[str] | None = None) -> int:
    argv = list(argv or sys.argv[1:])
    if not argv or argv[0] in {"-h", "--help"}:
        print(__doc__)
        return 0
    cmd = argv[0]
    from app.services.production import research

    if cmd in research.ROUTED_COMMANDS:
        cfg = load_pipeline_config()
        if not cfg.get("research_run"):
            try:
                stages = research.stages_for(cfg, argv)
            except ValueError as e:
                print(e, file=sys.stderr)
                return 2
            out = research.run(cfg, stages, task=cmd)
            _print(out)
            return 75 if out.get("status") == "busy" else 0 if out.get("ok") else 1
    if cmd == "research-rolling":
        from app.services.production import research

        out = research.run(load_pipeline_config(), ["rolling_online"], task="rolling-online",
                           args={"rolling_online": ("rolling-online", argv[1] if len(argv) > 1 else "auto")})
        _print(out)
        return 0 if out.get("ok") else 1
    cfg = load_pipeline_config()

    if cmd == "daily":
        return _batch(cfg, "daily", lambda: run_daily(cfg), daily=True)
    elif cmd in {"evolve-daily", "evolve_daily"}:
        from app.services.production.evolve import run_evolve_daily

        skip = any(a in {"--skip-challenger", "--skip_challenger"} for a in argv[1:])
        force = any(a in {"--force-challenger", "--force_challenger"} for a in argv[1:])
        return _batch(cfg, "daily", lambda: run_evolve_daily(cfg, skip_challenger=skip, force_challenger=force),
                      daily=True)
    elif cmd in {"evolve", "evolution"}:
        from app.services.production.evolve import evolution_status, run_evolve_steps

        if any(a in {"--status", "status"} for a in argv[1:]):
            _print(evolution_status(cfg))
        else:
            skip = any(a in {"--skip-challenger", "--skip_challenger"} for a in argv[1:])
            force = any(a in {"--force-challenger", "--force_challenger"} for a in argv[1:])
            def evolve() -> dict:
                out = run_evolve_steps(cfg, skip_challenger=skip, force_challenger=force)
                return {"evolve": out, "started_at": out.get("started_at")}

            return _batch(cfg, "evolve", evolve, daily=False)
    elif cmd == "weekly":
        return _batch(cfg, "weekly", lambda: run_weekly_report(cfg), daily=False)
    elif cmd == "research":
        from app.services.production import research

        sub = argv[1:] or ["queue"]
        if sub == ["queue"]:
            _print(research.queued(cfg))
            return 0
        out = research.drain(cfg) if sub == ["drain"] else research.run(cfg, sub)
        _print(out)
        return 0 if out.get("ok") else 1
    elif cmd == "challenger":
        # Only meaningful inside a research workspace; production passes the offer on later.
        if not cfg.get("research_run"):
            print("challenger runs only inside the research lane: research challenger", file=sys.stderr)
            return 2
        from app.services.production.evolve import run_challenger_retrain
        from app.services.production.ops_state import write

        out = run_challenger_retrain(cfg, force=True, defer_offer=True)
        write(Path(cfg["paths"]["state_dir"]) / "last_challenger.json", out)
        _print(out)
    elif cmd == "status":
        _print(get_production_status(cfg))
    elif cmd in {"publication", "releases"}:
        from app.services.production import publication as pub

        sub = argv[1] if len(argv) > 1 else "status"
        if sub == "bootstrap":
            _print({"release_id": pub.ensure_bootstrapped(cfg)})
        elif sub in {"status", "verify"}:
            _print(pub.publication_status(cfg, verify=sub == "verify"))
        elif sub == "snapshot":
            from app.services.production.snapshot_export import export_snapshot

            _print(export_snapshot(cfg, expect_release=argv[2] if len(argv) > 2 else None))
        else:
            print("usage: publication [status|verify|bootstrap|snapshot]")
            return 2
    elif cmd == "candidates":
        from app.services.production import candidates as cand

        sub = argv[1] if len(argv) > 1 else "list"
        if sub == "list":
            _print(cand.list_candidates(cfg))
        elif sub == "terms":
            from app.services.production.evolve import _evo_cfg

            terms = cand.acceptance_terms(_evo_cfg(cfg))
            _print(terms)
            if not terms["ready"]:
                return 1
        elif sub == "advance":
            _print(cand.advance(cfg))
        elif sub == "submit" and len(argv) > 2:
            _print(cand.submit(cfg, argv[2], argv[3] if len(argv) > 3 else None))
        elif sub == "approve" and len(argv) > 4:
            _print(cand.approve(cfg, argv[2], approver=argv[3], acceptance=argv[4], note=" ".join(argv[5:])))
        elif sub == "dismiss" and len(argv) > 3:
            _print(cand.dismiss(cfg, argv[2], by=argv[3], note=" ".join(argv[4:])))
        elif sub == "rollback" and len(argv) > 3:
            _print(cand.rollback(cfg, argv[2], by=argv[3], note=" ".join(argv[4:])))
        else:
            print("usage: candidates [list|terms|advance|submit <id>|approve <id> <approver> <acceptance_version>|dismiss <id> <who>"
                  "|rollback <id> <who>]")
            return 2
    elif cmd == "focus-record":
        from app.services.focus_service import record_daily_focus

        if len(argv) < 2:
            print("usage: focus-record <who>")
            return 2
        _print(record_daily_focus(job=argv[1]))
    elif cmd == "calibration-report":
        from app.services import probability_calibrate as pc

        hist, days = pc.load_history(), pc.market_sessions() or pc.provider_days()
        asof = argv[1] if len(argv) > 1 else (pc.provider_days() or [""])[-1]
        from app.services.prediction_tracker import clock

        cutoff = pc.training_cutoff(asof, clock(), days)
        bundles = sorted({r.get("model_bundle") for r in hist if r.get("model_bundle")}) or [None]
        _print([pc.calibration_report(e, hist, asof=asof, cutoff=cutoff, engine_version=v, model_version=b,
                                      calendar=days)
                for b in bundles for e, v in (("up_1d", pc.ENGINE_1D), ("up_5d", pc.ENGINE_5D))])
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
        _print(train_and_publish(cfg, dataset_kind=dataset, publish=False))
    elif cmd in {"train-alpha360", "alpha360"}:
        _print(train_alpha360(cfg, publish=False))
    elif cmd == "online":
        return _batch(cfg, "online", lambda: {"online": run_online_step(cfg)}, daily=True)
    elif cmd in {"rolling-online", "rolling"}:
        from app.services.production import research
        from app.services.production.rolling_online import restore_previous_manager, run_rolling_online

        mode = argv[1] if len(argv) > 1 else "auto"
        if mode == "restore":
            _print(restore_previous_manager(cfg))
        elif cfg.get("research_run"):
            _print(run_rolling_online(cfg, mode=mode))
        else:
            out = research.run(cfg, ["rolling_online"], args={"rolling_online": ("rolling-online", mode)},
                               task="rolling-online")
            _print(out)
            return 0 if out.get("ok") else 1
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
        out = run_capabilities_bundle(cfg)
        _print(out)
        if out.get("status") == "busy":
            return 75
        return 0 if out.get("ok") else 1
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
        from app.services.production import research

        out = research.run(cfg, ["rolling_online", "alpha360", "portfolio", "hyperparam", "interpret",
                                 "official_report", "rolling_baseline", "ddgda", "nested"], task="verify-all")
        _print(out)
        return 0 if out.get("ok") else 1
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
