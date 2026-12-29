"""Heavy research lane beside the daily pipeline.

One research run at a time works on a private copy of a pinned release. Each
stage runs in its own cgroup and writes only inside the run directory. A
successful stage's declared outputs are moved into ``research/results``;
production signals, models, state and reports are never overwritten.
"""

from __future__ import annotations

import copy
import fcntl
import json
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import yaml

from app.services.production import alerts, isolation, ops_state
from app.services.production.research_store import locate, results, root

STUDIO = isolation.STUDIO
PIPE = STUDIO / "scripts" / "production_pipeline.py"
KEYS = ("signal_dir", "report_dir", "state_dir")
INPUT_STATE = ("accepted_factors.json", "applied_lgb_kwargs.json", "promoted_factors.yaml", "industry_map.json",
               "last_hyperparam.json", "last_portfolio.json", "last_train_a158.json", "last_train_a360.json",
               "last_soft_topk.json", "last_evolve.json", "last_challenger.json")
INPUT_REPORTS = ("ic_history.jsonl", "latest_eval.json", "factor_gates_latest.json")


@dataclass(frozen=True)
class Stage:
    args: tuple[str, ...]
    state: str
    extra_state: tuple[str, ...] = ()
    reports: tuple[str, ...] = ()
    signals: tuple[str, ...] = ()
    inputs: tuple[str, ...] = ()
    candidates: bool = False


STAGES: dict[str, Stage] = {
    "hyperparam": Stage(("hyperparam",), "last_hyperparam.json", ("applied_lgb_kwargs.json",), ("hyperparam",)),
    "apply_hyperparam": Stage(("apply-hyperparam",), "applied_lgb_kwargs.json", reports=("hyperparam",),
                              inputs=("hyperparam",)),
    "portfolio": Stage(("portfolio", "all"), "last_portfolio.json",
                       ("last_riskdata.json", "last_topk_dropout.json", "last_soft_topk.json",
                        "last_enhanced_indexing.json", "last_weekly_replay.json"),
                       ("portfolio_topk_dropout", "portfolio_soft_topk", "portfolio_enhanced_indexing",
                        "weekly_replay")),
    "portfolio_topk": Stage(("portfolio", "topk_dropout"), "last_portfolio.json", ("last_topk_dropout.json",),
                            ("portfolio_topk_dropout",)),
    "portfolio_soft": Stage(("portfolio", "soft_topk"), "last_soft_topk.json",
                            reports=("portfolio_soft_topk",)),
    "portfolio_enhanced": Stage(("portfolio", "enhanced"), "last_enhanced_indexing.json", ("last_riskdata.json",),
                                ("portfolio_enhanced_indexing",)),
    "riskdata": Stage(("portfolio", "riskdata"), "last_riskdata.json"),
    "weekly_replay": Stage(("portfolio", "weekly"), "last_weekly_replay.json", reports=("weekly_replay",)),
    "interpret": Stage(("interpret",), "last_interpret.json", reports=("interpret",)),
    "official_report": Stage(("official-report",), "last_official_report.json", ("last_soft_topk.json",),
                             ("official_report", "portfolio_soft_topk"), inputs=("portfolio_soft_topk",)),
    "nested": Stage(("nested", "day"), "last_nested.json", reports=("nested_day",)),
    "nested_hf": Stage(("nested", "hf"), "last_nested.json", ("last_nested_hf.json",), ("nested_hf",)),
    "train": Stage(("train", "Alpha158"), "last_train_a158.json", candidates=True),
    "alpha360": Stage(("train-alpha360", "--no-publish"), "last_train_a360.json", candidates=True),
    "rolling_baseline": Stage(("dynamic-bench", "rolling"), "last_rolling_baseline.json",
                              ("last_dynamic_bench.json",), ("dynamic_bench",), ("pred_rolling_lgb.pkl",),
                              ("dynamic_bench",)),
    "ddgda": Stage(("dynamic-bench", "ddgda"), "last_ddgda.json", ("last_dynamic_bench.json",), ("dynamic_bench",),
                   ("pred_ddgda.pkl",), ("dynamic_bench",)),
    "label_ab": Stage(("label-ab",), "last_label_ab.json"),
    "challenger": Stage(("challenger",), "last_challenger.json", ("last_train_a158.json",), candidates=True),
    "rolling_online": Stage(("rolling-online", "auto"), "last_rolling_online.json"),
}


def queue_path(cfg: dict[str, Any]) -> Path:
    return ops_state.peek_dir(cfg) / "research_queue.json"


@contextmanager
def _queue(cfg: dict[str, Any]) -> Iterator[dict[str, Any]]:
    d = ops_state.ops_dir(cfg)
    with (d / ".research_queue.lock").open("a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        q = ops_state.read(queue_path(cfg)) or {}
        yield q
        ops_state.write(queue_path(cfg), q)


def enqueue(cfg: dict[str, Any], stage: str, reason: str) -> dict[str, Any]:
    """Ask for a heavy stage without running it on the caller's path."""
    if stage not in STAGES:
        raise ValueError(f"unknown research stage: {stage}")
    with _queue(cfg) as q:
        q.setdefault(stage, {"reason": reason, "queued_at": ops_state.now_s()})
    return {"ok": True, "skipped": True, "status": "deferred", "stage": stage, "reason": reason}


def queued(cfg: dict[str, Any]) -> dict[str, Any]:
    return ops_state.read(queue_path(cfg)) or {}


def lock_path(cfg: dict[str, Any]) -> Path:
    return root(cfg) / ops_state.RESEARCH_LOCK


@contextmanager
def lane_lock(cfg: dict[str, Any]) -> Iterator[bool]:
    path = lock_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as fh:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def workspace(cfg: dict[str, Any], run_id: str) -> tuple[Path, dict[str, Any]]:
    """Copy the inputs of one run next to its private outputs."""
    from app.services.production import publication as pub

    src_sig = Path(cfg["paths"]["signal_dir"])
    wd = root(cfg) / "runs" / run_id
    dst = {"signal_dir": wd / "signals", "report_dir": wd / "reports", "state_dir": wd / "state"}
    for p in dst.values():
        p.mkdir(parents=True)
    rel_dst = dst["signal_dir"] / pub.RELEASES_DIR
    rel_dst.mkdir()
    with pub.publish_lock(cfg, timeout=120):
        rel = pub.open_current(cfg)
        if rel is not None:
            rel.verify()
            shutil.copytree(rel.path, rel_dst / rel.release_id)
            shutil.copy2(src_sig / pub.CURRENT_FILE, dst["signal_dir"] / pub.CURRENT_FILE)
            # Provenance of older published dates needs only their manifests.
            for owner in set(rel.ledger().values()) - {rel.release_id}:
                o = pub.releases_root(cfg) / owner
                if (o / pub.MANIFEST).is_file() and (o / pub.META).is_file():
                    (rel_dst / owner).mkdir()
                    for f in (pub.MANIFEST, pub.META):
                        shutil.copy2(o / f, rel_dst / owner / f)
        for f in src_sig.glob("pred_*"):
            if f.is_file():
                shutil.copy2(f, dst["signal_dir"] / f.name)
        if (src_sig / "models").is_dir():
            shutil.copytree(src_sig / "models", dst["signal_dir"] / "models")
    for name in INPUT_STATE:
        f = locate(cfg, "state_dir", name)
        if f.is_file():
            shutil.copy2(f, dst["state_dir"] / name)
    for name in ("pred_rolling_lgb.pkl", "pred_ddgda.pkl"):
        f = locate(cfg, "signal_dir", name)
        if f.is_file():
            shutil.copy2(f, dst["signal_dir"] / name)
    for name in INPUT_REPORTS:
        f = Path(cfg["paths"]["report_dir"]) / name
        if f.is_file():
            shutil.copy2(f, dst["report_dir"] / name)

    conf = copy.deepcopy(cfg)
    conf["paths"].update({k: str(v) for k, v in dst.items()})
    conf["paths"]["research_root"] = str(root(cfg))
    # Persistent so a resumed rolling manager still finds its experiments.
    conf["paths"]["mlflow_uri"] = f"file:{(root(cfg) / 'mlruns').resolve()}"
    cache = root(cfg) / "cache"
    caps = conf.setdefault("capabilities", {})
    port = caps.setdefault("portfolio", {})
    risk_src, risk_dst = Path(port.get("riskdata_root") or Path(cfg["paths"]["state_dir"]) / "riskdata"), cache / "riskdata"
    if risk_src.is_dir() and not risk_dst.exists():
        # Seed once so the lane starts warm while never writing the production cache.
        tmp = cache / f".riskdata-{run_id}"
        shutil.copytree(risk_src, tmp)
        os.replace(tmp, risk_dst)
    port["riskdata_root"] = str(risk_dst)
    db = caps.setdefault("dynamic_bench", {})
    db["ddgda_cache_root"] = str(cache / "ddgda")
    db.pop("ddgda_working_dir", None)
    hyp = caps.get("hyperparam")
    if isinstance(hyp, dict):
        hyp.pop("storage", None)
    fc = conf["paths"].get("factor_candidates")
    if fc:
        conf["paths"]["factor_candidates"] = str(wd / "factor_candidates.yaml")
        if Path(fc).is_file():
            shutil.copy2(fc, wd / "factor_candidates.yaml")
    conf["research_run"] = {"run_id": run_id, "release_id": rel.release_id if rel else None,
                            "data_version": pub.data_version(cfg), "created_at": ops_state.now_s()}
    (wd / "pipeline.yaml").write_text(
        yaml.safe_dump(json.loads(json.dumps(conf, default=str)), allow_unicode=True, sort_keys=False),
        encoding="utf-8")
    ops_state.write(wd / "inputs.json", conf["research_run"])
    return wd, conf


def _fingerprint(p: Path) -> tuple[Any, ...]:
    if p.is_dir():
        return tuple(sorted((str(c.relative_to(p)), c.stat().st_ino, c.stat().st_mtime_ns, c.stat().st_size)
                            for c in p.rglob("*") if c.is_file()))
    try:
        st = p.stat()
    except OSError:
        return ()
    return (st.st_ino, st.st_mtime_ns, st.st_size)


def _rebase(text: str, cfg: dict[str, Any], conf: dict[str, Any]) -> str:
    """Point references inside results at where the artifact will live."""
    w, prod = conf["paths"], cfg["paths"]
    text = text.replace(f"{w['signal_dir']}/candidates/", f"{prod['signal_dir']}/candidates/")
    for key in KEYS:
        mine = f"{w[key]}/"
        if mine not in text:
            continue
        parts = text.split(mine)
        out = [parts[0]]
        for part in parts[1:]:
            head = part.split("/", 1)[0].split('"', 1)[0]
            target = results(cfg, key) / head
            base = results(cfg, key) if target.exists() or head in _DECLARED[key] else Path(prod[key])
            out.append(f"{base}/{part}")
        text = "".join(out)
    return text


_DECLARED = {
    "state_dir": {n for s in STAGES.values() for n in (s.state, *s.extra_state)},
    "report_dir": {n for s in STAGES.values() for n in s.reports},
    "signal_dir": {n for s in STAGES.values() for n in s.signals},
}


def _store_json(cfg: dict[str, Any], conf: dict[str, Any], src: Path, dst: Path, *, merge: bool = False) -> None:
    obj = json.loads(_rebase(src.read_text(encoding="utf-8"), cfg, conf))
    if isinstance(obj, dict) and dst.name.startswith("last_"):
        stamp = {"research_run_id": conf["research_run"]["run_id"],
                 "input_release_id": conf["research_run"]["release_id"]}
        if merge:
            prev = ops_state.read(locate(cfg, "state_dir", dst.name)) or {}
            obj = {**prev, **{k: v for k, v in obj.items() if k != "started_at"}}
        obj.update(stamp)
    ops_state.write(dst, obj)


def _store_dir(cfg: dict[str, Any], conf: dict[str, Any], src: Path, dst: Path) -> None:
    run_id = conf["research_run"]["run_id"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp, old = dst.with_name(f".{dst.name}.in-{run_id}"), dst.with_name(f".{dst.name}.out-{run_id}")
    shutil.copytree(src, tmp)
    for f in tmp.rglob("*.json"):
        f.write_text(_rebase(f.read_text(encoding="utf-8"), cfg, conf), encoding="utf-8")
    if dst.exists():
        os.replace(dst, old)
    os.replace(tmp, dst)
    shutil.rmtree(old, ignore_errors=True)


def _outputs(stage: Stage) -> list[tuple[str, str]]:
    return ([("signal_dir", n) for n in stage.signals] + [("report_dir", n) for n in stage.reports]
            + [("state_dir", n) for n in (*stage.extra_state, stage.state)])


def adopt(cfg: dict[str, Any], conf: dict[str, Any], name: str, before: dict[tuple[str, str], Any],
          new_candidates: list[Path]) -> list[str]:
    stage = STAGES[name]
    done: list[str] = []
    if stage.candidates:
        from app.services.production.candidates import import_candidate

        for c in new_candidates:
            import_candidate(cfg, c)
            done.append(f"candidates/{c.name}")
    for key, item in _outputs(stage):
        src = Path(conf["paths"][key]) / item
        now = _fingerprint(src)
        if not now or now == before[(key, item)]:
            continue
        dst = results(cfg, key) / item
        if src.is_dir():
            _store_dir(cfg, conf, src, dst)
        elif item.endswith(".json"):
            _store_json(cfg, conf, src, dst,
                        merge=item == "last_dynamic_bench.json" or (name == "portfolio_topk" and item == stage.state))
        else:
            from app.services.production.publication import _atomic_copy

            dst.parent.mkdir(parents=True, exist_ok=True)
            _atomic_copy(src, dst)
        done.append(f"{dst.parent.name}/{item}")
    return done


def _candidates(conf: dict[str, Any]) -> set[Path]:
    d = Path(conf["paths"]["signal_dir"]) / "candidates"
    return {p for p in d.iterdir() if p.is_dir() and not p.name.startswith(".")} if d.is_dir() else set()


def _result_problem(name: str, result: dict[str, Any]) -> tuple[str, str] | None:
    if result.get("ok") is False and not result.get("skipped"):
        return "failed", str(result.get("error") or result.get("blocked_reason") or result.get("reason") or "failed")
    if name == "portfolio":
        runs = {k: v for k, v in result.items() if isinstance(v, dict) and "ok" in v}
        if runs and not any(v.get("ok") for v in runs.values() if v is not result.get("riskdata")):
            return "blocked", ",".join(result.get("blocked") or runs)
    if name in ("rolling_baseline", "ddgda") and (result.get("harvested") or {}).get("ok") is False:
        return "harvest_failed", str(result["harvested"].get("error"))
    if name == "label_ab" and not any(r.get("ok") for r in result.get("rows") or []):
        return "failed", "no_label_trained"
    if name == "hyperparam" and not result.get("best_params"):
        return "failed", "no_completed_trial"
    return None


def _seed_ddgda(cfg: dict[str, Any], conf: dict[str, Any]) -> None:
    """Copy the newest reusable DDG-DA cache once; the original is left alone."""
    dst = Path(conf["capabilities"]["dynamic_bench"]["ddgda_cache_root"])
    if dst.is_dir() and any(dst.glob("ddgda_*")):
        return
    src = sorted((d for d in Path(cfg["paths"]["state_dir"]).glob("ddgda_*")
                  if d.is_dir() and any(d.glob("internal_data_s*.pkl"))), key=lambda d: d.name)
    if src:
        dst.mkdir(parents=True, exist_ok=True)
        tmp = dst / f".seed-{src[-1].name}"
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(src[-1], tmp)
        os.replace(tmp, dst / src[-1].name)


def run_stage(cfg: dict[str, Any], conf: dict[str, Any], wd: Path, name: str, *,
              runner: Callable[..., dict[str, Any]] | None = None, args: tuple[str, ...] | None = None) -> dict[str, Any]:
    from app.services.production.publication import data_version

    stage = STAGES[name]
    run_id = conf["research_run"]["run_id"]
    state = Path(cfg["paths"]["state_dir"])
    w = conf["paths"]
    if name == "ddgda":
        _seed_ddgda(cfg, conf)
    for r in stage.inputs:
        s, d = locate(cfg, "report_dir", r), Path(w["report_dir"]) / r
        if s.is_dir() and not d.exists():
            shutil.copytree(s, d)
    before = {(k, n): _fingerprint(Path(w[k]) / n) for k, n in _outputs(stage)}
    known = _candidates(conf)
    env = {k: v for k, v in os.environ.items() if k not in ("QLIB_JOB_RUN_ID", "QLIB_JOB_LANE", "TMPDIR",
                                                            "JOBLIB_TEMP_FOLDER")}
    env.update(QLIB_RESEARCH_STAGE=name, QLIB_STUDIO_PIPELINE_CONFIG=str(wd / "pipeline.yaml"), PYTHONPATH=str(STUDIO / "backend"),
               QLIB_SCRATCH_ROOT=str(wd / "scratch"))
    env.setdefault("STUDIO_QLIB_KERNELS", str(max(1, (os.cpu_count() or 4) - 2)))
    if w.get("mlflow_uri"):
        env["MLFLOW_TRACKING_URI"] = env["QLIB_MLFLOW_URI"] = str(w["mlflow_uri"])
    stale = data_version(cfg) != conf["research_run"]["data_version"]
    if stale:
        rec = {"stage": name, "run_id": run_id, "started_at": ops_state.now_s(), "finished_at": ops_state.now_s(),
               "ok": False, "status": "input_changed", "reason": "provider_updated_during_run"}
        ops_state.record_stage(state, rec)
    else:
        rec = dict((runner or isolation.run_isolated)(
            [sys.executable, str(PIPE), *(args or stage.args)], cfg, stage=name, run_id=run_id,
            workdir=wd / "logs", cwd=STUDIO, env=env, state=state))
    shutil.rmtree(wd / "scratch", ignore_errors=True)
    if rec.get("status") == "ok":
        out_file = Path(w["state_dir"]) / stage.state
        fresh = _fingerprint(out_file)
        result = ops_state.read(out_file) if fresh and fresh != before[("state_dir", stage.state)] else None
        problem = None
        if not isinstance(result, dict):
            problem = ("missing_output", "stage_wrote_no_result")
        elif data_version(cfg) != conf["research_run"]["data_version"]:
            problem = ("input_changed", "provider_updated_during_stage")
        else:
            problem = _result_problem(name, result)
        if problem is None:
            try:
                rec["adopted"] = adopt(cfg, conf, name, before, sorted(_candidates(conf) - known))
                if name == "challenger":
                    rec["decision"] = _offer(cfg, result)
            except Exception as e:
                problem = ("adopt_failed", f"{type(e).__name__}:{e}")
        if problem is not None:
            rec.update(ok=False, status=problem[0], reason=alerts.scrub(problem[1]))
        ops_state.record_stage(state, rec)
    if rec.get("status") == "ok":
        alerts.resolve(state, f"research.{name}")
    else:
        alerts.raise_alert(state, target=ops_state.now_s()[:10], stage=f"research.{name}", reason=rec["status"],
                           detail=f"{rec.get('reason') or ''} exit={rec.get('exit_code')}")
    return rec


def _offer(cfg: dict[str, Any], result: dict[str, Any]) -> str:
    from app.services.production import candidates, evolve

    offer = result["offer"]
    if candidates.bundle_id(cfg) != offer["base_bundle"]:
        c = candidates.open_candidate(cfg, result["candidate_id"])
        candidates._set_state(c, "research_only", reason="live_bundle_changed_during_training")
        status, decision = "research_only", "kept_champion"
    else:
        cand = candidates.offer(cfg, result["candidate_id"], offer["screen"], evolve._evo_cfg(cfg),
                                base_bundle=offer["base_bundle"], base_release=offer["base_release"])
        status = cand["status"]
        decision = "shadowed" if status == "shadow" else "kept_champion"
    path = results(cfg, "state_dir") / "last_challenger.json"
    saved = ops_state.read(path) or {}
    saved.pop("offer", None)
    saved.update(candidate_status=status, decision=decision)
    ops_state.write(path, saved)
    return decision


def run(cfg: dict[str, Any], stages: list[str], *, runner: Callable[..., dict[str, Any]] | None = None,
        task: str = "research", args: dict[str, tuple[str, ...]] | None = None,
        after: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
    """Run ``stages`` one after another; refuse rather than wait when the lane is busy."""
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise ValueError(f"unknown research stages: {unknown}")
    with lane_lock(cfg) as got:
        if not got:
            return {"ok": False, "skipped": True, "status": "busy", "reason": "research_lane_busy"}
        state = cfg["paths"]["state_dir"]
        job = ops_state.begin_job(state, task, lane="research")
        out: dict[str, Any] = {"run_id": job["run_id"], "started_at": job["started_at"], "stages": {}}
        try:
            wd, conf = workspace(cfg, job["run_id"])
            out["inputs"] = conf["research_run"]
            for name in stages:
                ops_state.write(ops_state.ops_dir(state) / "job_research.json",
                                {**job, "stage": name, "stage_at": ops_state.now_s()})
                with _queue(cfg) as q:
                    q.pop(name, None)
                out["stages"][name] = run_stage(cfg, conf, wd, name, runner=runner, args=(args or {}).get(name))
                if out["stages"][name].get("status") == "leaked_processes":
                    break
            if after is not None:
                after(out)
        except BaseException as e:
            reason = alerts.scrub(f"{type(e).__name__}:{e}")
            ops_state.end_job(state, job, status="failed", exit_code=1, reason=reason)
            alerts.raise_alert(state, target=job["started_at"][:10], stage="research", reason=type(e).__name__,
                               detail=reason)
            raise
        failed = [n for n, r in out["stages"].items() if r.get("status") != "ok"]
        out.update(ok=not failed, failed=failed, finished_at=ops_state.now_s())
        # Inputs were copies; keep the run record, drop the bulky duplicates.
        shutil.rmtree(wd / "signals", ignore_errors=True)
        ops_state.write(wd / "run.json", out)
        ops_state.end_job(state, job, status="degraded" if failed else "ok", exit_code=1 if failed else 0,
                          reason=",".join(failed) or None)
        alerts.resolve(state, "research")
        return out


PORTFOLIO_STAGES = {"all": "portfolio", "topk_dropout": "portfolio_topk", "topk": "portfolio_topk",
                    "official": "portfolio_topk", "soft_topk": "portfolio_soft", "enhanced": "portfolio_enhanced",
                    "enhanced_indexing": "portfolio_enhanced", "riskdata": "riskdata", "weekly": "weekly_replay",
                    "weekly_replay": "weekly_replay"}
BENCH_STAGES = {"all": ["rolling_baseline", "ddgda"], "rolling": ["rolling_baseline"],
                "baseline": ["rolling_baseline"], "ddgda": ["ddgda"]}
TRAIN_STAGES = {"alpha158": "train", "158": "train", "alpha360": "alpha360", "360": "alpha360"}
COMMAND_STAGES = {"hyperparam": "hyperparam", "optuna": "hyperparam", "apply-hyperparam": "apply_hyperparam",
                  "apply_hyperparam": "apply_hyperparam", "label-ab": "label_ab", "label_ab": "label_ab",
                  "interpret": "interpret", "official-report": "official_report", "report": "official_report"}
ROUTED_COMMANDS = ("train", "train-alpha360", "alpha360", "portfolio", "dynamic-bench", "ddgda", "nested",
                   *COMMAND_STAGES)


def stages_for(cfg: dict[str, Any], argv: list[str]) -> list[str]:
    """Research stages behind a manual heavy command; unknown arguments are refused."""
    cmd, rest = argv[0], argv[1:]
    flags = [a for a in rest if a.startswith("-")]
    pos = [a for a in rest if not a.startswith("-")]
    allowed = ("--no-publish",) if cmd in ("train", "train-alpha360", "alpha360") else ()
    if cmd in ("train", "train-alpha360", "alpha360") and "--publish" in flags:
        from app.services.production.train_ensemble import DIRECT_PUBLISH_REFUSED

        raise ValueError(DIRECT_PUBLISH_REFUSED)
    if any(f not in allowed for f in flags) or len(pos) > 1:
        raise ValueError(f"unsupported arguments for {cmd}: {' '.join(rest)}")
    arg = pos[0].lower() if pos else None
    if cmd in COMMAND_STAGES:
        if arg is not None:
            raise ValueError(f"{cmd} takes no arguments")
        return [COMMAND_STAGES[cmd]]
    if cmd in ("train-alpha360", "alpha360"):
        if arg is not None:
            raise ValueError(f"{cmd} takes no arguments")
        return ["alpha360"]
    if cmd == "train":
        arg = arg or str((cfg.get("capabilities") or {}).get("dataset") or "Alpha158").lower()
        table: dict[str, Any] = TRAIN_STAGES
    elif cmd == "portfolio":
        arg, table = arg or "all", PORTFOLIO_STAGES
    elif cmd in ("dynamic-bench", "ddgda"):
        arg, table = arg or ("ddgda" if cmd == "ddgda" else "all"), BENCH_STAGES
    elif cmd == "nested":
        arg = arg or "auto"
        if arg == "auto":
            from app.services.production.nested_day import _hf_provider

            arg = "hf" if _hf_provider(cfg) is not None else "day"
        table = {"day": "nested", "hf": "nested_hf"}
    else:
        raise ValueError(f"{cmd} is not a research command")
    if arg not in table:
        raise ValueError(f"unknown {cmd} option: {arg}; expected one of {', '.join(table)}")
    hit = table[arg]
    return list(hit) if isinstance(hit, list) else [hit]


def drain(cfg: dict[str, Any], *, runner: Callable[..., dict[str, Any]] | None = None) -> dict[str, Any]:
    todo = [s for s in queued(cfg) if s in STAGES]
    if not todo:
        return {"ok": True, "skipped": True, "reason": "queue_empty"}
    return run(cfg, todo, runner=runner)


def launch_detached(cfg: dict[str, Any], argv: tuple[str, ...] = ("research", "drain")) -> dict[str, Any]:
    """Start research work in a new session that inherits none of the caller's locks."""
    if argv[-1:] == ("drain",) and not queued(cfg):
        return {"ok": True, "skipped": True, "reason": "queue_empty"}
    if ops_state.lock_held(lock_path(cfg)):
        return {"ok": False, "skipped": True, "status": "busy", "reason": "research_lane_busy"}
    from app.services.production.config import DEFAULT_CONFIG

    env = {k: v for k, v in os.environ.items() if k not in ("QLIB_JOB_RUN_ID", "QLIB_JOB_LANE", "TMPDIR",
                                                            "JOBLIB_TEMP_FOLDER")}
    env.update(PYTHONPATH=str(STUDIO / "backend"), QLIB_STUDIO_PIPELINE_CONFIG=str(DEFAULT_CONFIG))
    log = root(cfg) / "lane.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as f:
        p = subprocess.Popen([sys.executable, str(PIPE), *argv], cwd=str(STUDIO), env=env, stdout=f,
                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
                             close_fds=True)
    return {"ok": True, "status": "launched", "pid": p.pid}
