"""Production pipeline API: status / daily / weekly / factor-gates / capabilities 1-9."""

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query

from app.schemas.production import ProductionRoles, ProductionRunResponse, ProductionStatusResponse
from app.services.production import (
    get_production_status,
    run_daily,
    run_factor_gates,
    run_weekly_report,
)
from app.services.production.config import load_pipeline_config

router = APIRouter(tags=["production"])


@router.get("/production/status", response_model=ProductionStatusResponse)
def production_status():
    raw = get_production_status()
    roles = raw.get("roles") or {}
    return ProductionStatusResponse(
        roles=ProductionRoles(**{k: roles.get(k, "") for k in ("qlib", "terminal", "user")}),
        label=raw.get("label") or {},
        online=raw.get("online") or {},
        signal_exists=bool(raw.get("signal_exists")),
        signal_meta=raw.get("signal_meta") or {},
        publication=raw.get("publication") or {},
        learning=raw.get("learning") or {},
        latest_eval=raw.get("latest_eval"),
        weekly_report=raw.get("weekly_report"),
        factor_gates=raw.get("factor_gates"),
        capabilities=raw.get("capabilities") or {},
        operations=raw.get("operations") or {},
        config_path=raw.get("config_path") or "",
    )


@router.post("/production/run/daily", response_model=ProductionRunResponse)
def production_run_daily(
    background: BackgroundTasks,
    async_mode: bool = Query(False, description="若 true 则后台跑，立即返回"),
):
    if async_mode:
        background.add_task(run_daily)
        return ProductionRunResponse(ok=True, result={"started": True, "mode": "background"})
    try:
        return ProductionRunResponse(ok=True, result=run_daily())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/production/run/evolve", response_model=ProductionRunResponse)
def production_run_evolve(
    background: BackgroundTasks,
    async_mode: bool = Query(True, description="默认后台（challenger 重训可能较久）"),
    skip_challenger: bool = Query(False),
    force_challenger: bool = Query(False),
    full_daily: bool = Query(False, description="true=含 online/eval 的完整日更进化"),
):
    from app.services.production.evolve import run_evolve_daily, run_evolve_steps

    def _job():
        if full_daily:
            return run_evolve_daily(
                skip_challenger=skip_challenger, force_challenger=force_challenger
            )
        return run_evolve_steps(skip_challenger=skip_challenger, force_challenger=force_challenger)

    if async_mode:
        background.add_task(_job)
        return ProductionRunResponse(
            ok=True,
            result={
                "started": True,
                "mode": "background",
                "skip_challenger": skip_challenger,
                "force_challenger": force_challenger,
                "full_daily": full_daily,
            },
        )
    try:
        return ProductionRunResponse(ok=True, result=_job())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/production/run/weekly", response_model=ProductionRunResponse)
def production_run_weekly():
    try:
        return ProductionRunResponse(ok=True, result=run_weekly_report())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/production/run/factor-gates", response_model=ProductionRunResponse)
def production_run_factor_gates():
    try:
        return ProductionRunResponse(ok=True, result=run_factor_gates(load_pipeline_config()))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


def _research(*argv: str) -> ProductionRunResponse:
    """Heavy work goes to the bounded research lane, never inside the API process."""
    from app.services.production import research

    res = research.launch_detached(load_pipeline_config(), argv)
    if not res.get("ok"):
        raise HTTPException(status_code=409, detail=res)
    return ProductionRunResponse(ok=True, result={"started": True, "mode": "research_lane", **res})


@router.get("/production/operations")
def production_operations():
    from app.services.production.pipeline_status import pipeline_status

    return pipeline_status(load_pipeline_config())


@router.get("/production/research-artifacts/{name:path}")
def production_research_artifact(name: str):
    from fastapi.responses import FileResponse

    from app.services.production.research_store import results

    base = results(load_pipeline_config(), "report_dir").resolve()
    path = (base / name).resolve()
    if base not in path.parents or not path.is_file() or path.suffix not in (".html", ".json", ".csv", ".png"):
        raise HTTPException(status_code=404, detail="artifact not found")
    return FileResponse(path)


@router.post("/production/run/capabilities", response_model=ProductionRunResponse)
def production_run_capabilities(async_mode: bool = Query(True, description="能力刷新固定在研究通道后台运行")):
    return _research("capabilities")


@router.post("/production/run/rolling-online", response_model=ProductionRunResponse)
def production_run_rolling_online(mode: str = Query("auto", pattern="^(auto|first|routine)$")):
    return _research("research-rolling", mode)


@router.post("/production/run/train", response_model=ProductionRunResponse)
def production_run_train(
    background: BackgroundTasks,
    dataset: str = Query("Alpha158"),
    async_mode: bool = Query(True),
    publish: bool = Query(False),
):
    from app.services.production.train_ensemble import train_and_publish

    cfg = load_pipeline_config()
    if not publish and dataset.lower() == "alpha360":
        return _research("research", "alpha360")

    def _job():
        return train_and_publish(cfg, dataset_kind=dataset, publish=publish)

    if async_mode:
        background.add_task(_job)
        return ProductionRunResponse(
            ok=True,
            result={"started": True, "dataset": dataset, "mode": "background", "publish": publish},
        )
    try:
        return ProductionRunResponse(ok=True, result=_job())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


_PORTFOLIO_STAGES = {"all": "portfolio", "topk_dropout": "portfolio_topk", "topk": "portfolio_topk",
                     "soft_topk": "portfolio_soft", "enhanced": "portfolio_enhanced",
                     "enhanced_indexing": "portfolio_enhanced", "riskdata": "riskdata", "weekly": "weekly_replay",
                     "weekly_replay": "weekly_replay"}


@router.post("/production/run/portfolio", response_model=ProductionRunResponse)
def production_run_portfolio(mode: str = Query("all")):
    stage = _PORTFOLIO_STAGES.get(mode)
    if stage is None:
        raise HTTPException(status_code=400, detail=f"unknown portfolio mode: {mode}")
    return _research("research", stage)


@router.post("/production/run/hyperparam", response_model=ProductionRunResponse)
def production_run_hyperparam(async_mode: bool = Query(True)):
    return _research("research", "hyperparam")


@router.post("/production/run/interpret", response_model=ProductionRunResponse)
def production_run_interpret(model_name: str | None = Query(None)):
    if model_name:
        raise HTTPException(status_code=400, detail="interpret runs for all models on the research lane")
    return _research("research", "interpret")


@router.post("/production/run/official-report", response_model=ProductionRunResponse)
def production_run_official_report():
    return _research("research", "official_report")


@router.post("/production/run/dynamic-bench", response_model=ProductionRunResponse)
def production_run_dynamic_bench(mode: str = Query("all"), async_mode: bool = Query(True)):
    stages = {"all": ("rolling_baseline", "ddgda"), "rolling": ("rolling_baseline",), "ddgda": ("ddgda",)}.get(mode)
    if stages is None:
        raise HTTPException(status_code=400, detail=f"unknown bench mode: {mode}")
    return _research("research", *stages)


@router.post("/production/run/nested", response_model=ProductionRunResponse)
def production_run_nested(mode: str = Query("day", pattern="^(auto|day|hf)$")):
    return _research("research", "nested_hf" if mode == "hf" else "nested")


@router.post("/production/run/rdagent-import", response_model=ProductionRunResponse)
def production_run_rdagent_import(
    seed_if_empty: bool = Query(True, description="无产出时写入 seed factors 再门控"),
):
    """Harvest RD-Agent factors → factor_candidates → factor_gate (no handler mutate)."""
    try:
        from app.services.production.rdagent_import import import_rdagent_factors

        return ProductionRunResponse(
            ok=True,
            result=import_rdagent_factors(load_pipeline_config(), seed_if_empty=seed_if_empty),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/production/run/factor-promote", response_model=ProductionRunResponse)
def production_run_factor_promote(
    names: str | None = Query(None, description="逗号分隔因子名；空则需 all_accepted=true"),
    all_accepted: bool = Query(False, description="晋升全部 passed 门控因子"),
    reviewer: str = Query("studio"),
):
    """Manual promote: accepted_factors → promoted_factors.yaml → Alpha158Promoted."""
    try:
        from app.services.production.factor_promote import promote_accepted_factors

        name_list = [x.strip() for x in (names or "").split(",") if x.strip()] or None
        result = promote_accepted_factors(
            load_pipeline_config(),
            names=name_list,
            all_accepted=all_accepted,
            reviewer=reviewer,
        )
        if not result.get("ok"):
            raise HTTPException(status_code=400, detail=result)
        return ProductionRunResponse(ok=True, result=result)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/production/candidates")
def production_candidates():
    from app.services.production.candidates import list_candidates

    return list_candidates(load_pipeline_config())
