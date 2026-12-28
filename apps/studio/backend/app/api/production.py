"""Production pipeline API: status / daily / weekly / factor-gates / capabilities 1-9."""

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query

from app.schemas.production import ProductionRoles, ProductionRunResponse, ProductionStatusResponse
from app.services.production import (
    get_production_status,
    run_capabilities_bundle,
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
        learning=raw.get("learning") or {},
        latest_eval=raw.get("latest_eval"),
        weekly_report=raw.get("weekly_report"),
        factor_gates=raw.get("factor_gates"),
        capabilities=raw.get("capabilities") or {},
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


@router.post("/production/run/capabilities", response_model=ProductionRunResponse)
def production_run_capabilities(
    background: BackgroundTasks,
    async_mode: bool = Query(True, description="默认后台跑（组合/解释/报告较重）"),
):
    if async_mode:
        background.add_task(run_capabilities_bundle)
        return ProductionRunResponse(ok=True, result={"started": True, "mode": "background"})
    try:
        return ProductionRunResponse(ok=True, result=run_capabilities_bundle())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/production/run/rolling-online", response_model=ProductionRunResponse)
def production_run_rolling_online(mode: str = Query("auto")):
    try:
        from app.services.production.rolling_online import run_rolling_online

        return ProductionRunResponse(ok=True, result=run_rolling_online(load_pipeline_config(), mode=mode))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/production/run/train", response_model=ProductionRunResponse)
def production_run_train(
    background: BackgroundTasks,
    dataset: str = Query("Alpha158"),
    async_mode: bool = Query(True),
    publish: bool = Query(False),
):
    from app.services.production.train_ensemble import train_and_publish

    cfg = load_pipeline_config()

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


@router.post("/production/run/portfolio", response_model=ProductionRunResponse)
def production_run_portfolio(mode: str = Query("all")):
    try:
        from app.services.production.portfolio_run import run_portfolio

        return ProductionRunResponse(ok=True, result=run_portfolio(load_pipeline_config(), mode=mode))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/production/run/hyperparam", response_model=ProductionRunResponse)
def production_run_hyperparam(
    background: BackgroundTasks,
    async_mode: bool = Query(True),
):
    from app.services.production.hyperparam import run_hyperparam

    if async_mode:
        background.add_task(run_hyperparam)
        return ProductionRunResponse(ok=True, result={"started": True, "mode": "background"})
    try:
        return ProductionRunResponse(ok=True, result=run_hyperparam())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/production/run/interpret", response_model=ProductionRunResponse)
def production_run_interpret(model_name: str | None = Query(None)):
    try:
        from app.services.production.interpret import run_interpret

        return ProductionRunResponse(
            ok=True, result=run_interpret(load_pipeline_config(), model_name=model_name)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/production/run/official-report", response_model=ProductionRunResponse)
def production_run_official_report():
    try:
        from app.services.production.official_report import run_official_report

        return ProductionRunResponse(ok=True, result=run_official_report())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/production/run/dynamic-bench", response_model=ProductionRunResponse)
def production_run_dynamic_bench(
    background: BackgroundTasks,
    mode: str = Query("all"),
    async_mode: bool = Query(True),
):
    from app.services.production.dynamic_bench import run_dynamic_bench

    cfg = load_pipeline_config()

    def _job():
        return run_dynamic_bench(cfg, mode=mode)

    if async_mode:
        background.add_task(_job)
        return ProductionRunResponse(ok=True, result={"started": True, "mode": "background", "bench_mode": mode})
    try:
        return ProductionRunResponse(ok=True, result=_job())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/production/run/nested", response_model=ProductionRunResponse)
def production_run_nested(mode: str = Query("auto")):
    try:
        from app.services.production.nested_day import run_nested

        return ProductionRunResponse(ok=True, result=run_nested(load_pipeline_config(), mode=mode))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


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
