"""REST API for live/shadow portfolio management, weekly TopkDropout rebalance & 14:45 check."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.schemas.portfolio import (
    CorporateActionRequest,
    ExecuteRebalanceRequest,
    NotifyWebhookRequest,
    PortfolioConfigUpdate,
    PositionUpsertRequest,
)
from app.services.industry_service import refresh_industry_map
from app.services.notify_service import send_rebalance_webhook
from app.services.rebalance_service import (
    LedgerConflict,
    cached_dashboard,
    config_to_dict,
    delete_position,
    execute_rebalance_orders,
    get_portfolio_dashboard,
    get_universe_rankings,
    list_decisions,
    reconcile_ledger,
    record_corporate_action,
    record_daily_nav_snapshot,
    update_portfolio_config,
    upsert_position,
)

router = APIRouter(prefix="/portfolio", tags=["portfolio"])


@router.get("/dashboard")
def portfolio_dashboard(
    live_check: bool = Query(default=False, description="Run 14:45 live limit-up/down quote verification"),
    refresh: bool = Query(default=False, description="Recompute and replace the cached view"),
    db: Session = Depends(get_db),
):
    return cached_dashboard(db, live_check=live_check, refresh=refresh)


@router.put("/config")
def portfolio_update_config(
    payload: PortfolioConfigUpdate,
    db: Session = Depends(get_db),
):
    try:
        cfg = update_portfolio_config(db, payload.model_dump(exclude_none=True))
    except LedgerConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"ok": True, "config": config_to_dict(cfg)}


@router.post("/positions")
def portfolio_upsert_position(
    payload: PositionUpsertRequest,
    db: Session = Depends(get_db),
):
    try:
        res = upsert_position(
            db,
            instrument=payload.instrument,
            shares=payload.shares,
            avg_cost=payload.avg_cost,
            name=payload.name,
            entry_date=payload.entry_date,
            notes=payload.notes,
        )
        return {"ok": True, "position": res}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/positions/{instrument}")
def portfolio_delete_position(
    instrument: str,
    db: Session = Depends(get_db),
):
    removed = delete_position(db, instrument)
    if not removed:
        raise HTTPException(status_code=404, detail=f"持仓不存在: {instrument}")
    return {"ok": True, "instrument": instrument}


@router.post("/execute")
def portfolio_execute(
    payload: ExecuteRebalanceRequest,
    db: Session = Depends(get_db),
):
    try:
        return execute_rebalance_orders(
            db,
            [o.model_dump() for o in payload.orders],
            trade_date=payload.trade_date,
            signal_asof=payload.signal_asof,
            source=payload.source,
            idempotency_key=payload.idempotency_key,
            release_id=payload.release_id,
            plan_id=payload.plan_id,
            scores_release_id=payload.scores_release_id,
            review_deadline=payload.review_deadline,
            account_version=payload.account_version,
        )
    except LedgerConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/industry/refresh")
def portfolio_refresh_industry():
    try:
        return refresh_industry_map()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"行业映射刷新失败: {exc}") from exc


@router.get("/rankings")
def portfolio_rankings(
    limit: int = Query(default=30, ge=5, le=100),
    db: Session = Depends(get_db),
):
    return get_universe_rankings(db, limit=limit)


@router.post("/snapshot")
def portfolio_record_snapshot(
    snap_date: str | None = Query(default=None),
    db: Session = Depends(get_db),
):
    try:
        res = record_daily_nav_snapshot(db, snap_date=snap_date)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LedgerConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not res.get("ok"):
        raise HTTPException(status_code=409, detail=str(res.get("message") or res.get("reason")))
    return res


@router.get("/decisions")
def portfolio_decisions(limit: int = Query(default=30, ge=1, le=200), day: str | None = Query(default=None),
                        db: Session = Depends(get_db)):
    return {"items": list_decisions(db, limit=limit, day=day)}


@router.get("/reconcile")
def portfolio_reconcile(db: Session = Depends(get_db)):
    return reconcile_ledger(db)


@router.post("/corporate-actions")
def portfolio_corporate_action(payload: CorporateActionRequest, db: Session = Depends(get_db)):
    try:
        return record_corporate_action(db, **payload.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LedgerConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/notify")
def portfolio_notify_webhook(
    payload: NotifyWebhookRequest,
    db: Session = Depends(get_db),
):
    dash = get_portfolio_dashboard(db, live_check=payload.live_check)
    try:
        return send_rebalance_webhook(
            dash,
            webhook_url=payload.webhook_url,
            dry_run=payload.dry_run,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Webhook 推送失败: {exc}") from exc
