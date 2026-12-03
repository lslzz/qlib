"""Decision Terminal API."""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.schemas.backtest import CurvePoint, SummaryMetrics
from app.schemas.decision import DecisionOverviewResponse, TopKItem
from app.services.decision_service import get_decision_overview
from app.services.settings_store import get_mlflow_tracking_uri

router = APIRouter(tags=["decision"])


@router.get("/decision/overview", response_model=DecisionOverviewResponse)
def decision_overview(
    topk: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    tracking_uri = get_mlflow_tracking_uri(db)
    result = get_decision_overview(tracking_uri, topk=topk)
    summary_raw = result.get("summary") or {}
    return DecisionOverviewResponse(
        run_id=result.get("run_id"),
        experiment_id=result.get("experiment_id"),
        experiment_name=result.get("experiment_name"),
        run_name=result.get("run_name"),
        status=result.get("status"),
        start_time=result.get("start_time"),
        end_time=result.get("end_time"),
        summary=SummaryMetrics(**summary_raw) if summary_raw else SummaryMetrics(),
        curves=[CurvePoint(**row) for row in result.get("curves") or []],
        topk=[TopKItem(**row) for row in result.get("topk") or []],
        topk_asof=result.get("topk_asof"),
        sources=result.get("sources") or [],
        warnings=result.get("warnings") or [],
    )
