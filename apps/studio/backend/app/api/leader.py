from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.schemas.backtest import SummaryMetrics
from app.schemas.leader import (
    AdviceBlock,
    EtfItem,
    HotLeader,
    HotSector,
    IndexQuote,
    LeaderBoardResponse,
    LeaderCandidate,
    MarketStateBlock,
    RadarAxes,
    SentimentBlock,
)
from app.services.leader_service import get_leader_board
from app.services.settings_store import get_mlflow_tracking_uri

router = APIRouter(tags=["leader"])


@router.get("/decision/leaders", response_model=LeaderBoardResponse)
def decision_leaders(
    topk: int = Query(2, ge=1, le=10),
    refresh: bool = Query(False),
    db: Session = Depends(get_db),
):
    tracking_uri = get_mlflow_tracking_uri(db)
    result = get_leader_board(tracking_uri, topk=topk, refresh=refresh)
    sentiment = result.get("sentiment") or {}
    summary = result.get("summary") or {}
    advice = result.get("advice") or {}
    candidates = []
    for c in result.get("candidates") or []:
        radar = c.get("radar") or {}
        payload = {k: v for k, v in c.items() if k != "radar"}
        candidates.append(LeaderCandidate(**payload, radar=RadarAxes(**radar)))
    mkt = result.get("market_state") or {}
    return LeaderBoardResponse(
        asof=result.get("asof"),
        run_id=result.get("run_id"),
        universe=result.get("universe") or "A股 + ETF",
        strategy_note=result.get("strategy_note") or "",
        advice=AdviceBlock(**advice) if advice else AdviceBlock(),
        sentiment=SentimentBlock(**sentiment) if sentiment else SentimentBlock(),
        market_state=MarketStateBlock(**{k: mkt[k] for k in MarketStateBlock.model_fields if k in mkt})
        if mkt
        else MarketStateBlock(),
        constraint_banner=result.get("constraint_banner"),
        indices=[IndexQuote(**x) for x in result.get("indices") or []],
        candidates=candidates,
        hot_sectors=[HotSector(**x) for x in result.get("hot_sectors") or []],
        etfs=[EtfItem(**x) for x in result.get("etfs") or []],
        hot_leaders=[HotLeader(**x) for x in result.get("hot_leaders") or []],
        summary=SummaryMetrics(**summary) if summary else SummaryMetrics(),
        warnings=result.get("warnings") or [],
        release_id=result.get("release_id"),
        provenance=result.get("provenance") or {},
        cache=result.get("cache") or {},
    )
