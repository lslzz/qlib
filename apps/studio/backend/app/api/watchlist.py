from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.schemas.watchlist import (
    AccountContext,
    CacheInfo,
    CalibrationBlock,
    ConstraintBlock,
    EnsembleBlock,
    EventBlock,
    FocusBoardResponse,
    FocusItem,
    FocusSummary,
    LearningBlock,
    HorizonBlock,
    MarketStateBlock,
    MoneyFlowBlock,
    PackBlock,
    RelativeStrengthBlock,
    RetroBlock,
    RuleHealthBlock,
    StockSearchItem,
    StockSearchResponse,
    WatchlistAddRequest,
    WatchlistItem,
    WatchlistTagCount,
    WatchlistTagUpdate,
    WindowStat,
)
from app.services.focus_service import get_focus_board
from app.services.settings_store import get_mlflow_tracking_uri
from app.services.stock_search import search_stocks
from app.services import watchlist_store

router = APIRouter(tags=["watchlist"])


def _sub(model, raw: dict):
    if not raw:
        return model()
    fields = model.model_fields
    return model(**{k: raw[k] for k in fields if k in raw})


@router.get("/stocks/search", response_model=StockSearchResponse)
def stocks_search(
    q: str = Query(..., min_length=1, description="中文名 / 代码 / 拼音片段"),
    limit: int = Query(8, ge=1, le=20),
    tradeable_only: bool = Query(True, description="默认只返回可买主板"),
):
    try:
        items = search_stocks(q, limit=limit, tradeable_only=tradeable_only)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"搜股失败: {e}") from e
    return StockSearchResponse(
        query=q,
        items=[StockSearchItem(**x) for x in items],
    )


@router.get("/watchlist", response_model=list[WatchlistItem])
def get_watchlist(tag: str | None = Query(None)):
    return [WatchlistItem(**x) for x in watchlist_store.list_watchlist(tag)]


@router.post("/watchlist", response_model=WatchlistItem)
def add_watchlist(body: WatchlistAddRequest):
    try:
        row = watchlist_store.add_watchlist(body.code, body.name, body.tag)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return WatchlistItem(**row)


@router.delete("/watchlist/{code}")
def delete_watchlist(code: str):
    ok = watchlist_store.remove_watchlist(code)
    if not ok:
        raise HTTPException(status_code=404, detail="not in watchlist")
    return {"ok": True}


@router.patch("/watchlist/{code}/tag", response_model=WatchlistItem)
def patch_tag(code: str, body: WatchlistTagUpdate):
    row = watchlist_store.update_tag(code, body.tag)
    if not row:
        raise HTTPException(status_code=404, detail="not in watchlist")
    return WatchlistItem(**row)


@router.get("/watchlist/tags", response_model=list[WatchlistTagCount])
def get_tags():
    return [WatchlistTagCount(**x) for x in watchlist_store.list_tags()]


@router.get("/decision/focus", response_model=FocusBoardResponse)
def decision_focus(
    tag: str | None = Query(None),
    refresh: bool = Query(False),
    db: Session = Depends(get_db),
):
    tracking_uri = get_mlflow_tracking_uri(db)
    result = get_focus_board(tracking_uri, tag=tag, refresh=refresh, db=db)
    def _item(raw: dict) -> FocusItem:
        retro = raw.get("retrospective") or {}
        health = raw.get("rule_health") or {}
        retro_windows = [WindowStat(**w) for w in (retro.get("windows") or []) if isinstance(w, dict)]
        health_windows = [WindowStat(**w) for w in (health.get("windows") or []) if isinstance(w, dict)]
        skip = {
            "horizon",
            "ensemble",
            "pack",
            "relative_strength",
            "money_flow",
            "calibration",
            "events",
            "retrospective",
            "rule_health",
            "constraints",
            "composite_score",
            "leader_home_advice",
        }
        payload = {k: v for k, v in raw.items() if k not in skip and k in FocusItem.model_fields}
        return FocusItem(
            **payload,
            horizon=_sub(HorizonBlock, raw.get("horizon") or {}),
            ensemble=_sub(EnsembleBlock, raw.get("ensemble") or {}),
            pack=_sub(PackBlock, raw.get("pack") or {}),
            relative_strength=_sub(RelativeStrengthBlock, raw.get("relative_strength") or {}),
            money_flow=_sub(MoneyFlowBlock, raw.get("money_flow") or {}),
            calibration=_sub(CalibrationBlock, raw.get("calibration") or {}),
            events={k: _sub(EventBlock, v) for k, v in (raw.get("events") or {}).items() if isinstance(v, dict)},
            retrospective=RetroBlock(
                status=retro.get("status") or "missing",
                label=retro.get("label") or "",
                windows=retro_windows,
            ),
            rule_health=RuleHealthBlock(
                status=health.get("status") or "missing",
                label=health.get("label") or "",
                windows=health_windows,
            ),
            constraints=_sub(ConstraintBlock, raw.get("constraints") or {}),
        )

    leaders = [_item(x) for x in (result.get("leaders") or [])]
    watch_items = [_item(x) for x in (result.get("watchlist_items") or result.get("items") or [])]
    summary = result.get("summary") or {}
    return FocusBoardResponse(
        asof=result.get("asof"),
        run_id=result.get("run_id"),
        release_id=result.get("release_id"),
        provenance=result.get("provenance") or {},
        universe=result.get("universe") or "自选特别关注",
        note=result.get("note") or "",
        market_state=_sub(MarketStateBlock, result.get("market_state") or {}),
        constraint_banner=result.get("constraint_banner"),
        leaders=leaders,
        watchlist_items=watch_items,
        items=watch_items,
        summary=FocusSummary(**{k: summary[k] for k in FocusSummary.model_fields if k in summary})
        if summary
        else FocusSummary(),
        learning=_sub(LearningBlock, result.get("learning") or {}),
        warnings=result.get("warnings") or [],
        cached=bool(result.get("cached")),
        stale=bool(result.get("stale")),
        cache=CacheInfo(**(result.get("cache") or {})),
        account_context=AccountContext(**(result.get("account_context") or {})),
    )
