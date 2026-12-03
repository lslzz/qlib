"""Schemas for the Decision Terminal (TopK + latest-run summary)."""

from __future__ import annotations

from pydantic import BaseModel

from app.schemas.backtest import CurvePoint, SummaryMetrics


class TopKItem(BaseModel):
    rank: int
    instrument: str
    score: float
    datetime: str | None = None


class DecisionOverviewResponse(BaseModel):
    run_id: str | None = None
    experiment_id: str | None = None
    experiment_name: str | None = None
    run_name: str | None = None
    status: str | None = None
    start_time: str | None = None
    end_time: str | None = None
    summary: SummaryMetrics = SummaryMetrics()
    curves: list[CurvePoint] = []
    topk: list[TopKItem] = []
    topk_asof: str | None = None
    sources: list[str] = []
    warnings: list[str] = []
