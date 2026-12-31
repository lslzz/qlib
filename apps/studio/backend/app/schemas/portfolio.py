"""Pydantic schemas for live/shadow portfolio execution & rebalance APIs."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class PortfolioConfigUpdate(BaseModel):
    preset: Optional[str] = Field(default=None, description="top5 | top10 | top15")
    topk: Optional[int] = Field(default=None, ge=1, le=50)
    n_drop: Optional[int] = Field(default=None, ge=1, le=50)
    max_per_l2: Optional[int] = Field(default=None, ge=1, le=10)
    total_capital: Optional[float] = Field(default=None, ge=10000.0, allow_inf_nan=False)
    cash_balance: Optional[float] = Field(default=None, ge=0.0, allow_inf_nan=False)
    use_market_regime: Optional[bool] = None
    use_inverse_vol: Optional[bool] = None
    rebalance_weekday: Optional[int] = Field(default=None, ge=0, le=6)


class PositionUpsertRequest(BaseModel):
    instrument: str = Field(..., min_length=6, max_length=16)
    shares: int = Field(..., ge=0)
    avg_cost: float = Field(..., gt=0.0)
    name: str = ""
    entry_date: str = ""
    notes: str = ""


class ExecuteOrderItem(BaseModel):
    instrument: str = Field(..., min_length=6, max_length=16)
    name: str = ""
    side: str = Field(..., pattern="^(BUY|SELL|buy|sell)$")
    shares: int = Field(..., gt=0)
    price: float = Field(..., gt=0.0, allow_inf_nan=False)
    reason: str = ""
    source: Optional[Literal["manual", "simulated"]] = None
    commission: Optional[float] = Field(default=None, ge=0.0, allow_inf_nan=False)
    filled_at: Optional[str] = Field(default=None, max_length=19)
    order_id: Optional[str] = Field(default=None, max_length=80)


class ExecuteRebalanceRequest(BaseModel):
    orders: list[ExecuteOrderItem] = Field(..., min_length=1, max_length=200)
    trade_date: Optional[str] = None
    signal_asof: Optional[str] = None
    source: Literal["manual", "simulated"] = "simulated"
    release_id: Optional[str] = Field(default=None, min_length=1, max_length=128)
    idempotency_key: Optional[str] = Field(default=None, min_length=8, max_length=128)
    plan_id: Optional[str] = Field(default=None, max_length=64)
    scores_release_id: Optional[str] = Field(default=None, max_length=128)
    review_deadline: Optional[str] = Field(default=None, max_length=32)
    account_version: Optional[str] = Field(default=None, max_length=64)


class CorporateActionRequest(BaseModel):
    instrument: str = Field(..., min_length=6, max_length=16)
    day: str = Field(..., max_length=10)
    cash: float = Field(default=0.0, allow_inf_nan=False)
    shares: int = 0
    note: str = Field(default="", max_length=128)


class NotifyWebhookRequest(BaseModel):
    webhook_url: Optional[str] = Field(default=None, description="Feishu / WeCom / DingTalk webhook URL")
    live_check: bool = Field(default=True, description="Run 14:45 live check before formatting briefing")
    dry_run: bool = Field(default=False, description="Preview formatted message without sending HTTP")
