from __future__ import annotations

from pydantic import BaseModel

from app.schemas.backtest import SummaryMetrics


class RadarAxes(BaseModel):
    趋势: float = 0
    量能: float = 0
    强度: float = 0
    动量: float = 0
    稳定性: float = 0


class LeaderCandidate(BaseModel):
    rank: int
    instrument: str
    name: str
    asset_type: str = "A股"
    composite_score: float
    model_score: float
    radar: RadarAxes
    close: float | None = None
    change: float | None = None
    ma5_bias: float | None = None
    ma20_bias: float | None = None
    ret_5d: float | None = None
    ret_10d: float | None = None
    ret_20d: float | None = None
    vol_ratio: float | None = None
    tags: list[str] = []
    advice: str = ""
    action: str = "看"
    action_hint: str = ""


class HotLeader(BaseModel):
    rank: int
    name: str
    instrument: str
    change: float | None = None
    ret_5d: float | None = None
    composite_score: float | None = None
    tag: str | None = None


class HotSector(BaseModel):
    rank: int
    name: str
    change: float | None = None
    net_inflow: float | None = None
    leader_name: str | None = None
    leader_change: float | None = None


class EtfItem(BaseModel):
    rank: int
    instrument: str
    name: str
    close: float | None = None
    change: float | None = None
    advice: str = ""
    asset_type: str = "ETF"


class IndexQuote(BaseModel):
    code: str
    name: str
    close: float
    change: float | None = None


class SentimentBlock(BaseModel):
    score: int = 50
    label: str = "中性"
    limit_up: int = 0
    limit_down: int = 0
    breadth: float = 0.5
    hot_burst: int = 0
    advance: int = 0
    decline: int = 0
    universe: int = 0
    consecutive_limit: int = 0


class AdviceBlock(BaseModel):
    stance: str = ""
    summary: str = ""
    rules: list[str] = []


class MarketStateBlock(BaseModel):
    regime: str = "unknown"
    label: str = "未知"
    score: float = 50.0
    trend_score: float | None = None
    breadth_score: float | None = None
    reason: str = ""
    as_of: str | None = None


class LeaderBoardResponse(BaseModel):
    asof: str | None = None
    run_id: str | None = None
    universe: str = "A股 + ETF"
    strategy_note: str
    advice: AdviceBlock = AdviceBlock()
    sentiment: SentimentBlock = SentimentBlock()
    market_state: MarketStateBlock = MarketStateBlock()
    constraint_banner: str | None = None
    indices: list[IndexQuote] = []
    candidates: list[LeaderCandidate] = []
    hot_sectors: list[HotSector] = []
    etfs: list[EtfItem] = []
    hot_leaders: list[HotLeader] = []
    summary: SummaryMetrics = SummaryMetrics()
    warnings: list[str] = []
    release_id: str | None = None
    provenance: dict = {}
    cache: dict = {}
