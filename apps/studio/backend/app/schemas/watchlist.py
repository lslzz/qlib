from pydantic import BaseModel, Field


class WatchlistItem(BaseModel):
    instrument: str
    name: str = ""
    tag: str = "特别关注"
    created_at: str | None = None
    updated_at: str | None = None


class WatchlistAddRequest(BaseModel):
    code: str = Field(..., description="600519 / SH600519 / 510300")
    name: str = ""
    tag: str = "特别关注"


class StockSearchItem(BaseModel):
    instrument: str
    code: str
    name: str = ""
    board: str = ""
    tradeable: bool = True


class StockSearchResponse(BaseModel):
    query: str
    items: list[StockSearchItem]


class WatchlistTagUpdate(BaseModel):
    tag: str


class WatchlistTagCount(BaseModel):
    tag: str
    count: int


class HorizonBlock(BaseModel):
    direction: str = "flat"
    direction_label: str = "震荡"
    direction_probability: float = 0.5
    headline: str = ""
    up_probability: float | None = None
    down_probability: float | None = None
    flat_probability: float | None = None
    calibration_method: str = "heuristic_v1+qlib"
    confidence: str = "low"
    note: str = ""


class EnsembleBlock(BaseModel):
    side: str | None = "flat"
    strength: str | None = "none"
    label: str | None = None
    is_strong: bool = False


class PackBlock(BaseModel):
    qlib_pred: str = "missing"
    quote: str = "missing"
    bars: str = "missing"
    money_flow: str = "missing"
    relative_strength: str = "missing"
    retrospective: str = "missing"


class RelativeStrengthBlock(BaseModel):
    excess_5d: float | None = None
    excess_20d: float | None = None
    vs_index: str = "—"
    label: str = ""


class MoneyFlowBlock(BaseModel):
    status: str | None = "missing"
    bias: str | None = "—"
    latest_main_net: float | None = None
    five_day_main_net: float | None = None
    label: str | None = None


class CalibrationBlock(BaseModel):
    up_probability: float | None = None
    down_probability: float | None = None
    flat_probability: float | None = None
    calibration_method: str | None = None
    calibration_samples: int | None = 0
    confidence: str | None = "low"
    note: str | None = None


class WindowStat(BaseModel):
    horizon: int | None = None
    n: int | None = None
    win_rate: float | None = None
    avg_return: float | None = None
    status: str | None = None


class RetroBlock(BaseModel):
    status: str = "missing"
    label: str = ""
    windows: list[WindowStat] = Field(default_factory=list)


class RuleHealthBlock(BaseModel):
    status: str = "missing"
    label: str = ""
    windows: list[WindowStat] = Field(default_factory=list)


class ConstraintBlock(BaseModel):
    restricted: bool = False
    level: str = "ok"
    flags: list[str] = Field(default_factory=list)
    banner: str | None = None
    detail: str | None = None


class MarketStateBlock(BaseModel):
    regime: str = "unknown"
    label: str = "未知"
    score: float = 50.0
    trend_score: float | None = None
    breadth_score: float | None = None
    reason: str = ""
    as_of: str | None = None


class FocusItem(BaseModel):
    instrument: str
    name: str
    tag: str = "特别关注"
    source: str = "watchlist"
    removable: bool = True
    is_today_leader: bool = False
    leader_rank: int | None = None
    asset_type: str = "A股"
    board: str = "主板"
    tradeable: bool = True
    close: float | None = None
    change: float | None = None
    model_score: float | None = None
    percentile: float | None = None
    qlib_bias: str = "missing"
    qlib_bias_label: str = "无模型分"
    stance: str = "HOLD"
    gate: str | None = None
    gate_detail: str | None = None
    horizon: HorizonBlock = Field(default_factory=HorizonBlock)
    ensemble: EnsembleBlock = Field(default_factory=EnsembleBlock)
    relative_strength: RelativeStrengthBlock = Field(default_factory=RelativeStrengthBlock)
    money_flow: MoneyFlowBlock = Field(default_factory=MoneyFlowBlock)
    calibration: CalibrationBlock = Field(default_factory=CalibrationBlock)
    retrospective: RetroBlock = Field(default_factory=RetroBlock)
    rule_health: RuleHealthBlock = Field(default_factory=RuleHealthBlock)
    constraints: ConstraintBlock = Field(default_factory=ConstraintBlock)
    ma5_bias: float | None = None
    ma20_bias: float | None = None
    ret_5d: float | None = None
    ret_20d: float | None = None
    vol_ratio: float | None = None
    pack: PackBlock = Field(default_factory=PackBlock)
    advice: str = ""


class FocusSummary(BaseModel):
    total: int = 0
    with_pred: int = 0
    buy: int = 0
    sell: int = 0
    hold: int = 0
    pool_size: int = 0
    leader_count: int = 0
    watchlist_count: int = 0


class LearningBlock(BaseModel):
    logged: int = 0
    filled: int = 0
    buy_n: int | None = None
    buy_hit_rate_5d: float | None = None
    buy_n_1d: int | None = None
    buy_hit_rate_1d: float | None = None
    buy_n_t1_t5: int | None = None
    buy_hit_rate_t1_t5: float | None = None
    sell_n: int | None = None
    sell_hit_rate_5d: float | None = None
    note: str = ""


class FocusBoardResponse(BaseModel):
    asof: str | None = None
    run_id: str | None = None
    universe: str = "自选特别关注"
    note: str = ""
    market_state: MarketStateBlock = Field(default_factory=MarketStateBlock)
    constraint_banner: str | None = None
    leaders: list[FocusItem] = Field(default_factory=list)
    watchlist_items: list[FocusItem] = Field(default_factory=list)
    items: list[FocusItem] = Field(default_factory=list)
    summary: FocusSummary = Field(default_factory=FocusSummary)
    learning: LearningBlock = Field(default_factory=LearningBlock)
    warnings: list[str] = Field(default_factory=list)
