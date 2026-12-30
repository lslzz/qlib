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


class EventBlock(BaseModel):
    """One prediction event with its own target window and probability."""

    event_id: str | None = None
    horizon: int | None = None
    window: str | None = None
    title: str | None = None
    outcome_field: str | None = None
    asof: str | None = None
    generated_at: str | None = None
    engine_version: str | None = None
    raw_p_up: float | None = None
    calibrated_p_up: float | None = None
    p_up: float | None = None
    p_not_up: float | None = None
    calibration_version: str | None = None
    n_samples: int = 0
    n_dates: int = 0
    data_quality: str | None = None
    direction: str = "unknown"
    direction_label: str = "缺证据"
    direction_probability: float | None = None
    headline: str = ""
    kind: str | None = None
    model_version: str | None = None
    percentile: float | None = None
    note: str = ""
    target_session: str | None = None
    calibration_status: str | None = None
    calibration_reason: str | None = None
    admitted_samples: int = 0
    admitted_dates: int = 0
    excluded: dict[str, int] = Field(default_factory=dict)
    training_cutoff: str | None = None
    sample_scope: str | None = None


class HorizonBlock(EventBlock):
    pass


class CalibrationBlock(EventBlock):
    pass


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


class CacheInfo(BaseModel):
    """``state`` is computed, fresh or stale; only fresh counts as a cache hit."""

    state: str = "computed"
    computed_at: str | None = None
    age_sec: float | None = None
    error: str | None = None
    stale_reason: str | None = None


class StrategyRank(BaseModel):
    status: str = "unknown"  # ranked | out_of_pool | no_signal | unknown
    pool: str = ""
    release_id: str | None = None
    asof: str | None = None
    rank: int | None = None
    percentile: float | None = None
    size: int = 0
    scores_release_id: str | None = None
    scores_status: str | None = None
    reference_only: bool = True
    published_at: str | None = None
    effective_from: str | None = None
    data_version: str | None = None
    data_quality: str | None = None
    model_version: str | None = None


class AccountIntent(BaseModel):
    status: str = "no_context"
    label: str = "无账户上下文"
    reason: str = ""
    action: str | None = None
    order_shares: int = 0
    held_shares: int = 0
    target_shares: int | None = None
    price: float | None = None
    executable: bool = False
    tag: str | None = None
    blocked: str | None = None
    blocked_note: str | None = None


class AccountContext(BaseModel):
    state: str = "no_context"
    release_id: str | None = None
    signal_asof: str | None = None
    checked_at: str | None = None
    schedule: dict | None = None
    cache: CacheInfo | None = None
    account_version: str | None = None
    plan_id: str | None = None
    scores_release_id: str | None = None
    review_deadline: str | None = None
    blocked: str | None = None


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
    price_source: str | None = None
    price_time: str | None = None
    model_score: float | None = None
    percentile: float | None = None
    qlib_bias: str = "missing"
    qlib_bias_label: str = "无模型分"
    stance: str = "HOLD"
    diagnosis: str = "诊断未知"
    strategy: StrategyRank = Field(default_factory=StrategyRank)
    account_intent: AccountIntent = Field(default_factory=AccountIntent)
    gate: str | None = None
    gate_detail: str | None = None
    horizon: HorizonBlock = Field(default_factory=HorizonBlock)
    ensemble: EnsembleBlock = Field(default_factory=EnsembleBlock)
    relative_strength: RelativeStrengthBlock = Field(default_factory=RelativeStrengthBlock)
    money_flow: MoneyFlowBlock = Field(default_factory=MoneyFlowBlock)
    calibration: CalibrationBlock = Field(default_factory=CalibrationBlock)
    events: dict[str, EventBlock] = Field(default_factory=dict)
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
    release_id: str | None = None
    provenance: dict = Field(default_factory=dict)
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
    cached: bool = False
    stale: bool = False
    cache: CacheInfo = Field(default_factory=CacheInfo)
    account_context: AccountContext = Field(default_factory=AccountContext)
