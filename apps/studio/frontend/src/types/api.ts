export interface HealthResponse {
  status: string;
  version: string;
  timestamp: string;
}

export interface QlibStatusResponse {
  python_version: string;
  qlib_installed: boolean;
  qlib_version: string | null;
  mlflow_installed: boolean;
  mlflow_version: string | null;
  data_path: string;
  data_path_exists: boolean;
  calendar_exists: boolean;
  instruments_exists: boolean;
  features_exists: boolean;
  ready: boolean;
  warnings: string[];
}

export interface SettingsResponse {
  qlib_data_path: string;
  mlflow_tracking_uri: string;
  rdagent_working_dir: string;
  rdagent_output_dir: string;
  rdagent_env_file: string;
}

export interface RDagentSettingsUpdate {
  rdagent_working_dir?: string;
  rdagent_output_dir?: string;
  rdagent_env_file?: string;
}

export interface TemplateItem {
  name: string;
  path: string;
}

export interface TemplateListResponse {
  templates: TemplateItem[];
}

export interface TemplateContentResponse {
  name: string;
  content: string;
}

export interface WorkflowSaveRequest {
  name: string;
  content: string;
}

export interface WorkflowSaveResponse {
  name: string;
  path: string;
  message: string;
}

export interface SavedWorkflow {
  filename: string;
  name: string;
  description: string;
}

export interface QrunRequest {
  workflow_name: string;
  working_dir: string;
}

export interface QrunResponse {
  job_id: number;
  status: string;
}

export interface Job {
  id: number;
  type: string;
  scenario: string | null;
  status: string;
  workflow_path: string;
  working_dir: string;
  pid: number | null;
  started_at: string | null;
  finished_at: string | null;
  exit_code: number | null;
  log_path: string | null;
}

export interface JobLogResponse {
  job_id: number;
  logs: string;
}

// Phase 3: Experiment Center types

export interface ExperimentSummary {
  experiment_id: string;
  name: string;
  artifact_location: string;
  lifecycle_stage: string;
  run_count: number;
}

export interface ExperimentListResponse {
  experiments: ExperimentSummary[];
  warnings: string[];
}

export interface ExperimentDetailResponse {
  experiment_id: string;
  name: string;
  artifact_location: string;
  lifecycle_stage: string;
  run_count: number;
}

export interface RunSummary {
  run_id: string;
  status: string;
  start_time: string | null;
  end_time: string | null;
  duration_seconds: number | null;
  artifact_uri: string | null;
  metrics_count: number;
  params_count: number;
}

export interface RunListResponse {
  experiment_id: string;
  runs: RunSummary[];
}

export interface RunDetailResponse {
  run_id: string;
  experiment_id: string;
  status: string;
  start_time: string | null;
  end_time: string | null;
  artifact_uri: string | null;
  params: Record<string, string>;
  metrics: Record<string, number>;
  tags: Record<string, string>;
}

export interface RunParamsResponse {
  run_id: string;
  params: Record<string, string>;
}

export interface RunMetricsResponse {
  run_id: string;
  metrics: Record<string, number>;
}

export interface ArtifactItem {
  path: string;
  is_dir: boolean;
  file_size: number | null;
}

export interface ArtifactListResponse {
  run_id: string;
  path: string;
  artifacts: ArtifactItem[];
}

export interface MlflowStatusResponse {
  mlflow_tracking_uri: string;
  tracking_backend: "local" | "remote";
  resolved_mlruns_path: string;
  path_exists: boolean;
  experiment_count: number;
  run_count: number;
  warnings: string[];
}

// Phase 4: Backtest Analyzer types

export interface SummaryMetrics {
  annualized_return: number | null;
  information_ratio: number | null;
  max_drawdown: number | null;
  excess_return_without_cost_annualized_return: number | null;
  excess_return_without_cost_information_ratio: number | null;
  excess_return_without_cost_max_drawdown: number | null;
  excess_return_with_cost_annualized_return: number | null;
  excess_return_with_cost_information_ratio: number | null;
  excess_return_with_cost_max_drawdown: number | null;
}

export interface BacktestSummaryResponse {
  run_id: string;
  summary: SummaryMetrics;
  sources: string[];
  warnings: string[];
}

export interface CurvePoint {
  date: string;
  strategy_nav: number | null;
  benchmark_nav: number | null;
  excess_nav: number | null;
  drawdown: number | null;
  daily_return: number | null;
  benchmark_return: number | null;
  cost: number | null;
}

export interface CurveCoverage {
  start_date: string | null;
  end_date: string | null;
  trading_days: number;
  curve_points: number;
  artifact_source_report: string | null;
  artifact_source_risk: string | null;
}

export interface CurveDataResponse {
  run_id: string;
  curves: CurvePoint[];
  coverage: CurveCoverage | null;
  warnings: string[];
}

export interface TopKItem {
  rank: number;
  instrument: string;
  score: number;
  datetime: string | null;
}

export interface DecisionOverviewResponse {
  run_id: string | null;
  experiment_id: string | null;
  experiment_name: string | null;
  run_name: string | null;
  status: string | null;
  start_time: string | null;
  end_time: string | null;
  summary: SummaryMetrics;
  curves: CurvePoint[];
  topk: TopKItem[];
  topk_asof: string | null;
  sources: string[];
  warnings: string[];
}

export interface RadarAxes {
  趋势: number;
  量能: number;
  强度: number;
  动量: number;
  稳定性: number;
}

export interface LeaderCandidate {
  rank: number;
  instrument: string;
  name: string;
  asset_type: string;
  composite_score: number;
  model_score: number;
  radar: RadarAxes;
  close: number | null;
  change: number | null;
  ma5_bias: number | null;
  ma20_bias: number | null;
  ret_5d: number | null;
  ret_10d: number | null;
  ret_20d: number | null;
  vol_ratio: number | null;
  tags: string[];
  advice: string;
  action?: string;
  action_hint?: string;
}

export interface HotLeader {
  rank: number;
  name: string;
  instrument: string;
  change: number | null;
  ret_5d: number | null;
  composite_score: number | null;
  tag: string | null;
}

export interface HotSector {
  rank: number;
  name: string;
  change: number | null;
  net_inflow: number | null;
  leader_name: string | null;
  leader_change: number | null;
}

export interface EtfItem {
  rank: number;
  instrument: string;
  name: string;
  close: number | null;
  change: number | null;
  advice: string;
  asset_type: string;
}

export interface IndexQuote {
  code: string;
  name: string;
  close: number;
  change: number | null;
}

export interface SentimentBlock {
  score: number;
  label: string;
  limit_up: number;
  limit_down: number;
  breadth: number;
  hot_burst: number;
  advance: number;
  decline: number;
  universe: number;
  consecutive_limit?: number;
}

export interface AdviceBlock {
  stance: string;
  summary: string;
  rules: string[];
}

export interface LeaderBoardResponse {
  asof: string | null;
  run_id: string | null;
  universe: string;
  strategy_note: string;
  advice: AdviceBlock;
  sentiment: SentimentBlock;
  market_state?: MarketStateBlock;
  constraint_banner?: string | null;
  indices: IndexQuote[];
  candidates: LeaderCandidate[];
  hot_sectors: HotSector[];
  etfs: EtfItem[];
  hot_leaders: HotLeader[];
  summary: SummaryMetrics;
  warnings: string[];
  release_id?: string | null;
  provenance?: SignalProvenance;
  cache?: CacheInfo;
}

export interface WatchlistItem {
  instrument: string;
  name: string;
  tag: string;
  created_at?: string | null;
  updated_at?: string | null;
}

export interface EventBlock {
  event_id: string | null;
  horizon: number | null;
  window: string | null;
  title: string | null;
  outcome_field: string | null;
  asof: string | null;
  generated_at: string | null;
  engine_version: string | null;
  raw_p_up: number | null;
  calibrated_p_up: number | null;
  p_up: number | null;
  p_not_up: number | null;
  calibration_version: string | null;
  n_samples: number;
  n_dates: number;
  data_quality: string | null;
  direction: string;
  direction_label: string;
  direction_probability: number | null;
  headline: string;
  kind: string | null;
  model_version: string | null;
  percentile: number | null;
  note: string;
  target_session?: string | null;
  calibration_status?: string | null;
  calibration_reason?: string | null;
  admitted_samples?: number;
  admitted_dates?: number;
  excluded?: Record<string, number>;
  training_cutoff?: string | null;
  sample_scope?: string | null;
}

export type HorizonBlock = EventBlock;

export interface CacheInfo {
  state: "computed" | "fresh" | "stale" | "live";
  computed_at: string | null;
  age_sec: number | null;
  error: string | null;
  stale_reason?: string | null;
}

export interface SignalProvenance {
  scores_release_id?: string | null;
  scores_status?: string | null;
  reference_only?: boolean;
  published_at?: string | null;
  effective_from?: string | null;
  data_version?: string | null;
  data_quality?: string | null;
  model_version?: string | null;
}

export interface StrategyRank extends SignalProvenance {
  status: "ranked" | "out_of_pool" | "no_signal" | "unknown";
  pool: string;
  release_id: string | null;
  asof: string | null;
  rank: number | null;
  percentile: number | null;
  size: number;
}

export interface AccountIntent {
  status: "no_context" | "unavailable" | "order" | "hold" | "skipped" | "untradable" | "no_change" | "out_of_pool" | "no_signal";
  label: string;
  reason: string;
  action: "ENTER" | "ADD" | "TRIM" | "EXIT" | null;
  order_shares: number;
  held_shares: number;
  target_shares: number | null;
  price: number | null;
  executable: boolean;
  tag: string | null;
  blocked?: string | null;
  blocked_note?: string | null;
}

export interface AccountContext {
  state: "ok" | "no_context" | "unavailable";
  release_id: string | null;
  signal_asof: string | null;
  checked_at: string | null;
  schedule: RebalanceSchedule | null;
  cache: CacheInfo | null;
  account_version?: string | null;
  plan_id?: string | null;
  scores_release_id?: string | null;
  review_deadline?: string | null;
  blocked?: string | null;
}

export interface MarketStateBlock {
  regime: string;
  label: string;
  score: number;
  trend_score?: number | null;
  breadth_score?: number | null;
  reason: string;
  as_of?: string | null;
}

export interface FocusItem {
  instrument: string;
  name: string;
  tag: string;
  source?: string;
  removable?: boolean;
  is_today_leader?: boolean;
  leader_rank?: number | null;
  asset_type: string;
  board?: string;
  tradeable?: boolean;
  close: number | null;
  change: number | null;
  price_source: string | null;
  price_time: string | null;
  model_score: number | null;
  percentile: number | null;
  qlib_bias: string;
  qlib_bias_label: string;
  stance: string;
  diagnosis: string;
  strategy: StrategyRank;
  account_intent: AccountIntent;
  gate: string | null;
  gate_detail: string | null;
  horizon: HorizonBlock;
  ensemble: {
    side: string | null;
    strength: string | null;
    label: string | null;
    is_strong: boolean;
  };
  relative_strength?: {
    excess_5d: number | null;
    excess_20d: number | null;
    vs_index: string;
    label: string;
  };
  money_flow?: {
    status?: string | null;
    bias?: string | null;
    latest_main_net?: number | null;
    five_day_main_net?: number | null;
    label?: string | null;
  };
  calibration?: EventBlock;
  events: Partial<Record<"up_1d" | "up_5d" | "ret5_rank", EventBlock>>;
  retrospective?: {
    status: string;
    label: string;
  };
  rule_health?: {
    status: string;
    label: string;
  };
  constraints?: {
    restricted: boolean;
    level: string;
    flags: string[];
    banner?: string | null;
  };
  ma5_bias: number | null;
  ma20_bias: number | null;
  ret_5d: number | null;
  ret_20d: number | null;
  vol_ratio: number | null;
  pack: {
    qlib_pred: string;
    quote: string;
    bars: string;
    money_flow?: string;
    relative_strength?: string;
    retrospective?: string;
  };
  advice: string;
}

export interface FocusBoardResponse {
  asof: string | null;
  run_id: string | null;
  release_id: string | null;
  provenance?: SignalProvenance;
  cached: boolean;
  stale: boolean;
  cache: CacheInfo;
  account_context: AccountContext;
  universe: string;
  note: string;
  market_state?: MarketStateBlock;
  constraint_banner?: string | null;
  leaders?: FocusItem[];
  watchlist_items?: FocusItem[];
  items: FocusItem[];
  summary: {
    total: number;
    with_pred: number;
    buy: number;
    sell: number;
    hold: number;
    pool_size: number;
    leader_count?: number;
    watchlist_count?: number;
  };
  warnings: string[];
}

export interface StockSearchItem {
  instrument: string;
  code: string;
  name: string;
  board: string;
  tradeable: boolean;
}

export interface StockSearchResponse {
  query: string;
  items: StockSearchItem[];
}

export interface RiskRow {
  group: string;
  metric: string;
  value: number | null;
}

export interface RiskTableResponse {
  run_id: string;
  risk_table: RiskRow[];
  warnings: string[];
}

export interface IndicatorPreviewResponse {
  run_id: string;
  columns: string[];
  index_start: string | null;
  index_end: string | null;
  rows: Record<string, unknown>[];
  warnings: string[];
}

export interface CompareRunEntry {
  run_id: string;
  annualized_return: number | null;
  information_ratio: number | null;
  max_drawdown: number | null;
}

export interface BacktestCompareResponse {
  runs: CompareRunEntry[];
  warnings: string[];
}

// Phase 5: RD-Agent types

export interface RDagentStatusResponse {
  python_version: string;
  rdagent_installed: boolean;
  rdagent_version: string | null;
  docker_installed: boolean;
  docker_version: string | null;
  docker_available: boolean;
  env_file_exists: boolean;
  llm_config_detected: boolean;
  working_dir: string;
  output_dir: string;
  output_dir_exists: boolean;
  ready: boolean;
  warnings: string[];
}

export interface RDagentStartRequest {
  scenario: string;
  working_dir?: string;
  extra_args?: string[];
  env_vars?: Record<string, string>;
}

export interface RDagentStartResponse {
  job_id: number;
  status: string;
}

export interface RDagentHealthCheckResponse {
  success: boolean;
  return_code: number;
  stdout: string;
  stderr: string;
  warnings: string[];
}

export interface RiskBlock {
  annualized_return?: number;
  information_ratio?: number;
  max_drawdown?: number;
}

export interface PortfolioAnalysis {
  excess_return_with_cost?: { risk?: RiskBlock };
  excess_return_without_cost?: { risk?: RiskBlock };
}

export interface SoftTopkHolding {
  instrument: string;
  name?: string;
  weight?: number | null;
}

export interface SoftTopkCapability {
  ok?: boolean;
  strategy?: string;
  topk?: number;
  start?: string;
  end?: string;
  analysis?: PortfolioAnalysis;
  holdings?: { asof?: string | null; holdings?: SoftTopkHolding[] };
  finished_at?: string;
}

export interface EnhancedIndexingCapability {
  ok?: boolean;
  status?: string;
  blocked_reason?: string;
  analysis?: PortfolioAnalysis;
  finished_at?: string;
}

export interface ProductionCapabilities {
  dataset?: string;
  alpha360?: { ok?: boolean; path?: string };
  rolling_online?: Record<string, unknown> | null;
  soft_topk?: SoftTopkCapability | null;
  portfolio?: {
    enhanced_indexing?: EnhancedIndexingCapability;
    soft_topk?: SoftTopkCapability;
    finished_at?: string;
    status?: string;
    failed?: string[];
    components?: Record<string, { status: string; reason?: string | null }>;
  } | null;
  evolution?: { enabled?: boolean; candidates?: CandidateStatus } | null;
  hyperparam?: {
    ok?: boolean;
    best_value?: number;
    best_params?: Record<string, number>;
    n_trials?: number;
    finished_at?: string;
    applied?: { ok?: boolean; applied_at?: string; kwargs?: Record<string, number> };
  } | null;
  signal_challengers?: {
    decision?: string;
    winner?: string;
    finished_at?: string;
  } | null;
  label_ab?: {
    decision?: string;
    finished_at?: string;
  } | null;
  interpret?: {
    ok?: boolean;
    models?: Record<string, { ok?: boolean; top30?: [string, number][] }>;
  } | null;
  official_report?: {
    ok?: boolean;
    primary_report_url?: string;
    public_graphs?: Record<string, string[]>;
    finished_at?: string;
  } | null;
  dynamic_bench?: {
    rolling_baseline?: { ok?: boolean; finished_at?: string } | null;
    ddgda?: { ok?: boolean; finished_at?: string; mode?: string } | null;
    finished_at?: string;
  } | null;
  nested?: SoftTopkCapability & { mode?: string; hf_available?: boolean } | null;
  train?: {
    dataset?: string;
    trained_models?: string[];
    skipped_models?: string[];
    published_at?: string;
  } | null;
  snapshot_1_9?: Record<string, unknown> | null;
}

export interface CandidateStatus {
  error?: string;
  terms?: {
    ready: boolean;
    missing: string[];
    errors: string[];
    spec: Record<string, { unit: string; direction: string; source: string }>;
    rules: { rules: Record<string, { expression: string; kind: string | null; source: string }> };
  };
  active?: {
    candidate_id: string;
    status: string;
    reason?: string;
    forward_days?: number;
    mature_forward_days?: number;
    required_forward_days?: number;
    elapsed_weeks?: number;
    required_weeks?: number;
    next_maturity?: string | null;
    earliest_maturity?: string;
    missing_dates?: string[];
    remaining?: string[];
    next_step?: string;
    legacy_hold?: { action: string; terms?: string[] };
  } | null;
  recent?: { candidate_id: string; status: string; reason?: string; source?: string }[];
}

export interface ProductionStatus {
  roles?: { qlib?: string; terminal?: string; user?: string };
  signal_exists?: boolean;
  signal_meta?: Record<string, unknown>;
  learning?: Record<string, unknown>;
  latest_eval?: {
    ic_main_board?: { ic_mean?: number; icir?: number; rank_ic_mean?: number };
    topk_main_board?: { hit_rate?: number; topk?: number };
    evaluated_at?: string;
  } | null;
  weekly_report?: Record<string, unknown> | null;
  factor_gates?: Record<string, unknown> | null;
  capabilities?: ProductionCapabilities;
  operations?: PipelineOperations;
  config_path?: string;
}

export interface PipelineJob {
  run_id?: string;
  task?: string;
  lane?: string;
  status?: string;
  started_at?: string;
  finished_at?: string | null;
  stage?: string | null;
  stage_at?: string | null;
  exit_code?: number | null;
  reason?: string | null;
  target?: string;
  release_id?: string;
  failed_stages?: string[];
  elapsed_sec?: number | null;
}

export interface PipelineLane {
  held: boolean;
  state: "idle" | "running" | "unknown";
  holder?: string;
  job: PipelineJob | null;
  last: PipelineJob | null;
}

export interface PipelineStage {
  stage: string;
  run_id?: string;
  status?: string;
  ok?: boolean;
  started_at?: string;
  finished_at?: string | null;
  exit_code?: number | null;
  timed_out?: boolean;
  memory_limit?: number | null;
  memory_peak?: number | null;
  cgroup_events?: Record<string, number> | null;
  daemon_reason?: string | null;
  reason?: string | null;
  elapsed_sec?: number | null;
  components?: Record<string, { status: string; reason?: string | null }>;
}

export interface PromotionTermsView {
  protocol?: string;
  digest?: string;
  ready?: boolean;
  missing: { key: string; unit?: string }[];
  errors: string[];
  values: Record<string, { value?: number | null; unit?: string; direction?: string }>;
  rules: Record<string, { expression?: string; kind?: string | null; source?: string }>;
}

export interface PipelineOperations {
  generated_at: string;
  core: PipelineLane;
  research: PipelineLane;
  research_queue: Record<string, { reason?: string; queued_at?: string }>;
  scopes: { name: string; memory_current: number | null; memory_peak: number | null; memory_max: number | null }[];
  data: { status?: string; calendar_end?: string; tag?: string; reason?: string; updated_at?: string } | null;
  publication: {
    ok?: boolean;
    release_id?: string | null;
    asof?: string;
    published_at?: string;
    effective_from?: string;
    data_version?: string;
    model_version?: string;
    reason?: string;
  } | null;
  daily: {
    state: "unknown" | "ok" | "degraded" | "superseded" | "failed" | "previous_batch";
    job_run_id?: string | null;
    target?: string;
    release_id?: string | null;
    started_at?: string | null;
    finished_at?: string | null;
    failures?: { stage: string; reason: string; detail?: string }[];
  };
  stages: PipelineStage[];
  last_failure: {
    stage: string;
    reason: string;
    status: string;
    at: string | null;
    run_id: string | null;
    exit_code: number | null;
    cgroup_events: Record<string, number> | null;
    daemon_reason: string | null;
    memory_peak: number | null;
  } | null;
  freshness: {
    status?: string;
    checked_at?: string;
    stale?: boolean;
    problems: { name: string; severity?: string; detail?: string }[];
  } | null;
  prewarm: {
    ok?: boolean;
    release_id?: string | null;
    finished_at?: string;
    expired?: boolean;
    mixed_versions?: boolean;
    current?: boolean;
    business_unchanged?: boolean;
    failures?: string[];
    pages?: { page: string; ok: boolean; reason?: string; seconds?: number; release_id?: string | null; scores_release_id?: string | null; asof?: string | null }[];
  } | null;
  outlook?: {
    job: string;
    daily_state?: string;
    ready?: boolean;
    usage?: IdentityUsage;
    release: { readable: boolean; release_id?: string | null; asof?: string | null; published_at?: string | null; from_this_job: boolean };
    version: string;
  };
  chain?: {
    error?: string;
    identity?: {
      version: string; batch: string; verified: boolean; checked_at: string; target_day?: string | null; artifact_at?: string | null;
      ready?: boolean; level?: string; usage?: IdentityUsage; notes?: string[];
      dimensions?: Record<string, IdentityDimension>;
    };
    data_version_seen_at?: string | null;
    expected?: string | null;
    data_asof?: string | null;
    data_version?: string | null;
    signal_asof?: string | null;
    signal_data_version?: string | null;
    release_id?: string | null;
    lag_sessions?: number | null;
    receipt?: { release_id?: string; job_run_id?: string | null; published_at?: string } | null;
    late?: { job_run_id?: string; release_id?: string | null; publication?: string; at?: string } | null;
    issues?: string[];
  };
  champion?: {
    state: string;
    error?: string;
    asof?: string | null;
    scores_release_id?: string | null;
    bundle?: string;
    model_version?: string | null;
    weights?: Record<string, number> | null;
    fitted_state?: string | null;
  };
  candidate?: {
    state: string;
    error?: string;
    configured?: PromotionTermsView | null;
    recent?: { candidate_id: string; status?: string; reason?: string | null }[];
    active?: {
      candidate_id: string;
      status: string;
      reason?: string;
      frozen_at?: string;
      frozen_terms?: PromotionTermsView | null;
      forward_days?: number;
      mature_forward_days?: number;
      valid_days?: number | null;
      required_forward_days?: number | null;
      elapsed_weeks?: number;
      complete_weeks?: number | null;
      required_weeks?: number | null;
      earliest_maturity?: string | null;
      next_maturity?: string | null;
      deadline?: string | null;
      missing_dates?: string[];
      retries?: number;
      next_step?: string;
      remaining?: string[] | null;
      legacy_hold?: boolean;
    } | null;
  };
  intraday?: {
    state: string;
    error?: string;
    complete_days?: number;
    latest_day?: string | null;
    incomplete_days?: string[];
    last_attempt?: { session?: string; stage?: string; status?: string; reason?: string | null } | null;
  };
  weekly?: {
    state: string;
    error?: string;
    schedule?: string;
    expected_protocol?: string;
    portfolio?: Record<string, { status: string; reason?: string | null }>;
    report?: {
      protocol?: string | null;
      run_id?: string | null;
      release_id?: string | null;
      data_version?: string | null;
      scope_id?: string | null;
      pool?: string | null;
      evidence_mode?: string | null;
      execution?: string | null;
      start?: string | null;
      end?: string | null;
      n_rebalances?: number | null;
      n_weeks?: number | null;
      forward_dates?: number | null;
      replay_dates?: number | null;
      blocked_reason?: string | null;
    } | null;
  };
  snapshot?: {
    state: string;
    error?: string;
    snapshot_id?: string | null;
    release_id?: string | null;
    asof?: string | null;
    created_at?: string | null;
    missing_optional?: string[];
    omitted_optional?: Record<string, string>;
  };
  alerts: { stage: string; reason: string; target?: string; delivery?: string; first_seen?: string; count?: number; detail?: string }[];
}

// Live/Shadow Quant Portfolio & Weekly TopkDropout Rebalance Types

export interface PortfolioConfig {
  account_key: string;
  preset: string;
  topk: number;
  n_drop: number;
  max_per_l2: number;
  total_capital: number;
  cash_balance: number;
  use_market_regime: boolean;
  use_inverse_vol: boolean;
  rebalance_weekday: number;
  updated_at?: string | null;
  initialized: boolean;
}

export interface StrategyPresetRef {
  ann: number;
  mdd: number;
  calmar: number | null;
  fees: number | null;
  net_return: number | null;
  n_filled: number | null;
  target_exposure?: number | null;
  actual_exposure?: number | null;
  n_weeks?: number | null;
}

export interface StrategyEvidence {
  report_id: string;
  kind: "forward_ledger" | "mixed_forward_and_replay" | "research_replay" | null;
  release_id: string | null;
  window: [string | null, string | null];
  n_rebalances: number | null;
  execution_model: string | null;
  forward_dates: number | null;
  replay_dates: number | null;
  use_inverse_vol: boolean | null;
  run_id?: string;
  initial_cash?: number | null;
  fixed_target?: number | null;
  limitations?: string[];
  validated?: boolean;
}

export interface PriceProvenance {
  executable?: boolean;
  price_source?: string | null;
  price_time?: string | null;
  price_note?: string | null;
  valuation_use?: "close" | "intraday" | null;
  price_code?: string | null;
  est_fee?: number;
}

export interface StrategyPreset {
  id: string;
  label: string;
  tagline: string;
  topk: number;
  n_drop: number;
  max_per_l2: number;
  rebalance_weekday: number;
  backtest_ref: {
    regime_on: StrategyPresetRef;
    full_invest: StrategyPresetRef;
  } | null;
  evidence: StrategyEvidence | null;
  evidence_missing?: string | null;
}

export interface PortfolioRegime {
  regime: string;
  regime_label: string;
  target_exposure: number;
  hs300_close: number | null;
  hs300_ma20: number | null;
  hs300_ma60: number | null;
  breadth_above_ma20: number | null;
  reason: string;
}

export interface RebalanceSellOrder extends PriceProvenance {
  action: "EXIT" | "TRIM";
  instrument: string;
  name: string;
  l1: string;
  l2: string;
  current_shares: number;
  order_shares: number;
  target_shares: number;
  price: number;
  change: number | null;
  est_amount: number;
  avg_cost: number;
  pnl_pct: number | null;
  held_days: number;
  rank: number | null;
  percentile: number | null;
  limit_status: string;
  reason: string;
}

export interface FundamentalRiskInfo {
  level: "GREEN" | "YELLOW" | "RED" | "UNKNOWN";
  label: string;
  report_name: string;
  notice_date: string;
  roe: number | null;
  net_profit_yi: number | null;
  profit_yoy: number | null;
  deduct_yoy: number | null;
  debt_ratio: number | null;
  pledge_ratio: number | null;
  flags: string[];
  summary: string;
}

export interface EventRiskItem {
  severity: "RED" | "YELLOW";
  category: string;
  category_label: string;
  date: string;
  title: string;
  source: string;
  url: string;
}

export interface EventRiskInfo {
  level: "GREEN" | "YELLOW" | "RED" | "UNKNOWN";
  label: string;
  flags: string[];
  events: EventRiskItem[];
  checked_count: number;
  summary: string;
}

export interface RebalanceBuyOrder extends PriceProvenance {
  action: "ENTER" | "ADD";
  instrument: string;
  name: string;
  l1: string;
  l2: string;
  l2_slot: string;
  current_shares: number;
  order_shares: number;
  target_shares: number;
  price: number;
  change: number | null;
  target_weight: number;
  est_amount: number;
  rank: number | null;
  percentile: number | null;
  vol_20d: number | null;
  limit_status: string;
  risk_note: string;
  reason: string;
  fundamental?: FundamentalRiskInfo;
  event_risk?: EventRiskInfo;
}

export interface RebalanceHoldItem extends PriceProvenance {
  exit_blocked?: boolean;
  sellable_shares?: number;
  instrument: string;
  name: string;
  l1: string;
  l2: string;
  shares: number;
  avg_cost: number;
  price: number;
  change: number | null;
  market_value: number;
  pnl_amount: number;
  pnl_pct: number | null;
  entry_date: string;
  held_days: number;
  rank: number | null;
  percentile: number | null;
  current_weight: number;
  target_weight: number;
  limit_status: string;
  note: string;
  fundamental?: FundamentalRiskInfo;
  event_risk?: EventRiskInfo;
}

export interface SkippedCandidate {
  instrument: string;
  name: string;
  rank: number;
  l2: string;
  reason: string;
  tag: string;
}

export interface IndustryBreakdownItem {
  l1: string;
  l2: string;
  count: number;
  max_allowed: number;
  weight: number;
  stocks: string[];
}

export interface PortfolioTradeRecord {
  id: number;
  trade_date: string;
  instrument: string;
  name: string;
  side: "BUY" | "SELL";
  shares: number;
  price: number;
  amount: number;
  commission: number;
  reason: string;
  signal_asof: string;
  source: "manual" | "simulated" | "legacy_unknown";
  price_source: string | null;
  price_time: string | null;
  filled_at: string | null;
  fee_source: string | null;
  dedupe_key: string | null;
  release_id: string | null;
}

export interface RebalanceSchedule {
  today: string;
  today_weekday: string;
  rebalance_weekday: number;
  rebalance_weekday_label: string;
  is_rebalance_day: boolean;
  days_until_rebalance: number;
  window_hint: string;
}

export interface ExecuteResult {
  ok: boolean;
  duplicate: boolean;
  dedupe_key: string | null;
  executed_count: number;
  executed: PortfolioTradeRecord[];
  skipped: { instrument: string; side: string; reason: string }[];
  clipped?: { instrument: string; side: string; requested: number; filled: number }[];
  cash_balance: number;
  total_equity: number | null;
  position_count: number;
}

export interface AccountNavPoint {
  date: string;
  total_equity: number;
  nav: number;
  position_count: number;
}

export interface ShadowCurvePoint {
  date: string;
  strategy_nav: number;
  benchmark_nav: number;
  excess_nav: number;
}

export interface PlanBinding {
  plan_id: string | null;
  blocked?: string | null;
  release_id?: string | null;
  scores_release_id?: string | null;
  signal_asof?: string | null;
  review_deadline?: string | null;
  account_version?: string | null;
  live_checked?: boolean;
}

export interface PortfolioDashboardResponse {
  release_id: string | null;
  account_version?: string | null;
  cache: CacheInfo;
  config: PortfolioConfig;
  presets: StrategyPreset[];
  industry_meta: { source?: string; updated_at?: string | null; count?: number };
  regime: PortfolioRegime;
  plan: {
    release_id: string | null;
    signal_asof: string | null;
    live_checked: boolean;
    checked_at: string;
    schedule: RebalanceSchedule;
    provenance?: SignalProvenance;
    universe?: { size: number; pool: string | null; label?: string; scope_id?: string; membership?: string };
    market_phase?: string;
    binding?: PlanBinding;
    summary: {
      total_equity: number;
      cash_balance: number;
      market_value: number;
      current_exposure: number;
      target_exposure: number;
      invest_budget: number;
      est_sell_proceeds: number;
      est_buy_cost: number;
      est_fees: number;
      post_cash_balance: number;
      valuation: "live" | "close" | "reference";
      reference_priced: string[];
      preview: boolean;
      position_count: number;
      target_count: number;
    };
    sells: RebalanceSellOrder[];
    buys: RebalanceBuyOrder[];
    holds: RebalanceHoldItem[];
    skipped_candidates: SkippedCandidate[];
    industry_breakdown: IndustryBreakdownItem[];
  };
  trades: PortfolioTradeRecord[];
  account_nav: AccountNavPoint[];
  shadow: {
    available: boolean;
    curves: ShadowCurvePoint[];
    summary: Record<string, unknown>;
    disclosure?: {
      kind: string;
      release_id: string | null;
      forward_dates: number | null;
      replay_dates: number | null;
      n_days: number;
      gross_return: number;
      net_return: number;
      cost_rate_sum: number;
      deal_price: string | null;
      finished_at: string | null;
    };
  };
}

export interface UniverseRankingItem {
  rank: number;
  instrument: string;
  name: string;
  board: string;
  l1: string;
  l2: string;
  score: number;
  percentile: number;
  price: number | null;
  change: number | null;
  vol_20d: number | null;
  is_held: boolean;
  is_st: boolean;
}

export interface UniverseRankingsResponse {
  asof: string | null;
  total_universe: number;
  industry_meta: { source?: string; updated_at?: string | null; count?: number };
  items: UniverseRankingItem[];
}

export interface DecisionOrder {
  instrument: string;
  side?: string;
  shares?: number;
  order_shares?: number;
  review?: string;
  reason?: string | null;
}

export interface PortfolioDecisionEvent {
  id: number;
  event_key: string;
  day: string;
  kind: "scheduled_plan" | "scheduled_review" | "order_booked" | "order_refused";
  recorded_at: string;
  release_id: string | null;
  plan_id: string | null;
  summary?: {
    stage: string;
    plan_blocked: string | null;
    review: {
      status: string;
      blocked: string | null;
      passed: number;
      cancelled: number;
      reviewed_at: string | null;
      deadline: string | null;
      late: boolean | null;
      bookable_seconds?: number | null;
    } | null;
    booked: {
      executed: number;
      source: string | null;
      review_event?: string | null;
      reviewed_at?: string | null;
      order_ids?: string[];
    } | null;
    origin?: string | null;
    deadline?: string | null;
    refused?: { code: string | null; review_event: string | null; unexecuted: DecisionOrder[] } | null;
  };
  body: {
    unreadable?: boolean;
    reason?: string;
    source?: string;
    cash?: number;
    holdings?: Record<string, number>;
    orders?: DecisionOrder[];
    executed?: number[];
    skipped?: DecisionOrder[];
    clipped?: { instrument: string; requested: number; filled: number }[];
    binding?: { blocked?: string | null };
    review_ref?: { review_event: string; not_booked: DecisionOrder[] };
    decision?: { sells: DecisionOrder[]; buys: DecisionOrder[]; holds: DecisionOrder[] };
  };
}

export interface IdentityUsage {
  display: boolean;
  current: boolean;
  formal: boolean;
  blocked_by: string[];
}

export interface IdentityDimension {
  status: string;
  level: "ok" | "info" | "warn" | "fail";
  reason?: string | null;
  reasons: string[];
  source: string;
  sampled_at?: string | null;
  due_day?: string | null;
  at?: string | null;
}
