import type {
  HealthResponse,
  Job,
  JobLogResponse,
  QrunRequest,
  QrunResponse,
  QlibStatusResponse,
  SavedWorkflow,
  SettingsResponse,
  RDagentSettingsUpdate,
  TemplateContentResponse,
  TemplateListResponse,
  WorkflowSaveRequest,
  WorkflowSaveResponse,
  ExperimentListResponse,
  ExperimentDetailResponse,
  RunListResponse,
  RunDetailResponse,
  RunParamsResponse,
  RunMetricsResponse,
  ArtifactListResponse,
  MlflowStatusResponse,
  BacktestSummaryResponse,
  CurveDataResponse,
  RiskTableResponse,
  IndicatorPreviewResponse,
  BacktestCompareResponse,
  DecisionOverviewResponse,
  LeaderBoardResponse,
  FocusBoardResponse,
  ProductionStatus,
  ExecuteResult,
  PipelineOperations,
  PortfolioConfig,
  PortfolioDashboardResponse,
  PortfolioDecisionEvent,
  UniverseRankingsResponse,
  StockSearchResponse,
  WatchlistItem,
  RDagentStatusResponse,
  RDagentStartRequest,
  RDagentStartResponse,
  RDagentHealthCheckResponse,
} from "../types/api";

const BASE = "/api";

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let message = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") {
        message = body.detail;
      }
    } catch {
      // Keep the HTTP status when the response is not JSON.
    }
    throw new Error(`API error: ${message}`);
  }
  return res.json();
}

export async function fetchHealth(): Promise<HealthResponse> {
  return request<HealthResponse>(`${BASE}/health`);
}

export async function fetchQlibStatus(): Promise<QlibStatusResponse> {
  return request<QlibStatusResponse>(`${BASE}/qlib/status`);
}

export async function fetchSettings(): Promise<SettingsResponse> {
  return request<SettingsResponse>(`${BASE}/settings`);
}

export async function saveQlibDataPath(
  path: string,
): Promise<SettingsResponse> {
  return request<SettingsResponse>(`${BASE}/settings/qlib-data-path`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ qlib_data_path: path }),
  });
}

export async function saveRDagentSettings(
  data: RDagentSettingsUpdate,
): Promise<SettingsResponse> {
  return request<SettingsResponse>(`${BASE}/settings/rdagent`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
}

export async function fetchWorkflowTemplates(): Promise<TemplateListResponse> {
  return request<TemplateListResponse>(`${BASE}/workflows/templates`);
}

export async function fetchTemplateContent(
  templateName: string,
): Promise<TemplateContentResponse> {
  return request<TemplateContentResponse>(
    `${BASE}/workflows/templates/${encodeURIComponent(templateName)}`,
  );
}

export async function saveWorkflow(
  data: WorkflowSaveRequest,
): Promise<WorkflowSaveResponse> {
  return request<WorkflowSaveResponse>(`${BASE}/workflows/save`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
}

export async function fetchSavedWorkflows(): Promise<SavedWorkflow[]> {
  return request<SavedWorkflow[]>(`${BASE}/workflows/list`);
}

export async function startQrunJob(data: QrunRequest): Promise<QrunResponse> {
  return request<QrunResponse>(`${BASE}/jobs/qrun`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
}

export async function fetchJobs(): Promise<Job[]> {
  return request<Job[]>(`${BASE}/jobs`);
}

export async function fetchJob(jobId: number): Promise<Job> {
  return request<Job>(`${BASE}/jobs/${jobId}`);
}

export async function fetchJobLogs(jobId: number): Promise<JobLogResponse> {
  return request<JobLogResponse>(`${BASE}/jobs/${jobId}/logs`);
}

export async function cancelJob(jobId: number): Promise<Job> {
  return request<Job>(`${BASE}/jobs/${jobId}/cancel`, {
    method: "POST",
  });
}

// Phase 3: Settings - MLflow tracking URI

export async function saveMlflowTrackingUri(
  uri: string,
): Promise<SettingsResponse> {
  return request<SettingsResponse>(`${BASE}/settings/mlflow-tracking-uri`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mlflow_tracking_uri: uri }),
  });
}

// Phase 3: Experiment Center API

export async function fetchExperiments(): Promise<ExperimentListResponse> {
  return request<ExperimentListResponse>(`${BASE}/experiments`);
}

export async function fetchExperiment(
  experimentId: string,
): Promise<ExperimentDetailResponse> {
  return request<ExperimentDetailResponse>(
    `${BASE}/experiments/${encodeURIComponent(experimentId)}`,
  );
}

export async function fetchExperimentRuns(
  experimentId: string,
): Promise<RunListResponse> {
  return request<RunListResponse>(
    `${BASE}/experiments/${encodeURIComponent(experimentId)}/runs`,
  );
}

export async function fetchRunDetail(
  runId: string,
): Promise<RunDetailResponse> {
  return request<RunDetailResponse>(
    `${BASE}/runs/${encodeURIComponent(runId)}`,
  );
}

export async function fetchRunParams(
  runId: string,
): Promise<RunParamsResponse> {
  return request<RunParamsResponse>(
    `${BASE}/runs/${encodeURIComponent(runId)}/params`,
  );
}

export async function fetchRunMetrics(
  runId: string,
): Promise<RunMetricsResponse> {
  return request<RunMetricsResponse>(
    `${BASE}/runs/${encodeURIComponent(runId)}/metrics`,
  );
}

export async function fetchRunArtifacts(
  runId: string,
  path: string = "",
): Promise<ArtifactListResponse> {
  const params = path ? `?path=${encodeURIComponent(path)}` : "";
  return request<ArtifactListResponse>(
    `${BASE}/runs/${encodeURIComponent(runId)}/artifacts${params}`,
  );
}

export async function fetchMlflowStatus(): Promise<MlflowStatusResponse> {
  return request<MlflowStatusResponse>(`${BASE}/mlflow/status`);
}

// Phase 4: Backtest Analyzer API

export async function fetchBacktestSummary(
  runId: string,
): Promise<BacktestSummaryResponse> {
  return request<BacktestSummaryResponse>(
    `${BASE}/backtest/runs/${encodeURIComponent(runId)}/summary`,
  );
}

export async function fetchBacktestCurves(
  runId: string,
): Promise<CurveDataResponse> {
  return request<CurveDataResponse>(
    `${BASE}/backtest/runs/${encodeURIComponent(runId)}/curves`,
  );
}

export async function fetchBacktestRisk(
  runId: string,
): Promise<RiskTableResponse> {
  return request<RiskTableResponse>(
    `${BASE}/backtest/runs/${encodeURIComponent(runId)}/risk`,
  );
}

export async function fetchBacktestIndicators(
  runId: string,
): Promise<IndicatorPreviewResponse> {
  return request<IndicatorPreviewResponse>(
    `${BASE}/backtest/runs/${encodeURIComponent(runId)}/indicators`,
  );
}

export async function compareBacktestRuns(
  runIds: string[],
): Promise<BacktestCompareResponse> {
  return request<BacktestCompareResponse>(`${BASE}/backtest/compare`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ run_ids: runIds }),
  });
}

export async function fetchDecisionOverview(
  topk = 20,
): Promise<DecisionOverviewResponse> {
  return request<DecisionOverviewResponse>(
    `${BASE}/decision/overview?topk=${topk}`,
  );
}

export async function fetchLeaderBoard(
  topk = 2,
  refresh = false,
): Promise<LeaderBoardResponse> {
  const qs = new URLSearchParams({ topk: String(topk) });
  if (refresh) qs.set("refresh", "1");
  return request<LeaderBoardResponse>(`${BASE}/decision/leaders?${qs}`);
}

export async function searchStocks(
  q: string,
  limit = 8,
  tradeableOnly = true,
): Promise<StockSearchResponse> {
  const qs = new URLSearchParams({
    q,
    limit: String(limit),
    tradeable_only: tradeableOnly ? "true" : "false",
  });
  return request<StockSearchResponse>(`${BASE}/stocks/search?${qs}`);
}

export async function fetchWatchlist(tag?: string): Promise<WatchlistItem[]> {
  const qs = tag ? `?tag=${encodeURIComponent(tag)}` : "";
  return request<WatchlistItem[]>(`${BASE}/watchlist${qs}`);
}

export async function addWatchlist(
  code: string,
  name = "",
  tag = "特别关注",
): Promise<WatchlistItem> {
  return request<WatchlistItem>(`${BASE}/watchlist`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ code, name, tag }),
  });
}

export async function removeWatchlist(code: string): Promise<{ ok: boolean }> {
  return request<{ ok: boolean }>(`${BASE}/watchlist/${encodeURIComponent(code)}`, {
    method: "DELETE",
  });
}

export async function fetchFocusBoard(
  tag?: string,
  refresh = false,
): Promise<FocusBoardResponse> {
  const qs = new URLSearchParams();
  if (tag) qs.set("tag", tag);
  if (refresh) qs.set("refresh", "1");
  const q = qs.toString();
  return request<FocusBoardResponse>(`${BASE}/decision/focus${q ? `?${q}` : ""}`);
}

export async function fetchProductionStatus(): Promise<ProductionStatus> {
  return request<ProductionStatus>(`${BASE}/production/status`);
}

// Live/Shadow Quant Portfolio & Weekly TopkDropout Rebalance API

export async function fetchPipelineOperations(): Promise<PipelineOperations> {
  return request<PipelineOperations>(`${BASE}/production/operations`);
}

export async function fetchPortfolioDashboard(
  liveCheck = false,
  refresh = false,
): Promise<PortfolioDashboardResponse> {
  const qs = liveCheck ? "?live_check=true" : refresh ? "?refresh=true" : "";
  return request<PortfolioDashboardResponse>(`${BASE}/portfolio/dashboard${qs}`);
}

export async function updatePortfolioConfig(
  updates: Partial<Omit<PortfolioConfig, "account_key" | "updated_at" | "initialized">>,
): Promise<{ ok: boolean; config: PortfolioConfig }> {
  return request<{ ok: boolean; config: PortfolioConfig }>(`${BASE}/portfolio/config`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(updates),
  });
}

export async function upsertPortfolioPosition(payload: {
  instrument: string;
  shares: number;
  avg_cost: number;
  name?: string;
  entry_date?: string;
  notes?: string;
}): Promise<{ ok: boolean }> {
  return request<{ ok: boolean }>(`${BASE}/portfolio/positions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function deletePortfolioPosition(
  instrument: string,
): Promise<{ ok: boolean }> {
  return request<{ ok: boolean }>(
    `${BASE}/portfolio/positions/${encodeURIComponent(instrument)}`,
    { method: "DELETE" },
  );
}

export async function executePortfolioRebalance(payload: {
  orders: {
    instrument: string;
    name?: string;
    side: "BUY" | "SELL";
    shares: number;
    price: number;
    reason?: string;
    commission?: number;
    filled_at?: string;
  }[];
  trade_date?: string;
  signal_asof?: string | null;
  release_id?: string;
  plan_id?: string;
  scores_release_id?: string;
  review_deadline?: string;
  account_version?: string;
  source: "manual" | "simulated";
  idempotency_key: string;
}): Promise<ExecuteResult> {
  return request(`${BASE}/portfolio/execute`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function refreshIndustryMap(): Promise<{
  ok: boolean;
  count: number;
  updated_at: string;
}> {
  return request(`${BASE}/portfolio/industry/refresh`, { method: "POST" });
}

export async function fetchPortfolioRankings(
  limit = 30,
): Promise<UniverseRankingsResponse> {
  return request<UniverseRankingsResponse>(
    `${BASE}/portfolio/rankings?limit=${limit}`,
  );
}

export async function recordPortfolioSnapshot(): Promise<{
  ok: boolean;
  snap_date: string;
  total_equity: number;
  position_count: number;
  revision?: number;
  unchanged?: boolean;
  stale_marks?: Record<string, string>;
  benchmark_status?: string;
}> {
  return request(`${BASE}/portfolio/snapshot`, { method: "POST" });
}

export async function fetchPortfolioDecisions(limit = 20): Promise<{ items: PortfolioDecisionEvent[] }> {
  return request(`${BASE}/portfolio/decisions?limit=${limit}`);
}

// Phase 5: RD-Agent API

export async function fetchRDagentStatus(): Promise<RDagentStatusResponse> {
  return request<RDagentStatusResponse>(`${BASE}/rdagent/status`);
}

export async function startRDagentJob(
  data: RDagentStartRequest,
): Promise<RDagentStartResponse> {
  return request<RDagentStartResponse>(`${BASE}/rdagent/jobs`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
}

export async function fetchRDagentJobs(): Promise<Job[]> {
  return request<Job[]>(`${BASE}/rdagent/jobs`);
}

export async function fetchRDagentJob(jobId: number): Promise<Job> {
  return request<Job>(`${BASE}/rdagent/jobs/${jobId}`);
}

export async function fetchRDagentJobLogs(
  jobId: number,
): Promise<JobLogResponse> {
  return request<JobLogResponse>(`${BASE}/rdagent/jobs/${jobId}/logs`);
}

export async function cancelRDagentJob(jobId: number): Promise<Job> {
  return request<Job>(`${BASE}/rdagent/jobs/${jobId}/cancel`, {
    method: "POST",
  });
}

export async function runRDagentHealthCheck(): Promise<RDagentHealthCheckResponse> {
  return request<RDagentHealthCheckResponse>(`${BASE}/rdagent/health-check`, {
    method: "POST",
  });
}
