import type { CacheInfo, FocusBoardResponse, SignalProvenance } from "../types/api";

const CACHE_LABEL: Record<CacheInfo["state"], string> = {
  computed: "实时计算",
  fresh: "缓存命中",
  stale: "缓存已过期，后台刷新中",
  live: "实时复核",
};

export function shortId(id: string | null | undefined): string {
  if (!id) return "未版本化";
  // Release ids start with a microsecond timestamp; keep it so same-second releases stay distinct.
  const release = /^(\d{8}T\d{6})(\d{6})-/.exec(id);
  return release ? `${release[1]}.${release[2]}` : id.slice(0, 15);
}

export function CacheBadge({ cache }: { cache?: CacheInfo | null }) {
  if (!cache) return null;
  const warn = cache.state === "stale" || !!cache.error;
  return (
    <span
      title={cache.error || cache.computed_at || ""}
      className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded border text-[10px] font-label-mono ${
        warn ? "border-tertiary/50 text-tertiary" : "border-outline-variant text-on-surface-variant"
      }`}
    >
      {cache.error ? "后台刷新失败，显示旧结果" : CACHE_LABEL[cache.state] || cache.state}
      {cache.computed_at ? ` · ${cache.computed_at.slice(11, 16)}` : ""}
      {cache.state === "stale" && !cache.error && cache.stale_reason
        ? ` · ${cache.stale_reason.startsWith("older_than_") ? "超过新鲜期" : cache.stale_reason}`
        : ""}
    </span>
  );
}

const PRICE_LABEL: Record<string, string> = {
  sina_quote: "盘口报价",
  quote: "报价",
  qlib_close: "日线参考价",
  qlib_adjusted_close: "复权参考价",
  avg_cost: "成本占位",
  user_input: "手录价",
};

export function priceSourceLabel(src: string | null | undefined): string {
  return src ? PRICE_LABEL[src] || src : "无价格来源";
}

const OWNER_LABEL: Record<string, string> = {
  official: "正式信号",
  legacy_unverified: "旧版信号",
  genesis_unverified: "首个版本未核验",
  backfilled: "补录信号",
  timestamp_missing: "缺少发布时间",
  owner_missing: "缺少分数来源",
  owner_unknown: "分数来源不可查",
  ledger_unreadable: "来源账本不可读",
  unavailable: "无生产信号",
  unknown: "来源未知",
};

export function ownerLabel(status: string | null | undefined): string {
  return status ? OWNER_LABEL[status] || status : "来源未知";
}

const BLOCK_LABEL: Record<string, string> = {
  pre_open: "尚未开盘",
  lunch: "午间休市",
  closed: "已收盘",
  holiday: "非交易日",
  calendar_unknown: "交易日历未知",
  trading: "交易中",
  stale_cache: "缓存已过期，请重新计算",
  stale_signal: "信号不是上一交易日",
  no_orders: "没有可模拟成交的订单",
  release_missing: "信号未版本化",
  account_not_initialized: "账户尚未初始化",
  no_quote: "无有效报价",
  suspended: "停牌",
  future_quote: "报价时间晚于当前",
  stale_session: "报价过期",
  quote_too_old: "盘中报价长时间未更新",
  other_window: "报价不属于当前交易时段",
  quote_time_missing: "报价缺少时间",
  expired: "计划已过复核截止时间，请重新复核",
};

export function blockLabel(code: string | null | undefined): string {
  if (!code) return "";
  if (code.startsWith("owner:")) return `${ownerLabel(code.slice(6))}，仅供参考`;
  return BLOCK_LABEL[code] || code;
}

export function ProvenanceLine({ provenance: p }: { provenance?: SignalProvenance | null }) {
  if (!p || !p.scores_status) return null;
  const official = p.scores_status === "official" && !p.reference_only;
  return (
    <>
      <span
        title={p.scores_release_id || ""}
        className={`px-1.5 py-0.5 rounded border text-[10px] ${
          official ? "border-outline-variant" : "border-tertiary/50 text-tertiary"
        }`}
      >
        {ownerLabel(p.scores_status)}
        {official ? "" : " · 仅作历史参考"} · 分数来源 {shortId(p.scores_release_id)}
      </span>
      <span className="font-label-mono" title={p.published_at ? `发布 ${p.published_at}` : ""}>
        生效 {p.effective_from || "未知"}
      </span>
      <span className="font-label-mono" title={p.data_version || ""}>
        数据 {p.data_quality || "质量未标注"}
        {p.data_version ? ` · ${p.data_version.slice(0, 10)}` : ""}
      </span>
    </>
  );
}

export function FocusBoardMeta({ board }: { board: FocusBoardResponse }) {
  const ctx = board.account_context;
  const text =
    ctx?.state === "ok"
      ? `账户计划 ${(ctx.checked_at || "").slice(11, 16)} · ${ctx.schedule?.window_hint || ""}`
      : ctx?.state === "unavailable"
        ? "账户计划暂不可用，仅展示诊断"
        : "执行台账户未初始化，仅展示排名与诊断";
  return (
    <div className="flex flex-wrap items-center gap-2 text-[11px] text-on-surface-variant">
      <span className="font-label-mono" title={board.release_id || ""}>
        信号 {board.asof || "—"} · 版本 {shortId(board.release_id)}
      </span>
      <ProvenanceLine provenance={board.provenance} />
      <CacheBadge cache={board.cache} />
      <span className={ctx?.state === "ok" ? "" : "text-tertiary"} title={ctx?.plan_id || ""}>
        {text}
        {ctx?.account_version ? ` · 账户 ${ctx.account_version.slice(0, 12)}` : ""}
      </span>
      {ctx?.state === "ok" && (
        <span className={ctx.plan_id ? "" : "text-tertiary"}>
          {ctx.plan_id
            ? `复核截止 ${(ctx.review_deadline || "").slice(11, 16)}`
            : `不可模拟成交：${blockLabel(ctx.blocked) || "未签发计划"}`}
        </span>
      )}
      {ctx?.state === "ok" && ctx.cache && ctx.cache.state !== board.cache?.state && <CacheBadge cache={ctx.cache} />}
    </div>
  );
}
