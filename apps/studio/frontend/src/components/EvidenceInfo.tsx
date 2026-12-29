import type { CacheInfo, FocusBoardResponse } from "../types/api";

const CACHE_LABEL: Record<CacheInfo["state"], string> = {
  computed: "实时计算",
  fresh: "缓存命中",
  stale: "缓存已过期，后台刷新中",
  live: "实时复核",
};

export function shortId(id: string | null | undefined): string {
  return id ? id.slice(0, 15) : "未版本化";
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
      <CacheBadge cache={board.cache} />
      <span className={ctx?.state === "ok" ? "" : "text-tertiary"}>{text}</span>
      {ctx?.state === "ok" && ctx.cache && ctx.cache.state !== board.cache?.state && <CacheBadge cache={ctx.cache} />}
    </div>
  );
}
