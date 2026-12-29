import type { AccountIntent, EventBlock, FocusItem, StrategyRank } from "../types/api";
import ConstraintBanner from "./ConstraintBanner";
import { priceSourceLabel } from "./EvidenceInfo";

function pct(v: number | null | undefined, digits = 2): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  const sign = v > 0 ? "+" : "";
  return `${sign}${(v * 100).toFixed(digits)}%`;
}

function tone(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v) || v === 0) return "text-on-surface";
  return v > 0 ? "text-gain" : "text-loss";
}

function stanceTone(s: string): string {
  if (s === "BUY") return "bg-gain/20 text-gain";
  if (s === "SELL") return "bg-loss/20 text-loss";
  return "bg-surface-container text-on-surface-variant";
}

export function stanceLabel(s: string): string {
  if (s === "BUY") return "诊断偏强";
  if (s === "SELL") return "诊断偏弱";
  return "诊断中性";
}

function prob(v: number | null | undefined): string {
  return v == null || Number.isNaN(v) ? "—" : `${(v * 100).toFixed(0)}%`;
}

function directionTone(d: string | undefined): string {
  if (d === "up") return "text-gain";
  if (d === "down") return "text-loss";
  return "text-on-surface-variant";
}

function strategyText(s: StrategyRank): string {
  if (s.status === "ranked") return `#${s.rank}/${s.size}`;
  if (s.status === "out_of_pool") return "不在策略池";
  if (s.status === "no_signal") return "缺信号";
  return "排名不可用";
}

function EventTile({ event, fallback }: { event?: EventBlock; fallback: string }) {
  const title = event?.title || fallback;
  if (!event) {
    return (
      <div className="bg-surface-container-low rounded p-2">
        <div className="text-[11px] text-on-surface-variant">{title}</div>
        <div className="text-xs text-on-surface-variant mt-1">缺证据</div>
      </div>
    );
  }
  const rank = event.kind === "cross_section_rank";
  const calibrated = event.calibrated_p_up != null;
  return (
    <div
      className="bg-surface-container-low rounded p-2 space-y-0.5"
      title={[event.outcome_field, event.engine_version, event.calibration_version, event.model_version,
              event.data_quality, event.generated_at].filter(Boolean).join(" · ")}
    >
      <div className="flex flex-wrap justify-between gap-x-1 text-[11px] text-on-surface-variant">
        <span>{title}</span>
        <span className="font-label-mono">{event.window}</span>
      </div>
      {rank ? (
        <>
          <div className="font-label-mono text-sm">
            {event.percentile != null ? `全截面分位 ${event.percentile.toFixed(0)}%` : "缺证据"}
          </div>
          <div className="text-[10px] text-on-surface-variant">{event.note}</div>
          <div className="text-[10px] font-label-mono text-on-surface-variant break-all">
            {event.asof || "—"} · {event.model_version || "模型未标注"}
          </div>
        </>
      ) : event.p_up == null ? (
        <>
          <div className="text-sm text-on-surface-variant">{event.direction_label}</div>
          <div className="text-[10px] text-on-surface-variant">{event.headline}</div>
        </>
      ) : (
        <>
          <div className="flex items-baseline gap-1.5">
            <span className={`font-label-mono tabular-nums ${directionTone(event.direction)}`}>
              {prob(event.p_up)}
            </span>
            <span className={`text-[11px] ${directionTone(event.direction)}`}>{event.direction_label}</span>
          </div>
          <div className="text-[10px] text-on-surface-variant">
            原始 {prob(event.raw_p_up)} ·{" "}
            {calibrated
              ? `校准 ${prob(event.calibrated_p_up)}（${event.n_samples} 样本/${event.n_dates} 日）`
              : "未校准"}
          </div>
          <div className="text-[10px] font-label-mono text-on-surface-variant break-all">
            {event.asof || "—"} · {event.calibration_version || event.engine_version}
            {String(event.data_quality).endsWith("no_model_score")
              ? " · 仅含量价输入"
              : String(event.data_quality).endsWith("ok")
                ? ""
                : ` · ${event.data_quality}`}
          </div>
        </>
      )}
    </div>
  );
}

const ACTION_LABEL: Record<string, string> = { ENTER: "买入", ADD: "加仓", TRIM: "减仓", EXIT: "卖出" };

function IntentRow({ intent }: { intent: AccountIntent }) {
  const tone =
    intent.status === "order"
      ? "border-primary/50"
      : intent.status === "untradable" || intent.status === "unavailable"
        ? "border-tertiary/50"
        : "border-outline-variant/60";
  return (
    <div className={`text-xs leading-relaxed rounded border ${tone} p-2.5 flex flex-wrap gap-x-2 items-baseline`}>
      <span className="text-on-surface-variant font-medium">账户计划</span>
      <span className="font-semibold text-on-surface">
        {intent.action
          ? `${ACTION_LABEL[intent.action] || intent.action} ${intent.order_shares} 股 @ ${intent.price ?? "—"}`
          : intent.label}
      </span>
      {intent.held_shares > 0 && <span className="text-on-surface-variant">持有 {intent.held_shares} 股</span>}
      {intent.action && !intent.executable && <span className="text-tertiary">价格仅供参考</span>}
      <span className="text-on-surface-variant">{intent.reason}</span>
    </div>
  );
}

function codeShort(inst: string): string {
  return inst.replace(/^SH|^SZ/, "");
}

function moneyYi(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  const yi = v / 1e8;
  const sign = yi > 0 ? "+" : "";
  return `${sign}${yi.toFixed(2)}亿`;
}

export default function FocusCard({
  item,
  onRemove,
  compact = false,
}: {
  item: FocusItem;
  onRemove?: (code: string) => void;
  compact?: boolean;
}) {
  const ev = item.events || {};
  const canRemove = item.removable !== false && item.source !== "leader" && onRemove;
  const isLeader = item.is_today_leader || item.source === "leader";

  return (
    <div
      className={`terminal-panel p-4 space-y-3 border-l-2 ${
        isLeader ? "border-gain/80" : "border-primary/60"
      }`}
    >
      {item.constraints?.banner && (
        <ConstraintBanner
          text={item.constraints.banner}
          level={item.constraints.restricted ? "block" : "warn"}
        />
      )}
      <div className="flex items-start justify-between gap-2">
        <div>
          <div className="flex items-center gap-2 flex-wrap">
            <span className={`text-xs px-2 py-0.5 rounded font-semibold ${stanceTone(item.stance)}`}>
              {item.diagnosis || stanceLabel(item.stance)}
            </span>
            {isLeader && (
              <span className="text-[11px] px-1.5 py-0.5 rounded bg-gain/20 text-gain">
                今日龙头{item.leader_rank ? `#${item.leader_rank}` : ""}
              </span>
            )}
            <span className="text-[11px] px-1.5 py-0.5 rounded bg-primary-container text-on-primary-container">
              {item.board || item.asset_type}
            </span>
            <span className="text-lg font-semibold tracking-tight">{item.name}</span>
            <span className="font-label-mono text-sm text-on-surface-variant">
              {codeShort(item.instrument)}
            </span>
          </div>
          <div className="text-xs text-on-surface-variant mt-1">
            {item.qlib_bias_label}
            {item.percentile != null ? ` · 全截面分位 ${item.percentile.toFixed(0)}%` : ""}
            {item.ensemble?.label ? ` · 量价：${item.ensemble.label}` : ""}
          </div>
        </div>
        <div className="text-right shrink-0">
          <div className="font-label-mono tabular-nums text-lg">{item.close ?? "—"}</div>
          <div className={`font-label-mono text-sm tabular-nums ${tone(item.change)}`}>
            {pct(item.change)}
          </div>
          <div className="text-[10px] text-on-surface-variant">
            {priceSourceLabel(item.price_source)} {item.price_time || ""}
          </div>
          {canRemove && (
            <button
              onClick={() => onRemove(item.instrument)}
              className="mt-2 text-[11px] text-on-surface-variant hover:text-loss"
            >
              移出自选
            </button>
          )}
        </div>
      </div>

      <div className={`grid gap-2 text-sm ${compact ? "grid-cols-2" : "grid-cols-2 md:grid-cols-4"}`}>
        <div className="bg-surface-container-low rounded p-2">
          <div className="text-[11px] text-on-surface-variant">执行台排名</div>
          <div className="font-label-mono tabular-nums text-primary" title={item.strategy.pool}>
            {strategyText(item.strategy)}
          </div>
          {item.strategy.percentile != null && (
            <div className="text-[10px] text-on-surface-variant font-label-mono">
              分位 {item.strategy.percentile.toFixed(0)}% · {item.strategy.asof}
            </div>
          )}
        </div>
        <div className="bg-surface-container-low rounded p-2">
          <div className="text-[11px] text-on-surface-variant">Qlib 原始分</div>
          <div className="font-label-mono tabular-nums">{item.model_score ?? "无"}</div>
        </div>
        {!compact && (
          <>
            <div className="bg-surface-container-low rounded p-2">
              <div className="text-[11px] text-on-surface-variant">相对强弱 (5日)</div>
              <div className="text-xs">{item.relative_strength?.vs_index || "—"}</div>
              <div className={`font-label-mono text-xs ${tone(item.relative_strength?.excess_5d)}`}>
                {pct(item.relative_strength?.excess_5d ?? null)}
              </div>
            </div>
            <div className="bg-surface-container-low rounded p-2">
              <div className="text-[11px] text-on-surface-variant">主力资金 (5日)</div>
              <div className="text-xs">{item.money_flow?.bias || "—"}</div>
              <div className={`font-label-mono text-xs ${tone(item.money_flow?.five_day_main_net)}`}>
                {moneyYi(item.money_flow?.five_day_main_net)}
              </div>
            </div>
          </>
        )}
      </div>

      {!compact && (
        <>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
            <EventTile event={ev.up_1d} fallback="次日上涨" />
            <EventTile event={ev.up_5d} fallback="5日上涨" />
            <EventTile event={ev.ret5_rank} fallback="RET5 排序旁证" />
          </div>
          <div className="text-[11px] text-on-surface-variant">回溯：{item.retrospective?.label || "—"}</div>
        </>
      )}

      <div className="text-xs leading-relaxed rounded bg-surface-container-low border border-outline-variant/60 p-2.5">
        <span className="text-primary mr-1.5 font-medium">诊断</span>
        {item.advice}
      </div>
      <IntentRow intent={item.account_intent} />
    </div>
  );
}
