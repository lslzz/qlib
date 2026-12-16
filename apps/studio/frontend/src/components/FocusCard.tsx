import type { FocusItem } from "../types/api";
import ConstraintBanner from "./ConstraintBanner";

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
  if (s === "BUY") return "可考虑";
  if (s === "SELL") return "回避";
  return "观望";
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

function PackDots({ pack }: { pack: FocusItem["pack"] }) {
  const cells = [
    { k: "模型", v: pack.qlib_pred },
    { k: "行情", v: pack.quote },
    { k: "K线", v: pack.bars },
    { k: "资金", v: pack.money_flow || "missing" },
    { k: "相对", v: pack.relative_strength || "missing" },
    { k: "回溯", v: pack.retrospective || "missing" },
  ];
  return (
    <div className="flex flex-wrap gap-1.5">
      {cells.map((c) => (
        <span
          key={c.k}
          className={`text-[10px] px-1.5 py-0.5 rounded ${
            c.v === "ok" ? "bg-gain/15 text-gain" : "bg-tertiary/15 text-tertiary"
          }`}
        >
          {c.k}:{c.v === "ok" ? "有" : "缺"}
        </span>
      ))}
    </div>
  );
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
  const h = item.horizon;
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
              {stanceLabel(item.stance)}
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
            {item.percentile != null ? ` · 池内分位 ${item.percentile.toFixed(0)}%` : ""}
            {item.ensemble?.label ? ` · ${item.ensemble.label}` : ""}
          </div>
        </div>
        <div className="text-right shrink-0">
          <div className="font-label-mono tabular-nums text-lg">{item.close ?? "—"}</div>
          <div className={`font-label-mono text-sm tabular-nums ${tone(item.change)}`}>
            {pct(item.change)}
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
          <div className="text-[11px] text-on-surface-variant">Qlib 分</div>
          <div className="font-label-mono tabular-nums">{item.model_score ?? "无"}</div>
        </div>
        <div className="bg-surface-container-low rounded p-2">
          <div className="text-[11px] text-on-surface-variant">次日倾向</div>
          <div>
            {h?.direction_label || "—"}{" "}
            <span className="font-label-mono">
              {h?.direction_probability != null
                ? `${(h.direction_probability * 100).toFixed(0)}%`
                : "—"}
            </span>
          </div>
        </div>
        {!compact && (
          <>
            <div className="bg-surface-container-low rounded p-2">
              <div className="text-[11px] text-on-surface-variant">相对强弱</div>
              <div className="text-xs">{item.relative_strength?.vs_index || "—"}</div>
              <div className={`font-label-mono text-xs ${tone(item.relative_strength?.excess_5d)}`}>
                {pct(item.relative_strength?.excess_5d ?? null)}
              </div>
            </div>
            <div className="bg-surface-container-low rounded p-2">
              <div className="text-[11px] text-on-surface-variant">主力资金(5日)</div>
              <div className="text-xs">{item.money_flow?.bias || "—"}</div>
              <div className={`font-label-mono text-xs ${tone(item.money_flow?.five_day_main_net)}`}>
                {moneyYi(item.money_flow?.five_day_main_net)}
              </div>
            </div>
          </>
        )}
      </div>

      {!compact && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-2 text-xs text-on-surface-variant">
          <div>回溯：{item.retrospective?.label || "—"}</div>
          <div>规则健康：{item.rule_health?.label || "—"}</div>
        </div>
      )}

      <PackDots pack={item.pack} />

      <div className="text-xs leading-relaxed rounded bg-surface-container-low border border-outline-variant/60 p-2.5">
        <span className="text-tertiary mr-1">建议</span>
        {item.advice}
      </div>
    </div>
  );
}
