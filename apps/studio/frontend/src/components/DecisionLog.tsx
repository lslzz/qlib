import { useEffect, useState } from "react";
import { fetchPortfolioDecisions } from "../api/client";
import type { PortfolioDecisionEvent } from "../types/api";
import { blockLabel, shortId } from "./EvidenceInfo";

const KIND: Record<string, string> = {
  scheduled_plan: "定时计划",
  scheduled_review: "定时复核",
  order_booked: "已入账",
  order_refused: "已拒绝",
};

const REVIEW: Record<string, string> = {
  suspended_or_no_quote: "停牌或无报价",
  limit_up: "涨停",
  limit_down: "跌停",
  st_risk: "ST 风险",
  release_changed: "信号已换版",
  account_changed: "账户已变化",
  not_executable_at_plan: "计划时不可成交",
};

function describe(e: PortfolioDecisionEvent): string {
  const b = e.body;
  const held = Object.keys(b.holdings || {}).length;
  if (e.kind === "order_refused") return b.reason || "原因未知";
  if (e.kind === "order_booked") {
    const parts = [`${b.source === "manual" ? "手录" : "模拟"} ${b.executed?.length ?? 0} 笔`];
    for (const s of b.skipped || []) parts.push(`${s.instrument.slice(2)} 跳过：${s.reason}`);
    for (const c of b.clipped || []) parts.push(`${c.instrument.slice(2)} 裁切 ${c.requested}→${c.filled}`);
    return parts.join(" · ");
  }
  if (e.kind === "scheduled_review") {
    const rows = b.orders || [];
    const off = rows.filter((o) => o.review === "cancelled");
    return [
      `通过 ${rows.length - off.length} / ${rows.length}`,
      ...off.map((o) => `${o.instrument.slice(2)} 取消：${REVIEW[o.reason || ""] || o.reason}`),
    ].join(" · ");
  }
  const d = b.decision;
  const n = (d?.sells.length ?? 0) + (d?.buys.length ?? 0);
  return [
    n ? `卖 ${d?.sells.length ?? 0} · 买 ${d?.buys.length ?? 0}` : "无需调仓",
    `持仓 ${held} 只`,
    b.binding?.blocked ? blockLabel(b.binding.blocked) : "",
  ]
    .filter(Boolean)
    .join(" · ");
}

export default function DecisionLog({ refreshKey }: { refreshKey: string }) {
  const [items, setItems] = useState<PortfolioDecisionEvent[] | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let live = true;
    fetchPortfolioDecisions()
      .then((r) => {
        if (!live) return;
        setItems(r.items);
        setError("");
      })
      .catch((e: unknown) => live && setError(e instanceof Error ? e.message : String(e)));
    return () => {
      live = false;
    };
  }, [refreshKey]);

  return (
    <section className="terminal-panel p-4 space-y-2" aria-label="决策记录">
      <div className="flex items-baseline justify-between gap-2">
        <h4 className="text-sm font-medium text-on-surface">决策记录</h4>
        <span className="text-[11px] text-on-surface-variant">定时计划与复核、入账结果和被拒绝的订单</span>
      </div>
      {error && <div className="text-xs text-error">决策记录读取失败：{error}</div>}
      {items && items.length === 0 && <div className="text-xs text-on-surface-variant">暂无决策记录</div>}
      {!!items?.length && (
        <ul className="divide-y divide-outline-variant/60 text-xs max-h-72 overflow-y-auto">
          {items.map((e) => (
            <li key={e.id} className="py-1.5 flex flex-wrap gap-x-3 gap-y-0.5">
              <span className="font-label-mono text-on-surface-variant">{e.recorded_at.slice(0, 16)}</span>
              <span className={e.kind === "order_refused" ? "text-error" : "text-on-surface"}>
                {KIND[e.kind] || e.kind}
              </span>
              <span className="flex-1 min-w-[12rem] break-words text-on-surface-variant">{describe(e)}</span>
              <span className="font-label-mono text-[10px] text-on-surface-variant" title={e.release_id || ""}>
                {shortId(e.release_id)}
              </span>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
